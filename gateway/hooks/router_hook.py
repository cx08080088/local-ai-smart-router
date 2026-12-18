#!/usr/bin/env python3
"""litellm custom callback — 双模型智能分流 hook

挂在 litellm 网关(4000)内, 客户端无感: 统一用一个模型名, 网关自动选路。
  简单题 → 快速层(本地小模型, 如 GTX 1060 上的 Qwen3-1.7B)
  难题   → 主力层(大模型机)

路由优先级栈(先命中先生效):
  空输入 → 长上下文锁定 → 超400字早退 → 难题特征词 → 会话粘性 → 1.7B 判题
保守策略: 任何异常/超时/拿不准 → 原样放行主力层, 分流层故障不影响主链路。

实测(生产): 判题调用 55-70ms; FAST 题端到端 0.47-0.86s ≈ 直连+0.1s。
"""
import hashlib
import os
import time

import httpx
from litellm.integrations.custom_logger import CustomLogger

# 快速层地址(部署时改成你的小模型机地址, 或用环境变量覆盖)
FAST_URL = os.environ.get("FAST_URL", "http://192.168.1.100:8103/v1/chat/completions")
# 允许被分流的模型名(按你的网关配置改)
ROUTABLE = ("main-model", "main-model-full")
MAX_CHARS = 400
JUDGE_TIMEOUT = 6.0
LONG_CTX_CHARS = 4000   # 上下文总长超此值强制走主力层 (小模型 prefill 长文本慢, 社区实测 agent 77% 时间在 prefill)
STICKY_TTL = 1800       # 会话粘性 30 分钟过期
STICKY_MAX = 1024       # 粘性表容量上限, 防内存膨胀

# 命中即直接判 hard, 连判题都省 (难题特征词, 按你的场景增删)
HARD_HINTS = (
    "写一", "写个", "编写", "实现", "代码", "python", "javascript", "sql",
    "分析", "评估", "对比分析", "总结", "报告", "方案", "设计", "架构",
    "合同", "法律", "判决", "法规", "条款", "起诉", "诉讼",
    "为什么", "解释一下原因", "证明", "推导", "翻译成英文并", "润色",
    "步骤", "教程", "排查", "debug", "修复", "优化",
)

VERDICT_SYS = (
    "判断用户的请求是否为简单任务。简单任务=短翻译、单位/货币换算、简单算术、"
    "日期推算、格式转换、委婉改写、常识问答, 答案很短且无需推理和长文创作。"
    "是简单任务只输出: SIMPLE\n"
    "否则只输出: HARD\n"
    "禁止输出其他任何内容。拿不准一律输出 HARD。"
)

# 实测: 判题仅 55-70ms; FAST 题延迟大头是小模型答案 token 数(29-200 tok → 0.4-2.6s)。
# 简单题答案通常 <100 token, cap 128 无损截断 markdown 修饰, 最多省 ~1s。
FAST_MAX_TOKENS_CAP = 128
FAST_MODEL_NAME = os.environ.get("FAST_MODEL_NAME", "qwen3-1.7b")
_JUDGE_CLIENT = httpx.AsyncClient(timeout=JUDGE_TIMEOUT)  # 模块级复用, 免每次建连

# ---- 会话粘性: 同会话锁死路由, 防横跳打失效两端 KV 缓存 ----
_STICKY = {}  # session_key -> (route, ts); route ∈ {"fast", "hard"}


def _session_key(data):
    """会话身份 = system 消息 + 首条消息 前512字 哈希 (客户端不带 session id 时最稳)"""
    h = hashlib.sha1()
    for m in (data.get("messages") or [])[:2]:
        c = m.get("content")
        h.update((m.get("role", "") + (c[:512] if isinstance(c, str) else "")).encode("utf-8", "ignore"))
    return h.hexdigest()[:16]


def _sticky_get(key):
    v = _STICKY.get(key)
    if v and time.time() - v[1] < STICKY_TTL:
        return v[0]
    _STICKY.pop(key, None)
    return None


def _sticky_set(key, route):
    if len(_STICKY) >= STICKY_MAX:  # 简易清理: 丢掉过期项
        now = time.time()
        for k in [k for k, v in _STICKY.items() if now - v[1] >= STICKY_TTL]:
            _STICKY.pop(k, None)
    _STICKY[key] = (route, time.time())


def _cap_max_tokens(data):
    mt = data.get("max_tokens")
    if mt:
        data["max_tokens"] = min(int(mt), FAST_MAX_TOKENS_CAP)


class SmartRouterHandler(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        try:
            if data.get("model") not in ROUTABLE:
                return data
            if data.get("tools") or data.get("tool_choice"):
                return data                      # 工具调用一律走主力层
            msgs = data.get("messages") or []
            user_text = ""
            for m in reversed(msgs):
                if m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, str):
                        user_text = c
                    break
            if not user_text:
                return data
            key = _session_key(data)
            # 长上下文强制主力层并锁定 (agent 多轮对话越滚越长, 小模型 prefill 扛不住)
            # 注意: 必须在 MAX_CHARS 早退之前判, 否则长输入永远走不到这里
            ctx_chars = sum(len(m.get("content")) for m in msgs if isinstance(m.get("content"), str))
            if ctx_chars > LONG_CTX_CHARS:
                _sticky_set(key, "hard")
                print("[smart-router] LONG-CTX |", ctx_chars, "chars |", user_text[:36], flush=True)
                return data
            if len(user_text) > MAX_CHARS:
                return data
            # 难题特征词优先于粘性: 粘住 fast 的会话里出硬题也必须回主力层 (宁左勿右)
            low = user_text.lower()
            if any(h in low for h in HARD_HINTS):
                _sticky_set(key, "hard")
                print("[smart-router] HARD-hint |", user_text[:36], flush=True)
                return data
            prev = _sticky_get(key)
            if prev == "fast":  # 会话已定路: 免判题直接走快速层, 保住小模型 KV 缓存
                data["model"] = "fast-model"
                _cap_max_tokens(data)
                print("[smart-router] STICKY-FAST |", user_text[:36], flush=True)
                return data
            if prev == "hard":  # 会话已定路主力层: 不再判题, 保住主力层缓存
                print("[smart-router] STICKY-HARD |", user_text[:36], flush=True)
                return data
            r = await _JUDGE_CLIENT.post(FAST_URL, json={
                "model": FAST_MODEL_NAME,
                "max_tokens": 16,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": VERDICT_SYS},
                    {"role": "user", "content": user_text[:MAX_CHARS]},
                ],
            })
            j = r.json()
            txt = ((j.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            up = txt.replace(" ", "").upper()
            if "SIMPLE" in up and "HARD" not in up.replace("SIMPLE", ""):
                data["model"] = "fast-model"
                _cap_max_tokens(data)
                _sticky_set(key, "fast")
                print("[smart-router] FAST |", user_text[:36], flush=True)
            else:
                _sticky_set(key, "hard")
                print("[smart-router] HARD |", user_text[:36], "|", txt[:20], flush=True)
        except Exception as e:
            print("[smart-router] fallback(ex:", str(e)[:60], ")", flush=True)
        return data


my_custom_handler = SmartRouterHandler()
