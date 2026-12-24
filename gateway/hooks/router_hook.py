#!/usr/bin/env python3
"""litellm custom callback — 双模型智能分流 hook

挂在 litellm 网关(4000)内, 客户端无感: 统一用一个模型名, 网关自动选路。
  简单题 → 快速层(本地小模型, 如 GTX 1060 上的 Qwen3-1.7B)
  难题   → 主力层(大模型机)
  超长/主力层故障 → 可选云端兜底(默认关闭, 需显式开启且注意数据出境)

路由优先级栈(先命中先生效):
  云端兜底(可选) → 上下文裁剪(兜底) → 空输入 → 长上下文锁定 → 超400字早退
  → 难题特征词 → 会话粘性 → 1.7B 判题
保守策略: 任何异常/超时/拿不准 → 原样放行主力层, 分流层故障不影响主链路。

实测(生产): 判题调用 55-70ms; FAST 题端到端 0.47-0.86s ≈ 直连+0.1s。
"""
import hashlib
import os
import time
import urllib.error
import urllib.request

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
HARD_MIN_MAX_TOKENS = 1024     # 思考型模型: max_tokens 过小会被思考吃光, 返回空正文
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


def _floor_max_tokens(data):
    """走主力层的请求保护: max_tokens 低于下限则抬升, 防思考吃光预算导致空正文"""
    mt = data.get("max_tokens")
    if mt is None:
        return
    try:
        mt = int(mt)
    except (TypeError, ValueError):
        return
    if mt < HARD_MIN_MAX_TOKENS:
        data["max_tokens"] = HARD_MIN_MAX_TOKENS
        print("[smart-router] HARD max_tokens", mt, "->", HARD_MIN_MAX_TOKENS, flush=True)


# ---- 网关侧确定性历史裁剪: 防 agent 长会话冷 prefill 撞客户端超时 ----
# 实测(3060 12G): 冷 prefill 约 386 tok/s → 100k token 约 260s, 客户端约 300s 超时。
# 双阈值: 120k~190k chars 裁剪后留本地; >190k chars 整段切云端保完整上下文。
# chars/token 实测 1.8~2.2, 冷 prefill 386 tok/s, 客户端约 300s 超时。
TRIM_LOCAL_CHARS = int(os.environ.get("TRIM_LOCAL_CHARS", "120000"))
CLOUD_CHARS = int(os.environ.get("CLOUD_CHARS", "190000"))
TRIM_KEEP_RECENT = 6       # 最近 6 条消息完整保留 (约 2 轮)
TRIM_HEAD_TAIL = 800       # 旧消息首尾各保留 800 字符
TRIM_MAX_ITEM = 12000      # 单条消息内容硬上限 (含 system 与最近消息)


def _content_chars(msg):
    """估算单条消息内容字符数, 兼容 str 与多模态 list"""
    c = msg.get("content")
    if isinstance(c, str):
        return len(c)
    if isinstance(c, list):
        n = 0
        for p in c:
            if isinstance(p, dict):
                v = p.get("text")
                if isinstance(v, str):
                    n += len(v)
                if p.get("type") == "image_url":
                    n += 6000
        return n
    return 0


def _clip_str(s, limit):
    if len(s) <= limit:
        return s
    head = limit // 2
    tail = limit - head
    return s[:head] + "\n...[ctx-trim]...\n" + s[-tail:]


def _clip_content(c, limit, allow_image=False):
    """确定性裁剪 content, 保持原类型与结构; 仅最近 1 轮保留图片块"""
    if isinstance(c, str):
        return _clip_str(c, limit)
    if isinstance(c, list):
        out = []
        for p in c:
            if not isinstance(p, dict):
                out.append(p)
                continue
            if isinstance(p.get("text"), str):
                q = dict(p)
                q["text"] = _clip_str(p["text"], limit)
                out.append(q)
            elif p.get("type") == "image_url" and not allow_image:
                out.append({"type": "text", "text": "[ctx-trim: image omitted]"})
            else:
                out.append(p)
        return out
    return c


def _trim_context(data):
    """超阈值时确定性裁剪历史消息内容; 不改消息条数/角色/tool_calls/tool_call_id"""
    msgs = data.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= TRIM_KEEP_RECENT:
        return
    total = sum(_content_chars(m) for m in msgs if isinstance(m, dict))
    if total <= TRIM_LOCAL_CHARS:
        return
    n = len(msgs)
    recent = n - TRIM_KEEP_RECENT
    new_msgs = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            new_msgs.append(m)
            continue
        lim = TRIM_MAX_ITEM if (m.get("role") == "system" or i >= recent) else TRIM_HEAD_TAIL * 2
        if _content_chars(m) <= lim:
            new_msgs.append(m)
            continue
        q = dict(m)
        q["content"] = _clip_content(q.get("content"), lim, allow_image=(i >= n - 2))
        new_msgs.append(q)
    after = sum(_content_chars(m) for m in new_msgs if isinstance(m, dict))
    data["messages"] = new_msgs
    print("[ctx-trim] %d->%d chars | msgs=%d | recent=%d" % (total, after, n, TRIM_KEEP_RECENT), flush=True)


# ---- 云端兜底 (任意 OpenAI 兼容云端 API, 默认关闭) ----
# 触发条件仅两类: ①原始 prompt >CLOUD_CHARS (本地冷 prefill 必撞客户端超时)
#                 ②主力层探活失败 (服务故障)
# 命中时不裁剪、整段切云端, 保住完整上下文与 tools 结构。
# ⚠️ 开启前请确认数据出境合规: 超长请求会携带完整会话内容发往公网 API。
CLOUD_MODEL = "cloud-model"
CLOUD_FALLBACK = os.environ.get("CLOUD_FALLBACK", "0") == "1"
CLOUD_HEALTH_URL = os.environ.get("BIG_MODEL_HEALTH_URL", "http://192.168.1.100:8080/v1/models")
CLOUD_HEALTH_TTL = 10.0        # 探活缓存, 避免每请求打主力层
CLOUD_HEALTH_TIMEOUT = 2.0
_local_down_until = 0.0
_local_check_at = 0.0


def _local_up():
    """主力层探活: 401 视为存活 (仅需 key), 连接失败/超时判定故障"""
    global _local_down_until, _local_check_at
    now = time.time()
    if now < _local_down_until:
        return False
    if now - _local_check_at < CLOUD_HEALTH_TTL:
        return True
    _local_check_at = now
    try:
        with urllib.request.urlopen(CLOUD_HEALTH_URL, timeout=CLOUD_HEALTH_TIMEOUT) as r:
            return r.status < 500
    except urllib.error.HTTPError as e:
        return e.code == 401
    except Exception:
        _local_down_until = now + CLOUD_HEALTH_TTL
        return False


def _maybe_cloud(data):
    """超长或主力层故障时切云端; 命中返回 True (跳过本地裁剪与 max_tokens 抬升)"""
    if not CLOUD_FALLBACK or data.get("model") not in ROUTABLE:
        return False
    msgs = data.get("messages") or []
    chars = sum(_content_chars(m) for m in msgs if isinstance(m, dict))
    reason = None
    if chars > CLOUD_CHARS:
        reason = "LONG-CTX"
    elif not _local_up():
        reason = "MAIN-DOWN"
    if not reason:
        return False
    data["model"] = CLOUD_MODEL
    print("[cloud-fallback] %s | %d chars -> %s" % (reason, chars, CLOUD_MODEL), flush=True)
    return True


class SmartRouterHandler(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        try:
            if _maybe_cloud(data):
                return data
            _trim_context(data)              # 其余请求本地兜底裁剪, 异常由外层原样放行
            if data.get("model") not in ROUTABLE:
                return data
            if data.get("tools") or data.get("tool_choice"):
                _floor_max_tokens(data)          # 工具调用一律走主力层
                return data
            msgs = data.get("messages") or []
            user_text = ""
            for m in reversed(msgs):
                if m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, str):
                        user_text = c
                    break
            if not user_text:
                _floor_max_tokens(data)
                return data
            key = _session_key(data)
            # 长上下文强制主力层并锁定 (agent 多轮对话越滚越长, 小模型 prefill 扛不住)
            # 注意: 必须在 MAX_CHARS 早退之前判, 否则长输入永远走不到这里
            ctx_chars = sum(len(m.get("content")) for m in msgs if isinstance(m.get("content"), str))
            if ctx_chars > LONG_CTX_CHARS:
                _sticky_set(key, "hard")
                _floor_max_tokens(data)
                print("[smart-router] LONG-CTX |", ctx_chars, "chars |", user_text[:36], flush=True)
                return data
            if len(user_text) > MAX_CHARS:
                _floor_max_tokens(data)
                return data
            # 难题特征词优先于粘性: 粘住 fast 的会话里出硬题也必须回主力层 (宁左勿右)
            low = user_text.lower()
            if any(h in low for h in HARD_HINTS):
                _sticky_set(key, "hard")
                _floor_max_tokens(data)
                print("[smart-router] HARD-hint |", user_text[:36], flush=True)
                return data
            prev = _sticky_get(key)
            if prev == "fast":  # 会话已定路: 免判题直接走快速层, 保住小模型 KV 缓存
                data["model"] = "fast-model"
                _cap_max_tokens(data)
                print("[smart-router] STICKY-FAST |", user_text[:36], flush=True)
                return data
            if prev == "hard":  # 会话已定路主力层: 不再判题, 保住主力层缓存
                _floor_max_tokens(data)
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
                _floor_max_tokens(data)
                print("[smart-router] HARD |", user_text[:36], "|", txt[:20], flush=True)
        except Exception as e:
            print("[smart-router] fallback(ex:", str(e)[:60], ")", flush=True)
        return data


    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        """记录最终模型/耗时/fallback, 供复盘对齐 (异常一律吞掉, 不影响主链路)"""
        try:
            elapsed = round((end_time - start_time).total_seconds(), 2)
            model = kwargs.get("model") or getattr(response_obj, "model", "?")
            hidden = getattr(response_obj, "_hidden_params", {}) or {}
            hdrs = hidden.get("additional_headers", {}) or {}
            fb = 0
            try:
                fb = hdrs.get("x-litellm-attempted-fallbacks") or 0
            except Exception:
                pass
            print("[router-result] model=%s | %.2fs | fallback=%s" % (model, elapsed, fb), flush=True)
        except Exception:
            pass


my_custom_handler = SmartRouterHandler()
