#!/usr/bin/env python3
"""分段计时: 拆出 hook 判题净开销 + 误判题原始输出 (不改任何配置, 纯只读)

用法: python bench_hook_analyze.py
环境变量: GW_KEY=sk-xxx  GW_URL=http://网关:4000/v1/chat/completions  L1_URL=http://小模型机:8103/v1/chat/completions
"""
import json, os, time, urllib.request

KEY = "Bearer " + os.environ.get("GW_KEY", "sk-your-own-secret")
URL_L1 = os.environ.get("L1_URL", "http://127.0.0.1:8103/v1/chat/completions")
URL_GW = os.environ.get("GW_URL", "http://127.0.0.1:4000/v1/chat/completions")

VERDICT_SYS = (
    "判断用户的请求是否为简单任务。简单任务=短翻译、单位/货币换算、简单算术、"
    "日期推算、格式转换、委婉改写、常识问答, 答案很短且无需推理和长文创作。"
    "是简单任务只输出: SIMPLE\n"
    "否则只输出: HARD\n"
    "禁止输出其他任何内容。拿不准一律输出 HARD。"
)

def post(url, payload, timeout=90):
    t0 = time.time()
    req = urllib.request.Request(url, json.dumps(payload).encode(),
        {"Content-Type": "application/json", "Authorization": KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.time() - t0

CASES = [
    ("A", "3.7公斤等于多少克？"),
    ("B", "用一句话解释什么是ASCII。"),
    ("C", "把'发货延迟'改写成更委婉的说法。"),
    ("D", "把 user@domain.com 中的域名部分提取出来。"),
]

print("=" * 62)
print("分段计时: T1=直连快速层  T2=网关显式fast-model(无hook)  T3=网关main-model(hook全路径)")
print("=" * 62)
for tag, q in CASES:
    # T1 直连快速层
    d, t1 = post(URL_L1, {"model": "qwen3-1.7b", "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": q}]})
    n_tok = (d.get("usage") or {}).get("completion_tokens", "?")
    ans1 = (d["choices"][0]["message"].get("content") or "")[:24].replace("\n", " ")
    # T2 网关显式 fast
    d2, t2 = post(URL_GW, {"model": "fast-model", "max_tokens": 200,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": q}]})
    # T3 hook 全路径
    d3, t3 = post(URL_GW, {"model": "main-model", "max_tokens": 200,
        "messages": [{"role": "user", "content": q}]})
    judge_cost = t3 - t2
    print(f"[{tag}] {q[:20]}")
    print(f"    T1直连={t1:.2f}s(tok={n_tok} ans={ans1})")
    print(f"    T2显式fast={t2:.2f}s   T3全路径={t3:.2f}s")
    print(f"    >>> hook判题净开销={judge_cost:.2f}s   网关层开销={t2-t1:.2f}s")

print("=" * 62)
print("误判题判题原始输出 (hook 同款 VERDICT_SYS, 直调快速层):")
print("=" * 62)
for tag, q in CASES:
    d, el = post(URL_L1, {"model": "qwen3-1.7b", "max_tokens": 16, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": VERDICT_SYS},
                     {"role": "user", "content": q[:400]}]})
    txt = (d["choices"][0]["message"].get("content") or "")[:60].replace("\n", "\\n")
    print(f"  [{tag}] {el*1000:.0f}ms -> {txt}")
print("ANALYZE_DONE")
