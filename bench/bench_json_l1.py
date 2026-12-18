#!/usr/bin/env python3
"""L1 ngram-mod 基线压测: JSON 复写任务 (ngram 草稿的主场场景)"""
import json, time, urllib.request

URL = "http://127.0.0.1:8103/v1/chat/completions"

# 构造一个大 JSON 载荷 prompt, 让模型"原样复制+微调" → 大量 token 从 prompt 复制
FIELDS = [
    ("case_id", "CV-2026-{n:04d}"), ("court", "某某市某某区人民法院"),
    ("plaintiff", "原告方法定代表人张某"), ("defendant", "被告方法定代表人李某"),
    ("amount", "人民币{amt}元整"), ("deadline", "判决生效后十日内"),
    ("interest_rate", "年利率{r}%"), ("status", "已生效"),
    ("next_step", "申请强制执行"), ("clerk", "书记员王某"),
]
def make_prompt(seed):
    rows = []
    for i in range(40):
        n, amt, r = seed*100+i, 10000+i*777, 3.85+0.01*i
        rows.append("{" + ", ".join(f'"{k}": "{v.format(n=n, amt=amt, r=r)}"' for k, v in FIELDS) + "}")
    return "[" + ",\n".join(rows) + "]"

TASK_TMPL = (
    "以下是一份案件台账 JSON 数据：\n{data}\n\n"
    "请输出一个 JSON 对象，字段与每条记录完全一致（字段名与示例值格式保持一致），"
    "只需输出一个模板样例，不要解释。"
)

def one_request(seed):
    body = json.dumps({
        "model": "qwen3-1.7b",
        "max_tokens": 320,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": TASK_TMPL.format(data=make_prompt(seed))}],
    }).encode()
    t0 = time.time()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=120))
    dt = time.time() - t0
    u = d.get("usage", {})
    ct = u.get("completion_tokens", 0)
    txt = (d["choices"][0]["message"].get("content") or "")
    return dt, ct, len(txt)

# 预热 1 次 + 正式 8 次
one_request(999)
rows = []
for s in range(8):
    dt, ct, ln = one_request(s)
    rows.append((dt, ct, ln))
    print(f"run{s}: {dt:.2f}s  {ct} tok  {ct/dt if dt else 0:.1f} tok/s  content_len={ln}", flush=True)

n = len(rows)
avg_t = sum(r[0] for r in rows)/n
avg_ct = sum(r[1] for r in rows)/n
tps = [r[1]/r[0] for r in rows]
tps.sort()
print(f"\n=== L1 基线(JSON复写): 平均 {avg_t:.2f}s  平均 {avg_ct:.0f} tok  tok/s 中位 {tps[n//2]:.1f} 均值 {sum(tps)/n:.1f} ===")
print("BASELINE_DONE")
