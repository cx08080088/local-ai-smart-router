# 保姆级部署教程：本地大模型双机智能分流

> 从零到生产：老显卡变加速器，简单题快 3.6 倍，零 API 费用。
> 全程按本文顺序做，坑都替你踩过了（踩坑细节见 PITFALLS.md）。

## 0. 拓扑与角色

| 角色 | 硬件 | 软件栈 | 职责 |
|---|---|---|---|
| 主力层 | 有 12G+ 显存的机器（如 RTX 3060） | 你现有的推理服务（OpenAI 兼容 API 即可） | 答难题、工具调用、长上下文 |
| 快速层 | 任意 CUDA 老卡（GTX 1060 5GB 实测可用） | llama.cpp + Qwen3-1.7B-Q4_K_M | 简单题秒答 + 分流判题 |
| 网关 | 任一台机器 | litellm (Docker) + smart-router hook | 判题改写路由，客户端无感 |

客户端只需把 base_url 指向网关、模型名统一，**零改动**。

## 1. 快速层：llama.cpp 跑 Qwen3-1.7B

### 1.1 编译（有显卡的机器上）

```bash
# Pascal 老卡（1060/1070）注意: CUDA 13 已弃 Pascal，用 CUDA 12.6
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
```

> 坑：如果编译产物缺动态库，`cp -a build/bin/. /目标目录/` 全拷，
> 运行时 `LD_LIBRARY_PATH=/bin64`（见 watchdog 脚本）。

### 1.2 下载模型

```bash
mkdir -p ~/edge-mind/models
# Qwen3-1.7B-Q4_K_M 约 1.1GB（用 ModelScope 源国内更快）
wget https://modelscope.cn/models/Qwen/Qwen3-1.7B-GGUF/resolve/master/Qwen3-1.7B-Q4_K_M.gguf \
  -O ~/edge-mind/models/Qwen3-1.7B-Q4_K_M.gguf
```

### 1.3 启动（两条关键参数）

```bash
bash edge-mind/watchdog_l1.sh
```

脚本核心命令（手动跑等价）：

```bash
docker run -d --name edge-mind --restart unless-stopped --gpus all \
  -p 8103:8080 \
  -v ~/edge-mind/models:/models -v ~/edge-mind/build:/bin64 \
  nvidia/cuda:12.6.3-devel-ubuntu22.04 \
  bash -c "LD_LIBRARY_PATH=/bin64 /bin64/llama-server -m /models/Qwen3-1.7B-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8080 -ngl 99 -c 8192 --cache-reuse 256 --jinja --spec-type ngram-mod"
```

| 参数 | 作用 | 不加的后果 |
|---|---|---|
| `--jinja` | 加载模型自带 chat template | **tool call 变纯文本**（血泪实测） |
| `--spec-type ngram-mod` | n-gram 投机解码 | JSON/复写类输出慢 48% |
| `--cache-reuse 256` | 前缀 KV 复用 | 重复 system prompt 反复重算 |
| `-ngl 99` | 全量进显存 | 部分层落内存，速度腰斩 |

验证：`curl http://快速层机:8103/v1/models` 返回 200。

### 1.4 思考模式必须关

Qwen3 是思考模型，llama.cpp 默认把推理放 `reasoning_content`，`content` 会是 None。
**所有请求加** `"chat_template_kwargs":{"enable_thinking":false}`（hook 里已内置）。

## 2. 分流网关：litellm + hook

### 2.1 目录与配置

```bash
cd gateway
cp .env.example .env
```

`.env`：

```ini
LITELLM_MASTER_KEY=sk-换成你自己的长随机串
BIG_MODEL_API_BASE=http://主力层机IP:端口/v1
BIG_MODEL_API_KEY=主力层的key（没有鉴权就填 placeholder-not-used）
FAST_MODEL_API_BASE=http://快速层机IP:8103/v1
```

### 2.2 起服务

```bash
docker compose up -d
docker logs -f smart-router-gw   # 看到 "Application startup complete" 即成功
```

### 2.3 改 hook 里的两个名字

`hooks/router_hook.py` 默认模型名 `main-model` / `fast-model`，
与 `config.yaml` 一致即可；换名要两边同步改。

## 3. 验证分流全链路

```bash
# 简单题 → 应命中 FAST
curl http://网关:4000/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"main-model","messages":[{"role":"user","content":"0.2吨等于多少公斤？"}]}'

# 难题 → 应命中 HARD-hint
curl http://网关:4000/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"main-model","messages":[{"role":"user","content":"帮我写个Python函数计算阶乘"}]}'

docker logs smart-router-gw 2>&1 | grep smart-router | tail -5
```

期望日志：

```
[smart-router] FAST | 0.2吨等于多少公斤？
[smart-router] HARD-hint | 帮我写个Python函数计算阶乘
```

六种路由标记：`FAST` / `HARD` / `HARD-hint` / `STICKY-FAST` / `STICKY-HARD` / `LONG-CTX`。

## 4. 压测复现

```bash
# 1) 投机解码收益（在快速层机上跑，对比开/关 --spec-type ngram-mod）
python bench/bench_json_l1.py
# 实测: 34.2 → 50.7 tok/s (+48%), 输出逐字节一致（无损）

# 2) 分流延迟分段拆解
export GW_KEY=$LITELLM_MASTER_KEY GW_URL=http://网关:4000/v1/chat/completions
python bench/bench_hook_analyze.py
# 实测: 判题净开销 0.03-0.2s, FAST 题端到端 ≈ 直连 + 0.1s
```

## 5. 客户端接入

任何 OpenAI 兼容客户端：

```python
from openai import OpenAI
client = OpenAI(base_url="http://网关IP:4000/v1", api_key=LITELLM_MASTER_KEY)
r = client.chat.completions.create(model="main-model",
    messages=[{"role": "user", "content": "今天天气不错"}])
```

模型名恒显示 main-model（litellm 保持请求组名），实际路由看网关日志。

## 6. 上线检查清单

- [ ] 快速层 `--jinja` 已加（tool call 结构化验证过）
- [ ] hook 兜底逻辑在：手动 kill 快速层容器，请求应全走主力层不报错
- [ ] master_key 换掉了默认值
- [ ] watchdog 脚本挂了自启（或 systemd 纳管）
- [ ] 网关日志在滚动收集（`[smart-router]` 标记可统计分流比例）
