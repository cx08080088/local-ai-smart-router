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
- [ ] 双阈值裁剪已生效（`TRIM_LOCAL_CHARS`～`CLOUD_CHARS` 请求出现 `[ctx-trim]`，超 `CLOUD_CHARS` 出现 `[cloud-fallback]`）
- [ ] 云端兜底按需开启（默认关；开启前确认数据出境合规）
- [ ] `[router-result]` 日志可见最终模型/耗时/fallback

## 7. 长会话保护与可选云端兜底

### 7.1 为什么需要

主力层冷 prefill 实测约 386 tok/s：100k token ≈ 260 秒，150k ≈ 390 秒。
客户端常在 300 秒左右先断开，此时网关侧仍在正常排队，不会判定失败。
Agent 每轮把完整工具输出回灌 messages，prompt 单调膨胀，同一会话会连续多轮全量重算。

### 7.2 双阈值保护（hook 内置）

| 层 | 触发条件 | 动作 |
|---|---|---|
| 原样本地 | 任意请求 ≤ `TRIM_LOCAL_CHARS`（默认 120,000 字符 ≈ 55–67k token） | 不裁剪，走主力层 |
| 确定性裁剪 | `TRIM_LOCAL_CHARS` < 请求 ≤ `CLOUD_CHARS`（默认 190,000 字符 ≈ 86–106k token） | system + 最近 6 条完整保留，更早消息首尾各 800 字；单条上限 12,000；只改 content，不改消息条数/角色/tool_call 配对 |
| 云端兜底（可选） | 原始 prompt > `CLOUD_CHARS` **或** 主力层探活失败 | 整段切 `cloud-model`，**不裁剪**；10s 探活 TTL，401 视为存活 |

两者互斥：命中云端兜底时跳过裁剪和 `max_tokens` 抬升。
**别把裁剪阈值和云端阈值设成同一个值**——那样开启云端兜底后裁剪永远触发不到，
所有中长会话都会整段出公网。生产实测断连起点约 110k tokens（≈ 200–240k chars），
所以切云端阈值取 190k chars；裁剪目标取 120k chars（≈ 143–175s prefill，留 125s+ 余量）。

### 7.3 开启云端兜底

```bash
cd gateway
# 1. config.yaml 的 cloud-model 改成你的云端模型（任意 OpenAI 兼容 API）
# 2. .env 追加：
#    CLOUD_API_BASE=https://your-provider.example/v1
#    CLOUD_API_KEY=sk-...
#    CLOUD_FALLBACK=1
#    BIG_MODEL_HEALTH_URL=http://192.168.1.100:8080/v1/models
docker compose up -d
```

验证：

```bash
docker logs smart-router-gw | grep -E 'cloud-fallback|ctx-trim'
# 超长请求应出现 [cloud-fallback] LONG-CTX | N chars -> cloud-model
# 短请求应出现 [smart-router] FAST / HARD，不应触发云端
```

> ⚠️ 开启即意味着超长会话完整内容（含本地路径、代码、工具输出）发往公网 API。
> 不确定合规范围就保持 `CLOUD_FALLBACK=0`，只享受本地裁剪。

### 7.4 三级兜底：主力层失败 → 云端 → 免费备胎

`config.yaml` 已预置 `router_settings.fallbacks`：
- `main-model` 直连失败（5xx/断连，而探活仍显示存活）→ `cloud-model`；
- `cloud-model` 失败、429 或免费额度耗尽时，LiteLLM 在 `num_retries` 用尽后自动切到
  `cloud-free-model`（默认 OpenRouter 免费层 `nvidia/nemotron-3-ultra-550b-a55b:free`）。

```bash
# .env 追加（不填则备用模型不可用，不影响主链路）
OPENROUTER_API_KEY=sk-or-v1-...
docker compose up -d --force-recreate
```

验证（响应头出现 `x-litellm-attempted-fallbacks: 1` 即生效）：

```bash
curl -i http://网关:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"cloud-model","messages":[{"role":"user","content":"1+1等于几？"}]}'
```

实测（2026-12-23）：该免费模型短请求 1.9s、tools 调用 2.0s、30k 字符长上下文 9.6s。
注意免费层限制：OpenRouter 未充值账号 50 次/天，且 `data_policy.free_model_training_disabled`
默认 `false`（可能被用于训练）；生产里只把它当最后一道保险。
