# 吃灰显卡打工记 — 本地大模型双机智能分流

> 一张吃灰的 GTX 1060，给本地大模型当"前台"：简单题它秒答，难题才交给主力模型。
> **简单题快 3.6 倍，首字延迟快 40 倍，全程零 API 费用。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![litellm](https://img.shields.io/badge/gateway-litellm-green)

## 📊 实测数据（生产环境，非实验室理想值）

| 指标 | 改造前（全走大模型） | 改造后（智能分流） | 提升 |
|---|---|---|---|
| 简单题平均耗时 | 6.57s | **1.82s** | **3.6×** |
| 首字延迟（TTFT） | 1.7s | **0.04s** | **40×** |
| 投机解码（JSON 复写场景） | 34.2 tok/s | **50.7 tok/s** | **+48%** |
| 分流判题开销 | — | **55-70ms** | 可忽略 |
| API 费用 | — | **¥0** | 本地全栈 |

## 🏗️ 架构

```mermaid
flowchart LR
    A[客户端<br/>统一模型名 main-model] --> B[litellm 网关 :4000<br/>smart-router hook 判题]
    B -->|SIMPLE| C[快速层 :8103<br/>GTX 1060 + Qwen3-1.7B<br/>llama.cpp ngram-mod]
    B -->|HARD| D[主力层<br/>大模型机 RTX 3060]
    B -.->|可选: 超长 / 主力层故障<br/>CLOUD_FALLBACK=1| E[云端兜底<br/>OpenAI 兼容 API]
    C -.->|难题特征词/长上下文<br/>强制回主力| D
```

**路由优先级栈**（hook 内，先命中先生效）：

```
云端兜底(可选,默认关,>190k字符) → 本地裁剪(>120k字符) → 空输入 → 长上下文锁定(>4000字)
→ 超400字早退 → 难题特征词 → 会话粘性(30min) → 1.7B 判题(55-70ms)
```

设计哲学：**保守宁左勿右**。判题拿不准一律走主力层——误判 hard 只慢 2 秒但答案更好；
误判 fast 是答案质量事故。hook 任何异常兜底放行主力层，分流层故障不影响主链路。

## 🚀 快速开始

前提：一台跑大模型的机器（主力层）+ 一张任意支持 CUDA 的卡（哪怕是 1060 这种老卡）。

### 1. 快速层（小模型机）

```bash
# 下载 Qwen3-1.7B-Q4_K_M.gguf 到 edge-mind/models/
# 编译 llama.cpp CUDA 版（或直接用预编译二进制）
bash edge-mind/watchdog_l1.sh   # 自动拉起容器，带 ngram-mod 投机解码
```

### 2. 分流网关（任一台机器）

```bash
cd gateway
cp .env.example .env   # 填两个地址和你的 master key
docker compose up -d
```

### 3. 验证分流

```bash
curl http://网关:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -d '{"model":"main-model","messages":[{"role":"user","content":"3.7公斤等于多少克？"}]}'
# 看容器日志: docker logs smart-router-gw | grep smart-router
# 出现 [smart-router] FAST → 分流成功
```

📖 详细部署步骤见 [docs/TUTORIAL.md](docs/TUTORIAL.md)，避坑指南见 [docs/PITFALLS.md](docs/PITFALLS.md)。

## 📁 仓库结构

```
├── gateway/            # litellm 分流网关
│   ├── hooks/router_hook.py    # 核心: 判题+粘性+上下文裁剪+可选云端兜底 (生产验证版)
│   ├── config.yaml             # 网关配置模板
│   └── docker-compose.yml
├── edge-mind/          # 快速层 (小模型)
│   └── watchdog_l1.sh          # 看门狗: 断电自愈自动拉起
├── bench/              # 压测脚本 (复现本文数据)
│   ├── bench_json_l1.py        # ngram-mod 投机解码压测
│   └── bench_hook_analyze.py   # 分流延迟分段计时
└── docs/               # 教程 + 踩坑清单
```

## 🎯 为什么这么做

大模型慢的真相：**agent 场景 77% 的时间花在 prefill**（社区 3 万请求实证），
decode 优化（投机解码等）只解决一半问题。所以这个方案同时打三张牌：

1. **分流**——简单请求根本不该劳驾大模型（省 40× 首字延迟）
2. **投机解码**——decode 侧白嫖 +48%（零模型成本，n-gram 草稿）
3. **会话粘性**——路由横跳会打失效两端 KV 缓存，锁死同会话路由

## 🛡️ 长会话保护与云端兜底

Agent 长会话才是真正的性能杀手：生产实测 3060 冷 prefill 约 **386 tok/s**，
100k token 要 260 秒，150k 必撞客户端约 300 秒超时，且同一会话每轮全量重算。
hook 里加了两层保护（客户端无感）：

1. **双阈值分流**（实测 chars/token 1.8~2.2，冷 prefill 386 tok/s，客户端约 300s 超时）：
   - `TRIM_LOCAL_CHARS`（默认 120,000 字符 ≈ 55–67k token）～`CLOUD_CHARS`（默认 190,000 字符 ≈ 86–106k token）：
     确定性裁剪旧消息，保留 system + 最近 6 条完整，更早消息首尾各留 800 字；
     不改消息条数、角色和 `tool_call` 配对，输出确定性以免破坏 KV / prompt cache。
   - 原始 prompt > `CLOUD_CHARS` 或主力层探活失败 → **可选云端兜底**（默认关闭），
     整段切 `cloud-model`（**不裁剪，保住完整上下文**）。
2. **三级兜底链**：`main-model` 直连失败 → `cloud-model`；`cloud-model` 失败/429/额度耗尽 → `cloud-free-model`。
   前者由 `router_settings.fallbacks` 接管，后者同样由原生 `fallbacks` 接管；"本地太慢"则由 hook 主动分流。

开启方式见 `gateway/.env.example`：填 `CLOUD_API_BASE` / `CLOUD_API_KEY` 并设 `CLOUD_FALLBACK=1`。
生产实测：144k→60k 字符裁剪后本地 52.7s、189k→72k 本地 64.0s、210k 字符切云端 **10.9s**，均 200；
短请求 100% 留本地。`[router-result]` 日志逐条记录最终模型、耗时与 fallback 次数。

**二级兜底（防免费额度耗尽）**：`cloud-free-model` 默认 OpenRouter 免费层
`nvidia/nemotron-3-ultra-550b-a55b:free`（1M 上下文、支持 tools）。
实测短请求 **1.9s**、工具调用 **2.0s**、30k 字符长上下文 **9.6s**；模拟上游失败时
`x-litellm-attempted-fallbacks: 1` 自动切换成功。填 `OPENROUTER_API_KEY` 即启用，不改 hook。

> ⚠️ **数据出境**：云端兜底会把完整会话内容发往公网 API，含本地路径、代码和工具输出。
> 务必先确认合规范围；不确定就保持 `CLOUD_FALLBACK=0`。
> 另外注意：LiteLLM 原生 `fallbacks` 只在**请求失败**时切换，兜不了"本地太慢"——
> 客户端先于网关断开时它一次都不会触发，所以慢请求必须由 hook 主动分流。
> 免费层还有硬上限（OpenRouter 未充值 50 次/天、且可能允许 provider 用 prompt 训练），
> 只当"最后一道保险"，不能当主力替身。

## ⚠️ 已知限制

- 判题模型是小模型（1.7B），复杂指令的判题准确率有限 → 保守策略兜底，误判无害
- 粘住 hard 的会话 30 分钟内简单题也走主力层（已知代价，可接受）
- 前缀缓存命中率是第一杠杆（93.9%），比任何 decode 优化收益都大
- 云端兜底质量取决于所选云端模型，定位是"超时/故障兜底"而非主力替身

## 🎬 系列导航

| 集 | 主题 | 仓库 |
|---|---|---|
| **EP1** | **老显卡给大模型当前台（分流提速 3.6×）（本仓库）** | 本仓库 |
| EP2 | 主力机调优实录（35→71 tok/s） | [local-llm-tuning](https://github.com/cx08080088/local-llm-tuning) |
| EP3 | ComfyUI 出图不炸显存（8G 卡） | [local-comfyui-pack](https://github.com/cx08080088/local-comfyui-pack) |
| EP4 | 自建聊天 APP | [freechat-selfhosted](https://github.com/cx08080088/freechat-selfhosted) |
| EP5 | 给老婆做的减脂 APP · 一套代码跑 5 端 | [chili-fatloss-app](https://github.com/cx08080088/chili-fatloss-app) |
| EP6 | 自托管文件盘，替代网盘 | [self-hosted-file-manager](https://github.com/cx08080088/self-hosted-file-manager) |
| EP7 | 律所数字化 · 线索到立案全流程 | [legal-assistant-stack](https://github.com/cx08080088/legal-assistant-stack) |
| EP8 | 闲鱼运营 · 自己当老板 | [xianyu-ops-lab](https://github.com/cx08080088/xianyu-ops-lab) |
| EP9 | 自己搭建私域直播平台 | [private-live-stack](https://github.com/cx08080088/private-live-stack) |
| EP10 | 灵貂网络 · 赋能企业 | [lynferret-enterprise](https://github.com/cx08080088/lynferret-enterprise) |

> 第二集里有本方案的"另一半"：分流解决的是"谁来回"，第二集解决"跑得快"——
> 简单题快 3.6 倍只是开始，主力机不调优，难题照样拖垮全链路。


## 📜 License

[MIT](LICENSE) — 随便用，有用的话回来说一声就很高兴。

---
*配套视频见视频号，欢迎交流踩坑经验。*
