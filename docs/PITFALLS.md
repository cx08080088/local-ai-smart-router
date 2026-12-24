# 踩坑清单（全部真实踩过，每条都花了时间）

> 按"症状 → 根因 → 解法"组织。遇到怪问题先来这里对症状。

## 一、litellm hook 接入

### 1. custom_callback_path 静默失效
- **症状**：配置写了 `custom_callback_path: hooks/router_hook`，不报错但 hook 完全不生效。
- **根因**：`main-stable` 镜像的 litellm 根本没有这个键（grep 源码零命中），静默忽略。
- **解法**：用 `callbacks: router_hook.my_custom_handler`（模块.实例 形式）+
  compose 里加 `PYTHONPATH: /app/hooks` + 挂载 `./hooks:/app/hooks:ro`。

### 2. compose 环境变量覆盖代码默认值
- **症状**：改了 Python 代码里的模型名/地址，容器里跑的还是旧值。
- **根因**：compose `environment` 的同名环境变量优先级高于代码默认值。
- **解法**：要么改 compose，要么代码里 `os.environ.get(...)` 与 compose 保持一致。

### 3. 响应 model 字段恒显示请求名
- **现象**：分流后响应里 `model` 还是 `main-model`。
- **结论**：这是 litellm 的正常行为（保持请求组名），分流情况只能看容器日志。

## 二、hook 路由逻辑

### 4. 长上下文检查放错位置
- **症状**：`LONG-CTX` 分支永远不触发，长输入全部静默放行。
- **根因**：放在了 `len(user_text)>400` 早退**之后**——长输入先被早退拦走了。
- **教训**：早退链的顺序 = 优先级。最终顺序：空输入 → LONG-CTX → 超400字 → 特征词 → 粘性 → 判题。

### 5. 特征词与粘性打架
- **症状**：粘住 fast 的会话里出"写代码"类硬题，被送进 1.7B，答案质量崩。
- **解法**：难题特征词检查提到粘性**之前**（宁左勿右：误判 hard 只慢 2s，误判 fast 是质量事故）。

### 6. pgrep 自匹配 & docker logs 不清空
- `pgrep -f xxx` 会匹配到自己的命令行，先 `grep -v` 排除。
- `docker logs` 重启不清空，`grep | tail` 会混新旧日志，重要结论要带时间过滤。

## 三、llama.cpp / 快速层

### 7. 容器缺 libgomp 起不来
- **症状**：ubuntu:22.04 基础镜像跑 llama-server 报 libgomp 缺失/动态库找不到。
- **解法**：基础镜像用 `nvidia/cuda:12.6.3-devel-ubuntu22.04`，编译后
  `cp -a build/bin/. /out/` 全拷，运行时 `LD_LIBRARY_PATH=/bin64`。

### 8. Pascal 老卡（1060）选 CUDA 版本
- CUDA 13 弃 Pascal；PyTorch 2.15 起无 Pascal wheel。**锁 CUDA 12.6 编译**。
- vLLM 要求 sm_75+，Pascal 用户直接绕行，llama.cpp 是唯一主流路。

### 9. Qwen3 思考模型 content=None
- **症状**：请求正常返回但 `content` 是 None，答案全在 `reasoning_content`。
- **根因**：Qwen3 是思考模型，llama.cpp 默认开启思考。
- **解法**：请求体加 `"chat_template_kwargs":{"enable_thinking":false}`。

### 10. tool call 变纯文本
- **根因**：没加 `--jinja`，模型自带 chat template（含 tool call 格式）没加载。
- **解法**：启动参数加 `--jinja`。实测修复后能产出结构化 tool_calls。

### 11. GGUF 断电截断
- **症状**：下载中断后 llama-server 起不来或胡言乱语。
- **解法**：`curl -C -` 续传；watchdog 里用预期字节数校验完整性后再启动。

## 四、投机解码（ngram-mod）

### 12. 收益场景要选对
- JSON 复写/模板化输出：**+48%**（34.2→50.7 tok/s）
- 长重复 prompt + 长输出（draft 命中大段重复）：实测可达 140 tok/s
- 纯 novel 文本：收益有限甚至负（草稿全被拒白付验算）
- **无损保证**：投机解码输出与不开逐字节一致，放心开。

### 13. 大模型引擎侧的投机解码别乱动
- 教训：生产引擎的 drafting 参数切 prompt-lookup，launch 层枚举校验直接拒启，停机 3 分钟。
- 通用教训：**launch 层合法枚举 < 引擎层真实能力**；改参前先查 `--help` 的合法值；
  重启后必须核验进程参数，不能信命令链 exit 0（无 sudo 的 systemctl restart 会静默失败）。

## 五、调度与缓存（收益最大的暗线）

### 14. 生产速度只有压测一半是正常的
- 压测 decode 67.5 tok/s，生产中位 35.1（4.5 万样本）。
- 根因：agent 场景 77% 时间在 prefill（社区 3 万请求实证），压测测的是 decode。
- **第一杠杆是前缀缓存命中率**（我们 93.9%），比任何 decode 优化收益都大。

### 15. 路由横跳 = 缓存杀手
- 同一会话在两台机器间横跳，两端 KV 缓存全失效。
- 解法：会话粘性（30min TTL），粘住后免判题直走，同时保护两端缓存。

### 16. 缓存预算别贪大
- RAM cache 加大预算会挤压 expert/page cache，命中率高（>90%）时不动最优。
- 出现 SSD spill 激增再考虑加预算，并盯内存水位。

## 六、长会话与云端兜底

### 17. LiteLLM `fallbacks` 兜不了"慢"
- **症状**：配了 `router_settings.fallbacks` + `timeout: 600`，主力层冷 prefill 400 秒仍不切云端，
  客户端 300 秒先断，fallback 一次没触发。
- **根因**：`fallbacks` 只在请求**失败**（超时/5xx/断连）时切换；网关 600s 比客户端 300s 长，
  网关眼里请求一直"正常进行中"。
- **解法**：在 `async_pre_call_hook` 里按 prompt 长度主动改写 `data["model"]`；
  调小网关 timeout 会误杀 260s 本可成功的 100k 请求，不推荐。

### 18. 裁剪必须确定性，否则越裁越慢
- **症状**：加了历史裁剪后 prompt cache 命中率暴跌。
- **根因**：裁剪结果随消息条数/时间波动，每轮前缀都变，缓存全失效。
- **解法**：固定阈值 + 固定保留条数 + 固定首尾长度，同样输入必得同样输出；
  只改 `content`，绝不改消息条数、角色、`tool_call_id` 配对。

### 19. 多模态历史里的旧图片块会偷偷膨胀
- **症状**：文本裁剪后请求仍超长，图片块原样留在旧消息里。
- **解法**：裁剪时只保留最近 1 轮的图片块，更早的替换为 `[ctx-trim: image omitted]` 文本占位。

### 20. compose 改了 `env_file` / `environment` 后 `docker restart` 不生效
- **症状**：加了 `env_file: .env`，`docker exec ... env` 里却看不到新变量。
- **根因**：`docker restart` 复用旧容器配置，不会重新读 compose。
- **解法**：`docker compose up -d --force-recreate`；密钥放 `.env`（600）并用
  `api_key: os.environ/VAR`，不要写进 `config.yaml` 明文。

### 21. 免费云端兜底不是无限量，别当主力用
- **症状**：主云端免费额度用尽后切到 OpenRouter 免费层，跑几十次就 429。
- **根因**：OpenRouter 未充值账号 `:free` 模型合计 **50 次/天**（20 RPM），
  且 `/api/v1/key` 的日预算可能只有 $0.0001；免费模型 provider 还可能用 prompt 训练。
- **解法**：二级兜底只做最后保险；长期稳定需求用付费 provider 或本地主力层。
  选模型时实测：推理型模型（如 `liquid/lfm-3-1.7b:free`）默认强制 reasoning 且无法关闭，
  `max_tokens` 小于 ~512 会返回空正文；`nvidia/nemotron-3-ultra-550b-a55b:free` 128 即可直出且支持 tools。

### 22. 裁剪阈值和云端阈值共用同一个常量 = 裁剪成了死代码
- **症状**：开启 `CLOUD_FALLBACK=1` 后日志里只有 `[cloud-fallback]`，从来没有 `[ctx-trim]`；
  所有中长会话整段发往公网，出境面翻倍。
- **根因**：`_maybe_cloud()` 在 `async_pre_call_hook` 里先执行，且和 `_trim_context()` 用同一个
  `TRIM_CHARS`；只要超阈值就先切云端，裁剪分支永远到不了。
- **解法**：拆成两个常量：`TRIM_LOCAL_CHARS`（默认 120,000，本地裁剪）与 `CLOUD_CHARS`（默认 190,000，切云端）。
  阈值要按实测 chars/token 比和断连起点反推，别拍脑袋；同时加 `async_log_success_event`
  打印 `[router-result] model=... | Xs | fallback=...`，否则复盘只能靠外层日志反推。

---

*持续更新。踩了新坑欢迎提 issue/PR。*
