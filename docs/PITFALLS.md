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

---

*持续更新。踩了新坑欢迎提 issue/PR。*
