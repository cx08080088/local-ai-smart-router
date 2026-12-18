# 快速层看门狗: 等 llama-server 二进制 + GGUF 就绪后自动拉起 llama-server 容器
# 用途: 冷启动/断电恢复场景下自动重建快速层 (GTX 1060 跑 Qwen3-1.7B-Q4_K_M 实测可用)
#
# 使用: 改 MODEL_DIR/BUILD_DIR 两个路径后, nohup bash watchdog_l1.sh &
# 依赖: nvidia-container-toolkit + nvidia/cuda:12.6.3-devel-ubuntu22.04 镜像

MODEL_DIR=$HOME/edge-mind/models
BUILD_DIR=$HOME/edge-mind/build
GGUF=$MODEL_DIR/Qwen3-1.7B-Q4_K_M.gguf
LOG=$HOME/edge-mind/watchdog.log
# GGUF 预期字节数 (用于确认下载完整; 不确定就填实际大小)
EXPECT=1107409472

echo "$(date '+%F %T') watchdog start" >> $LOG
for i in $(seq 1 240); do
  BSZ=$(stat -c%s $GGUF 2>/dev/null || echo 0)
  if [ -f $BUILD_DIR/llama-server ] && [ "$BSZ" = "$EXPECT" ]; then
    echo "$(date '+%F %T') 前置条件齐备 binary+GGUF" >> $LOG
    if docker ps --format '{{.Names}}' | grep -q '^edge-mind$'; then
      echo "$(date '+%F %T') edge-mind 已在运行，退出" >> $LOG; exit 0
    fi
    docker rm -f edge-mind 2>/dev/null
    # 关键参数:
    #   --jinja                不加则 tool call 变纯文本 (社区共识+实测)
    #   --spec-type ngram-mod  n-gram 投机解码, JSON 复写场景 +48% (34.2→50.7 tok/s)
    #   --cache-reuse 256      前缀缓存
    docker run -d --name edge-mind --restart unless-stopped --gpus all \
      -p 8103:8080 \
      -v $MODEL_DIR:/models \
      -v $BUILD_DIR:/bin64 \
      nvidia/cuda:12.6.3-devel-ubuntu22.04 \
      bash -c "LD_LIBRARY_PATH=/bin64 /bin64/llama-server -m $GGUF \
      --host 0.0.0.0 --port 8080 -ngl 99 -c 8192 --cache-reuse 256 --jinja \
      --spec-type ngram-mod" \
      >> $LOG 2>&1
    echo "$(date '+%F %T') llama-server 已启动 容器=edge-mind" >> $LOG
    exit 0
  fi
  sleep 15
done
echo "$(date '+%F %T') 超时60分钟退出" >> $LOG
