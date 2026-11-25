#!/usr/bin/env sh
# 从 CosyVoice 的 gen_config.yaml 读取 音频 / 字幕 / 原文稿，同步到 assets/audio/。
# 源配置取 COSYVOICE_CONFIG 环境变量，其次 .env，最后用默认路径。
# 同步结果：audio.<源格式>、audio.srt、audio.txt
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST="$ROOT/assets/audio"
CONFIG=${COSYVOICE_CONFIG:-$(sed -n 's/^COSYVOICE_CONFIG=//p' "$ROOT/.env" 2>/dev/null | head -1)}
CONFIG=${CONFIG:-/Volumes/T9/code/CosyVoice/gen_config.yaml}

[ -f "$CONFIG" ] || { echo "找不到 CosyVoice 配置：$CONFIG（用 COSYVOICE_CONFIG 指定）" >&2; exit 1; }

SRC_DIR=$(cd "$(dirname "$CONFIG")" && pwd)

# 取 yaml 中某个键的标量值（去掉行尾注释、首尾空白与引号）
get_value() {
  sed -n "s/^[[:space:]]*$1:[[:space:]]*\(.*\)$/\1/p" "$CONFIG" \
    | head -1 | sed 's/[[:space:]]*#.*$//; s/[[:space:]]*$//; s/^"//; s/"$//'
}

# 配置里的相对路径以配置文件所在目录为基准
resolve() {
  case "$1" in
    /*) printf '%s' "$1" ;;
    *) printf '%s/%s' "$SRC_DIR" "$1" ;;
  esac
}

AUDIO=$(get_value out)
SRT=$(get_value srt)
SCRIPT=$(get_value text_file)

[ -n "$AUDIO" ] || { echo "配置里缺少 out（音频路径）：$CONFIG" >&2; exit 1; }

AUDIO_PATH=$(resolve "$AUDIO")
[ -f "$AUDIO_PATH" ] || { echo "音频不存在：$AUDIO_PATH" >&2; exit 1; }

mkdir -p "$DEST"
EXT=${AUDIO_PATH##*.}
cp "$AUDIO_PATH" "$DEST/audio.$EXT"
synced="audio.$EXT"

if [ -n "$SRT" ]; then
  SRT_PATH=$(resolve "$SRT")
  if [ -f "$SRT_PATH" ]; then
    cp "$SRT_PATH" "$DEST/audio.srt"
    synced="$synced audio.srt"
  else
    echo "提示: 字幕不存在，已跳过：$SRT_PATH" >&2
  fi
fi

if [ -n "$SCRIPT" ]; then
  SCRIPT_PATH=$(resolve "$SCRIPT")
  if [ -f "$SCRIPT_PATH" ]; then
    cp "$SCRIPT_PATH" "$DEST/audio.txt"
    synced="$synced audio.txt"
  else
    echo "提示: 原文稿不存在，已跳过：$SCRIPT_PATH" >&2
  fi
fi

echo "已同步：$synced -> $DEST"
