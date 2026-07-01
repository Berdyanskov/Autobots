#!/usr/bin/env bash
# 架构同步飞书：确定性生成 ARCHITECTURE.md → bot 身份整篇覆盖推送。零 LLM token。
#   conda activate Lang && bash docs/sync_feishu.sh
# 文档：https://fudan-nlp.feishu.cn/wiki/WcNnwDWsZi6eIUkTL0Zc5hcinvc
set -euo pipefail
cd "$(dirname "$0")/.."

DOC_TOKEN="FA1ddcCZooCG8HxjDI1cLOQTnkc"

echo "[1/2] 生成 docs/ARCHITECTURE.md（从代码确定性抽取）…"
PYTHONPATH=src python docs/gen_arch.py

echo "[2/2] bot 身份整篇覆盖推送飞书…"
lark-cli docs +update --api-version v2 --as bot --doc "$DOC_TOKEN" \
  --command overwrite --doc-format markdown --content - < docs/ARCHITECTURE.md

echo "✅ 已同步：https://fudan-nlp.feishu.cn/wiki/WcNnwDWsZi6eIUkTL0Zc5hcinvc"
