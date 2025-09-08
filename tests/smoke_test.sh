#!/usr/bin/env bash
set -euo pipefail

: "${BASE_URL:=http://127.0.0.1:8001/v1}"

echo "Hitting $BASE_URL/chat/completions ..."
curl -sS -X POST "$BASE_URL/chat/completions"       -H "Content-Type: application/json"       -d @- <<'JSON'
{
  "model": "gpt-oss-20b",
  "stream": false,
  "messages": [
    {"role":"system","content":"You are a helpful coding assistant."},
    {"role":"user","content":"In one sentence, say hello from the Infinite Context Proxy."}
  ]
}
JSON
echo
