# Infinite Context Proxy (Phase 1)

A lightweight proxy that adds Retrieval‑Augmented Generation (RAG), strict prompt packing with token budgets, and OpenAI‑compatible endpoints in front of a local LM Studio model (GPT‑OSS 20B → 120B later).

## Features (Phase 1)
- `/v1/chat/completions` compatible with OpenAI API (streaming and non‑streaming)
- `/v1/responses` streaming compatible with CodexCLI v0.30 (typed SSE events)
  - Emits: `response.created`, `response.output_text.delta`, `response.output_item.done` (message/function_call), `response.completed`, and `response.failed`
  - Function/tool calls are preserved end‑to‑end via `function_call` items (name, arguments, call_id)
- RAG over your codebase via Chroma + sentence-transformers embeddings
- Prompt packing with per‑category budgets (system/history/retrieval) and a global margin
- Stable decoding defaults (temperature=0.0, max_tokens≈4096)
- JSONL logs: latency, input token estimate, retrieved chunk IDs

## Quickstart

### 1) Install deps (venv recommended)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install fastapi uvicorn pyyaml httpx chromadb sentence-transformers tiktoken
```
*(Optional)* If you plan to experiment with hybrid retrieval:
```bash
pip install rank-bm25
```

### 2) Configure
Edit `config.yaml` to point `paths.repos` at the project(s) you want to index, and confirm the LM Studio base URL/port + model name.

### 3) Build the index
```bash
python -m indexer.build_index config.yaml
```
This scans your repos, chunks by function/class‑like regions (~1k tokens), embeds via sentence‑transformers, and upserts into Chroma at `.chroma/`.

### 4) Run the proxy
```bash
export ICP_CONFIG="config.yaml"
uvicorn proxy.rag_proxy:app --host 127.0.0.1 --port 8001 --reload
```

### 5) Smoke test
```bash
./tests/smoke_test.sh
```

If LM Studio is listening at `http://127.0.0.1:1234/v1` the proxy will forward the packed messages and return a response.

## CodexCLI integration
Point CodexCLI at this proxy:
```bash
export OPENAI_BASE_URL="http://127.0.0.1:8001/v1"
export OPENAI_API_KEY="x"  # not used, but many clients require it
```
Then run your usual CodexCLI commands. The proxy injects retrieved context and enforces budgets, while preserving your decoding settings unless overridden.

This proxy translates upstream Chat Completions streaming into OpenAI Responses typed SSE events expected by CodexCLI v0.30, including tool calls.

## Inspecting ChromaDB

Use the CLI to validate what’s stored and debug retrieval quality:

```bash
# list collections
python scripts/chroma_inspect.py list

# collection stats
python scripts/chroma_inspect.py stats --collection code_chunks

# run a quick query and see top results
python scripts/chroma_inspect.py query --text "how packing works" --top-k 5

# fetch a specific chunk by id
python scripts/chroma_inspect.py show --id "proxy/packer.py:100-140"
```

Or enable debug endpoints at runtime:

```bash
export ICP_DEBUG=1
uvicorn proxy.rag_proxy:app --host 127.0.0.1 --port 8001 --reload

# list collections
curl 'http://127.0.0.1:8001/debug/collections'

# inspect retrieval for a query
curl 'http://127.0.0.1:8001/debug/retrieval?q=chunking&k=5'

# fetch a chunk by id
curl 'http://127.0.0.1:8001/debug/chunk?id=proxy/packer.py:100-140'
```

## Notes
- Token counting uses `tiktoken` (cl100k_base) as a good approximation across models.
- Retrieval is dense via Chroma; set `retrieval.keep_k` to 8–12 as a sweet spot.
- Logs are written to `logs/proxy.log` in JSONL.
- For better quality, increase the model context size in LM Studio and raise `budgets.max_input_tokens` accordingly, keeping a margin.

## Development

Run tests:

```bash
pip install pytest
pytest -q
```

## Next steps (Phase 2 sketch)
- Evidence summaries and tool cheat sheets for OpenInterpreter workflows
- Artifact registry and report generator
