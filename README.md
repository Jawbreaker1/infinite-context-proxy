# Infinite Context Proxy

A lightweight proxy that adds Retrieval‑Augmented Generation (RAG), strict prompt packing with token budgets, and OpenAI‑compatible endpoints in front of a local LM Studio model (GPT‑OSS 20B → 120B later).

## Features
- `/v1/chat/completions` compatible with OpenAI API (streaming and non‑streaming)
- `/v1/responses` streaming compatible with CodexCLI v0.30 (typed SSE events)
  - Emits: `response.created`, `response.output_text.delta`, `response.output_item.done` (message/function_call), `response.completed`, and `response.failed`
  - Function/tool calls are preserved end‑to‑end via `function_call` items (name, arguments, call_id)
- RAG over your codebase via Chroma + sentence-transformers embeddings
- Prompt packing with per‑category budgets (system/history/retrieval) and a global margin
- Stable decoding defaults (temperature=0.0, max_tokens≈4096)
- JSONL logs: latency, input token estimate, retrieved chunk IDs
- Artifacts + Notes persistence in Chroma
  - Captures fenced code blocks from assistant output (```file:...```), stores in a dedicated collection
  - Captures “Decision: … / Next steps: … / Insight: … / Hint: …” lines as Notes
  - Notes CRUD: `POST /notes`, `GET /notes`, `DELETE /notes/{id}`, `DELETE /notes?session=`
- Pinned Notes in prompt
  - “Pinned Notes” system block included before retrieval with its own budget (`budgets.pinned_tokens_cap`)
  - Ensures key insights survive history trimming
- Rolling Summary (optional)
  - Generates concise “Decision/Next steps” bullets every Nth turn and saves as a pinned note
  - Configurable cadence via `summary.trigger_turns` and `summary.update_cadence_turns` (default: 7)
- Debug endpoints (when `ICP_DEBUG=1`)
  - Retrieval: `/debug/collections`, `/debug/retrieval`, `/debug/chunk`
  - Notes/Artifacts: `/debug/notes`, `/debug/artifacts`, `/debug/artifact`
- Greeting-aware gating
  - For short greetings (“hello”, “hi”, “ok”), retrieval is skipped and `tool_choice: none` is applied (unless explicitly provided)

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

To persist artifacts/notes and enable pinned notes/summary across a conversation, include a session header in your requests:

```bash
X-Session-Id: my-session-id
```

CodexCLI typically provides a stable per-run session or you can set one in your environment.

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

Notes/Artifacts debug (when `ICP_DEBUG=1`):

```bash
# list pinned notes for a session
curl 'http://127.0.0.1:8001/debug/notes?session=s1&pinned=true'

# list artifacts for a session
curl 'http://127.0.0.1:8001/debug/artifacts?session=s1&limit=20'

# fetch a specific artifact by id
curl 'http://127.0.0.1:8001/debug/artifact?id=artifact:hello.py:abc123'
```

JSONL logs (`logs/proxy.log`) include events such as `forward_request`, `forward_done`, `ingest_artifacts_added`, `ingest_notes_added`, and `summary_created`.

## Notes
- Token counting uses `tiktoken` (cl100k_base) as a good approximation across models.
- Retrieval is dense via Chroma; set `retrieval.keep_k` to 8–12 as a sweet spot.
- Logs are written to `logs/proxy.log` in JSONL.
- For better quality, increase the model context size in LM Studio and raise `budgets.max_input_tokens` accordingly, keeping a margin.

### Persistence: Artifacts and Notes

Enable artifact and notes capture in `config.yaml`:

```yaml
ingest:
  enable_chat_artifacts: true
  capture_streaming: true           # optional, to capture SSE deltas
  artifacts_collection: assistant_artifacts
notes:
  auto_capture: true                # capture Decision/Next steps/Insight/Hint lines
  min_chars: 10
  pinned_threshold: 2
budgets:
  pinned_tokens_cap: 100            # reserved budget for the “Pinned Notes” block
```

Send `X-Session-Id` header to associate items with a session so they can be reused across turns and listed/deleted.

### Rolling Summary

Enable and configure cadence in `config.yaml`:

```yaml
summary:
  enable: true
  trigger_turns: 7          # first summary at turn 7
  update_cadence_turns: 7   # then every 7 turns
  summary_max_tokens: 64
```

Summaries are stored as pinned notes titled “Rolling Summary” and show up in the “Pinned Notes” system block.

## Troubleshooting

- No notes/artifacts appear
  - Ensure `ingest.enable_chat_artifacts: true` in `config.yaml`.
  - Send a stable `X-Session-Id` header with each request; items are session-scoped.
  - For streaming capture, also set `ingest.capture_streaming: true` to aggregate deltas.
  - Use debug routes (`ICP_DEBUG=1`) to inspect: `/debug/notes?session=...`, `/debug/artifacts?session=...`.

- Rolling summary not showing up
  - Set `summary.enable: true` and verify cadence: `summary.trigger_turns` and `summary.update_cadence_turns` (default 7). For quick testing set `trigger_turns: 1`.
  - For streaming, ensure `ingest.capture_streaming: true` so the proxy can aggregate assistant text.
  - Allocate `budgets.pinned_tokens_cap` so “Pinned Notes” fit in the prompt.
  - Check logs for `summary_created` events in `logs/proxy.log`.

- Retrieval doesn’t seem to run
  - “Greeting-aware gating” skips retrieval on short greetings. Try a more specific user query.
  - Verify index exists: run `python -m indexer.build_index config.yaml` and inspect with `/debug/collections` and `/debug/retrieval?q=...`.
  - Check `retrieval.keep_k`, `min_relevance`, and `per_file_limit`—overly strict thresholds can prune all results.

- Tool calls trigger unexpectedly on first turn
  - The proxy sets `tool_choice: none` for low-intent greetings unless explicitly provided. If you want tools on first turn, set `tool_choice` in the client request.

- Upstream errors or no stream
  - Confirm `model.base_url` points to an OpenAI-compatible server and that `/v1/chat/completions` is available.
  - If the server returns non-SSE JSON for streaming requests, the proxy translates the final message but will not emit deltas (by design).

- Chroma DB path or embedding model issues
  - Ensure `retrieval.chroma_persist_dir` is writable and exists (the indexer creates it).
  - Use the same embedding model for index and runtime retrieval.

## Development

Run tests:

```bash
pip install pytest
pytest -q
```
 
