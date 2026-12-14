# Cutover: Rust ↔ Python per surface

The Python implementation (baseline 59525d9 plus this checkout's
`delivery.py`) stays in the tree. Cutover is per-surface selection,
not deletion: run the Rust binary, or fall back to the Python entry
point, with the same `.env` keys and the same external
LiteLLM/OpenAI-compatible endpoint (`OPENAI_BASE_URL`) either way.
No other change is needed to switch back.

Build once (shared cache optional):

```bash
export CARGO_TARGET_DIR=/tmp/ii-port-53616-target
cargo build --manifest-path rust/Cargo.toml --locked --bins
```

## Start commands

| Surface | Rust (one command) | Retained Python (select this instead) |
| --- | --- | --- |
| CLI | `cargo run --manifest-path rust/Cargo.toml --locked --bin ii-researcher -- --question "your question here" --stream` | `python ii_researcher/cli.py --question "your question here" --stream` |
| API | `cargo run --manifest-path rust/Cargo.toml --locked --bin ii-researcher-api` (0.0.0.0:8000; override `II_RESEARCHER_API_HOST`/`II_RESEARCHER_API_PORT`) | `python api.py` (uvicorn 0.0.0.0:8000) |
| MCP | `cargo run --quiet --manifest-path rust/Cargo.toml --locked --bin ii-researcher-mcp` (stdio; MCP client JSON is in [rust/README.md](../README.md#mcp) — `mcp install` registers Python only and cannot select this binary) | `python mcp/server.py` (here `mcp install mcp/server.py -f .env` does apply) |
| Compose stack | `OPENAI_BASE_URL=http://litellm:4000 docker compose --profile litellm up --build -d` (builds `docker/Dockerfile.api-rust` for the existing `api` service; needs a supplied `litellm_config.yaml`) | In `docker-compose.yml` `api.build`, set `dockerfile: docker/Dockerfile.api` and replace the startup `command` with `python api.py`, then `docker compose up --build -d` |
| Frontend | `cd frontend && npm install && NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev` | Same — the UI is implementation-agnostic and needs no switch |

All commands in this table are copyable from the repository root
(the frontend row `cd`s into `frontend/` first). The inline
`OPENAI_BASE_URL=http://litellm:4000` in the Compose row wins over a
copied `.env.example` (whose `http://localhost:4000` default is
unreachable inside a container); without the profile, use
`OPENAI_BASE_URL=https://your-litellm.example docker compose up --build -d`.

Notes on the Rust side:

- CLI flags match Python: `--question` (required), `--stream`,
  `--save-report`, `--report-type basic|advanced` (default `basic`).
  Argument errors exit 2; run failures exit 1 with the error on stderr.
- The API binary takes no `--help` flag; it starts serving at once.
  `GET /search` without `question` returns `{"error":"Question is required"}`.
- MCP stdout carries MCP messages only. Discovery was verified by
  hand: `initialize` answers server `II-Researcher` 0.1.6 and
  `tools/list` returns the single `search` tool (required string
  `question`). The MCP handler runs one non-streaming advanced report.
- Compose renders with credentials absent. The default
  `OPENAI_BASE_URL=http://litellm:4000` inside Compose only resolves
  with `--profile litellm`; otherwise set `OPENAI_BASE_URL` in `.env`
  to an external endpoint. The frontend image receives
  `NEXT_PUBLIC_API_URL` as a build arg (browser-reachable, default
  `http://localhost:8000`); changing it requires a rebuild because
  `NEXT_PUBLIC_*` values are inlined at build time.
- Browser scraping under Compose is not wired: the `api` container
  has no WebDriver service and the default endpoint
  `http://127.0.0.1:4444` is container loopback. The public seam
  (`WebDriverHttpFactory::new(endpoint)`) accepts a configured
  endpoint for library embedders; Compose pass-through is deferred
  (item 4 below).

## Rollback recipe (one way, per surface)

Selection is the rollback: nothing above overwrites or removes the
Python files, `pyproject.toml`, `uv.lock`, or the Python release
workflows. To revert a surface, stop the Rust process/container and
run the Python command in the table. To revert the Compose `api`
service specifically, apply the two-line `docker-compose.yml` change
in the table (Dockerfile swap + `command: python api.py`;
`docker/Dockerfile.api` is unchanged and remains the rollback path)
and rebuild. `git status` should show no Python distribution files
modified by the cutover itself.

## Explicitly deferred integrations

These are **not** part of the Rust cutover. Each stays Python-only or
external until a separate decision ports it:

1. **Research delivery** — `ii_researcher/delivery.py` (post-baseline,
   axiom `AX-II-RESEARCH-DURABLE-DELIVERY`): Selfactor artifact/Brain
   publishing with checkpoints and per-destination retry. The Rust CLI
   is effectively local-only (like `II_RESEARCH_LOCAL_ONLY=1`); its
   stdout contract is unaffected (delivery output was stderr-only).
2. **HTML report branch** — optional track H01–H06 at commit 8d6ac9d
   (standalone HTML artifact + private publisher). Not in the core
   port; the Rust CLI saves Markdown only (`--save-report`).
3. **II-Search-CIR-4B demo** — optional track D01–D19 (Gradio UI,
   corpus server, isolated Python executor). Excluded from core
   builds; the demo stays on its Python sources.
4. **Browser cookie/overlay behavior and Compose WebDriver** — the
   baseline `overlay.js` is missing (every Python browser scrape
   failed on it) and the legacy Google cookie bootstrap is omitted
   by design (R43). The Rust browser adapter uses isolated WebDriver
   sessions against an external driver service instead; under
   Compose no driver service is wired and the default
   `http://127.0.0.1:4444` endpoint is container loopback, although
   the public seam accepts a configured endpoint
   (`WebDriverHttpFactory::new(endpoint)`).
5. **ftfy remainder** — `cleantext`'s full mojibake heuristics are
   narrowed to strict whole-run repair + NFC (R33 note in the source
   map); remaining ftfy behavior is deferred.
6. **Unused Python prompt templates** — the ten `utils/prompt.py`
   templates have no baseline caller and were not ported (R07).
7. **Rust distribution/release** — there is no Rust release workflow
   and no binary publishing yet. Python PyPI/TestPyPI publishing
   (`release_pypi.yaml`, `release_testpypi.yaml`) is unchanged; its
   future is a separate release decision (see source map R96).
8. **Bundled LiteLLM proxy config** — `litellm_config.yaml` is
   operator-supplied (not checked in); the proxy itself stays an
   external service in both implementations.

## Verification gates for calling cutover done

- `cargo test --manifest-path rust/Cargo.toml --locked` green
  (`.github/workflows/rust.yml`, R94), with the R89 frontend-SSE,
  R90 CLI, and R91 MCP entry-point suites present and passing.
- `docker compose config` renders; the exact
  `OPENAI_BASE_URL=http://litellm:4000 docker compose --profile litellm up --build -d`
  (or the external-endpoint form) serves the frontend on :3000 and
  SSE on :8000.
- One scripted question completes through each surface (CLI stdout,
  API SSE stream, MCP `tools/call`) against a stubbed or configured
  model endpoint, and the Python fallback command still starts.
