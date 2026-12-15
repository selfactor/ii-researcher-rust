# II-Researcher (Rust port)

Rust port of the Python II-Researcher baseline (59525d9): one Cargo
package, `ii-researcher` 0.1.6, with a library and three binaries —
`ii-researcher` (CLI), `ii-researcher-api` (streaming HTTP API), and
`ii-researcher-mcp` (MCP stdio server). The Python implementation stays
in this repository until cutover; see [docs/cutover.md](docs/cutover.md)
for the command to select either implementation per surface, and
[docs/source-map.md](docs/source-map.md) for the per-file inventory.

Requirements: a Rust toolchain (edition 2021) for building from source.
There is no Python requirement for the Rust binaries. LiteLLM (or any
other OpenAI-compatible server) stays an external service reached over
HTTP — the Rust code never embeds it.

## Configuration

Copy the example env file and fill in the keys your providers need
(existing environment variables take precedence over `.env`):

```bash
cp .env.example .env
# edit .env: OPENAI_API_KEY, and the key for each selected provider
```

Provider prerequisites:

| Key | Required when |
| --- | --- |
| `OPENAI_API_KEY` | always (sent as a bearer token to `OPENAI_BASE_URL`) |
| `OPENAI_BASE_URL` | always; point at your LiteLLM proxy or other OpenAI-compatible endpoint (default `http://localhost:4000`) |
| `SERPAPI_API_KEY` | `SEARCH_PROVIDER=serpapi` (default) |
| `TAVILY_API_KEY` | `SEARCH_PROVIDER=tavily` or `SCRAPER_PROVIDER=tavily_extract` |
| `FIRECRAWL_API_KEY` | `SCRAPER_PROVIDER=firecrawl` (default) |
| Jina credentials | `SEARCH_PROVIDER=jina` or `SCRAPER_PROVIDER=jina` |
| `DEEPSEEK_API_KEY` | only inside your LiteLLM config if `r1` routes to DeepSeek |

The full key list (models, timeouts, compression) is in `.env.example`
at the repository root; the Rust binaries read the same keys with the
same defaults. Optional but useful: `USE_LLM_COMPRESSOR=TRUE` with
`FAST_LLM=gemini-lite` for LLM-based context compression.

## Model proxy (external)

The Rust binaries talk to an OpenAI-compatible endpoint at
`OPENAI_BASE_URL`. The usual setup is a separately running LiteLLM
proxy. Create `litellm_config.yaml` (it is not checked in) with the
model names the defaults expect — `r1`, `gpt-4o`, `gemini-lite`,
`text-embedding-3-large` — then start it:

```bash
pip install 'litellm[proxy]'
litellm --config litellm_config.yaml   # serves http://localhost:4000
```

Point `OPENAI_BASE_URL` at any other OpenAI-compatible server instead
if you prefer; no LiteLLM-specific API is called.

## Build

```bash
cargo build --manifest-path rust/Cargo.toml --locked --release --bins
```

Run all `cargo` commands below from the repository root. With no
`CARGO_TARGET_DIR` override, binaries land in `rust/target/debug` (or
`rust/target/release` for `--release`) — note `rust/target/`, not
`./target/`. To reuse one shared build cache across checkouts, set
`CARGO_TARGET_DIR` instead:

```bash
export CARGO_TARGET_DIR=/tmp/ii-port-53616-target
cargo build --manifest-path rust/Cargo.toml --locked --bins
```

## CLI

```bash
cargo run --manifest-path rust/Cargo.toml --locked --bin ii-researcher -- \
  --question "your question here" --stream
```

Flags (same as Python): `--question <QUESTION>` (required),
`--stream`, `--save-report` (writes a Markdown file in the current
directory), `--report-type basic|advanced` (default `basic`).

Use `--depth 1` (the default) for the existing research behavior. Depths
`2` through `5` allow up to that many passes. `--depth exhaustive` keeps
searching until a fresh, successful pass finds no new distinct source URLs.
Deeper runs carry forward earlier evidence and write one final report.
Provider errors and timeouts surface as failures.
Non-streaming runs print nothing to stdout; streaming prints tokens
as they arrive. Argument errors exit 2; run failures print the error
to stderr and exit 1.

## API

```bash
cargo run --manifest-path rust/Cargo.toml --locked --bin ii-researcher-api
# listens on 0.0.0.0:8000; override with II_RESEARCHER_API_HOST / II_RESEARCHER_API_PORT (or PORT)
```

Endpoints: `GET /search?question=...&max_steps=...&is_reasoning=...`
returns streaming SSE (`text/event-stream`) for a valid request and a
JSON error object for a missing question or malformed `max_steps`.
Note the binary takes no `--help` flag; it starts serving immediately.

Quick check without a model configured (proves the server is up):

```bash
curl 'http://localhost:8000/search'
# {"error":"Question is required"}
```

With a question it streams until the configured model endpoint answers
(`SEARCH_PROCESS_TIMEOUT`, default 300s, bounds the run).

## Frontend

The existing Next.js UI is unchanged and talks to the Rust API. From
the repository root, set the API URL inline on the dev command
(`NEXT_PUBLIC_*` is inlined into the browser bundle, so it must name
a host the browser can reach):

```bash
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

The web UI is then at `http://localhost:3000`. (A `frontend/.env`
file with the same variable also works for `npm run dev`, but the
inline form above needs no extra file.)

## MCP

The MCP server speaks newline-delimited JSON-RPC on stdio and exposes
one tool, `search`, with a required string `question`. It runs one
non-streaming advanced report per call.

FastMCP's `mcp install` only registers Python modules/scripts, so it
cannot register the Rust binary. Configure your MCP client with an
explicit command instead — run from the repository root (the binary
loads `.env` from the working directory):

```json
{
  "mcpServers": {
    "II-Researcher": {
      "command": "cargo",
      "args": ["run", "--quiet", "--manifest-path", "rust/Cargo.toml", "--locked", "--bin", "ii-researcher-mcp"]
    }
  }
}
```

If your client does not start processes in the repository root, use
the absolute path to the built binary as `command` instead (default
`rust/target/release/ii-researcher-mcp`, or under `CARGO_TARGET_DIR`
when set) and pass provider secrets through the client's `env` map.
The retained Python server remains `python mcp/server.py`
(`mcp install mcp/server.py -f .env` works for that Python entry
point only).

Stdio smoke check (from the repository root; verified):

```bash
printf '%s\n' \
 '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke","version":"0"}}}' \
 '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}' \
 | cargo run --quiet --manifest-path rust/Cargo.toml --locked --bin ii-researcher-mcp
```

Stdout carries MCP messages only; diagnostics go to stderr.

## Docker Compose

The `api` service now builds the Rust image
(`docker/Dockerfile.api-rust`) on port 8000 under the same service
name; `frontend` is unchanged. The bundled LiteLLM proxy is opt-in
(profile `litellm`) because it needs a `litellm_config.yaml` you supply.
Run these from the repository root:

```bash
# Bundled LiteLLM proxy (needs litellm_config.yaml). The inline
# OPENAI_BASE_URL wins over .env: a copied .env.example points at
# http://localhost:4000, which is unreachable inside a container.
OPENAI_BASE_URL=http://litellm:4000 docker compose --profile litellm up --build -d

# External OpenAI-compatible endpoint instead (no bundled proxy):
OPENAI_BASE_URL=https://your-litellm.example docker compose up --build -d

docker compose logs -f api
docker compose down
```

The `frontend` image takes `NEXT_PUBLIC_API_URL` as a build arg
(browser-reachable; default `http://localhost:8000`) because
`NEXT_PUBLIC_*` values are inlined at build time — override it for
other hosts and rebuild, e.g.
`NEXT_PUBLIC_API_URL=http://192.168.1.10:8000 docker compose up --build -d`.
As a backstop, the `api` startup command remaps an inherited exact
`http://localhost:4000` default to `http://litellm:4000`; any other
external value passes through untouched. Compose renders with all
credentials absent (secrets default to empty). To roll the `api`
service back to Python, see [docs/cutover.md](docs/cutover.md).

Browser-scraper limitation under Compose: the `api` container has no
WebDriver service, and the adapter's default endpoint
(`http://127.0.0.1:4444`) is the container's own loopback, so
`SCRAPER_PROVIDER=browser` cannot reach a host driver as wired (no
endpoint env var is passed through Compose). The public Rust seam
accepts a configured endpoint — `WebDriverHttpFactory::new(endpoint)`
via `BrowserScraper::with_driver_factory` — for library embedders,
but wiring it through Compose is deferred (see
[docs/cutover.md](docs/cutover.md)).

## Optional tools

These are not needed to build or run the default paths:

- **`yt-dlp`** — spawned from `PATH` only when a visited URL is a
  YouTube watch page and `SCRAPER_PROVIDER` routing selects the
  YouTube adapter. Install it if you need YouTube captions:
  `pip install 'yt-dlp>=2025.2.19'`. The Rust API Docker image already
  includes it.
- **Browser driver service** — only for `SCRAPER_PROVIDER=browser`.
  The Rust adapter speaks W3C WebDriver over HTTP to an external
  driver (chromedriver/geckodriver/Selenium grid; default
  `http://127.0.0.1:4444`). No browser binary or Python package is
  bundled. Library embedders can point the seam at a configured
  endpoint (`WebDriverHttpFactory::new`); under Compose no driver
  service is wired and the loopback default stays inside the `api`
  container (see the Compose limitation above).

## Troubleshooting

- **`Question is required` / malformed `max_steps`** — expected JSON
  errors from `GET /search`; the question is a required query
  parameter (check URL encoding in the frontend).
- **Upstream/model connection errors** — the binary could not reach
  `OPENAI_BASE_URL`. Confirm the proxy is running and that the model
  names in `R_MODEL` / `R_REPORT_MODEL` exist in its config.
- **Empty search results** — check the provider key for the selected
  `SEARCH_PROVIDER` / `SCRAPER_PROVIDER` (see the table above);
  provider failures degrade to empty result lists, matching Python.
- **`litellm` service will not start** — `litellm_config.yaml` is not
  checked in; supply it, or drop `--profile litellm` and use an
  external endpoint.
- **API port already in use** — set `II_RESEARCHER_API_PORT` (or
  `PORT`) to a free port, e.g. `18000`.
- **MCP client sees no tools** — confirm the command points at the
  `ii-researcher-mcp` binary and that nothing else writes to its
  stdout; the one tool is named `search`.

## Development

```bash
export CARGO_TARGET_DIR=/tmp/ii-port-53616-target
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo clippy --manifest-path rust/Cargo.toml --locked --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --locked
```

Tests use canned model responses and loopback stubs; no real provider
credentials or external services are required. Offline benchmark
replay (scripted replies over the checked-in dataset; not an accuracy
measurement):

```bash
cargo run --manifest-path rust/Cargo.toml --locked --example replay_benchmark
```
