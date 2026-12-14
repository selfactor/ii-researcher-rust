# Rust port source map

Per-source accounting for the Python baseline. Sections are owned by
the rows that produce them; append new sections without rewriting
existing ones.

## R07 — `ii_researcher/utils/prompt.py` templates

All ten module-level templates in `ii_researcher/utils/prompt.py` were
searched by exact symbol name and by import pattern
(`utils.prompt`, `from ii_researcher.utils import prompt`,
`prompt.<NAME>`) across the whole baseline checkout. The only matches
are the definitions themselves; `ii_researcher/utils/__init__.py`
re-exports nothing. Every template below is therefore **unused** in
the baseline and is intentionally not ported. If a later row needs
one, it should be added to that caller's Rust module with a fresh
snapshot test.

| Template | Placeholders | Baseline call site | Rust disposition |
| --- | --- | --- | --- |
| `SEARCH_SUCCESS_PROMPT` | `{step}`, `{current_question}`, `{keywords}` | none | unused; not ported |
| `SEARCH_DUPLICATE_PROMPT` | `{step}`, `{current_question}`, `{keywords}` | none | unused; not ported |
| `ANSWER_GOOD_PROMPT` | `{step}`, `{question}`, `{answer_text}`, `{evaluation_think}` | none | unused; not ported |
| `ANSWER_BAD_PROMPT` | `{step}`, `{question}`, `{answer_text}`, `{evaluation_think}` | none | unused; not ported |
| `ANSWER_SUBQUESTION_PROMPT` | `{step}`, `{current_question}`, `{answer_text}`, `{evaluation_think}` | none | unused; not ported |
| `REFLECT_SUCCESS_PROMPT` | `{step}`, `{current_question}`, `{sub_questions}` | none | unused; not ported |
| `REFLECT_DUPLICATE_PROMPT` | `{step}`, `{current_question}`, `{questions}` | none | unused; not ported |
| `VISIT_SUCCESS_PROMPT` | `{step}`, `{diary_entries}` | none | unused; not ported |
| `VISIT_FAIL_PROMPT` | `{step}` | none | unused; not ported |
| `VISIT_DUPLICATE_PROMPT` | `{step}` | none | unused; not ported |

## R33 — `ii_researcher/tool_clients/scraper/browser/processing/html.py` helpers

Both helpers were searched by exact symbol name
(`extract_hyperlinks`, `format_hyperlinks`) across
`ii_researcher/`, `tests/`, `api.py`, and `mcp/`. The only matches are
the definitions in `html.py` itself; no module imports them and no
test calls them. Both are therefore **unused in the baseline** at
59525d9.

| Helper | Baseline call site | Rust disposition |
| --- | --- | --- |
| `extract_hyperlinks(soup, base_url)` | none (unused) | ported to `scrape::links::extract_hyperlinks` for the browser adapter (R41/R42); `urljoin` semantics via `Url::join`, link text is descendant text concatenated |
| `format_hyperlinks(hyperlinks)` | none (unused) | ported to `scrape::links::format_hyperlinks`; `"{text} ({url})"` lines |

Related note (R44, `scrape::clean`): `cleantext.clean`'s
`fix_bad_unicode` step uses ftfy (mojibake repair plus NFC). The Rust
port repairs UTF-8-as-Latin-1/cp1252 mojibake runs (strict whole-run
UTF-8 decode; legitimate accented text is untouched — verified on
the `CafÃ©` → `Café` fixture) plus NFC normalization; ftfy's remaining
heuristics are not ported. The subsequent ASCII transliteration, URL
replacement (case-insensitive, matching cleantext's `re.IGNORECASE`
compile), and whitespace normalization match the baseline behavior
verified on fixtures.

## R43 — `ii_researcher/tool_clients/scraper/browser/browser.py` prerequisites

Every symbol in `browser.py` is accounted for below. Call-site claims
were verified by searching `ii_researcher/`, `tests/`, `api.py`,
`mcp/`, and `examples/` by exact name. The Rust adapter is
`scrape::browser::BrowserScraper`: each scrape opens an isolated
driver session through `BrowserDriverFactory` (no shared profile, no
cookie state) and releases it before returning. The default factory,
`WebDriverHttpFactory`, speaks W3C WebDriver over HTTP to an external
driver service (chromedriver, geckodriver, safaridriver, or a
Selenium grid endpoint; default `http://127.0.0.1:4444`) — that
service is the browser prerequisite, replacing Python's
`pip install selenium` plus locally managed driver binaries.

Baseline probe result that shapes this table: as shipped,
`BrowserScraper.scrape()` never returns page text. After setup and
the cookie steps it calls `_add_header()`, which reads
`{FILE_DIR}/browser/js/overlay.js` where `FILE_DIR` is the
`scraper/` directory — that file does not exist in the baseline
checkout, so every `scrape()` raised `FileNotFoundError`, returned
`("", "")`, quit the driver, and removed the cookie file. The Rust
port omits the overlay injection (below) and therefore returns the
extracted page; this is a deliberate, documented fix, not parity.

| Baseline symbol | Baseline call site | Rust disposition |
| --- | --- | --- |
| `FILE_DIR` | `_add_header` only | Not ported; only used to locate the missing `overlay.js` |
| `__init__(url, session=None)` (`selenium_web_browser="chrome"`, `headless=False`, Mac Chrome 128 user agent, `driver=None`, `use_browser_cookies=False`, random `<8 chars>.pkl` cookie filename) | Constructed via `SCRAPER_CLASSES` in `scraper.py` as `BrowserScraper(link, session)`; no baseline code mutates `selenium_web_browser`, `headless`, or `use_browser_cookies` | `BrowserScraper::new` / `with_config` / `with_driver_factory`; URL is per-call (`scrape_strict(url)` / `ScrapeAdapter::scrape`); browser kind and headless mode are explicit `BrowserConfig` fields defaulting to Chrome/headed; the `session` argument was stored and never used in Python and is not taken |
| `scrape()` | `Scraper.extract_data_from_url` | `ScrapeAdapter::scrape` keeps the public boundary: fixed sentence for an empty URL (`UNSPECIFIED_URL_MESSAGE`), `("", "")` on any failure; `scrape_strict` exposes typed `BrowserError`s. The `finally` quit is the session guard; cookie-file cleanup has no counterpart (no file) |
| `_import_selenium()` | `__init__` | Omitted: no Selenium dependency. A missing/unreachable driver service surfaces as `BrowserError::Session` naming the endpoint, where Python raised `ImportError` with pip-install instructions |
| `setup_driver()` | `scrape()`; also calls `_load_browser_cookies()` when `use_browser_cookies` | `WebDriverHttpFactory::create` + `BrowserConfig::driver_arguments` / `driver_preferences`: per-browser options (`user-agent=…`, `--headless` when set, `--enable-javascript`; Chrome adds Linux `--disable-dev-shm-usage` / `--remote-debugging-port=9222` and always `--no-sandbox` plus `download_restrictions: 3` prefs; Firefox sends `moz:firefoxOptions` args; Safari sends no options payload). Page-load timeout 20s is set on the session after creation, mirroring `set_page_load_timeout(20)` |
| `_visit_google_and_save_cookies()` | `scrape()` | **Omitted (legacy Google cookie bootstrap):** visits `https://www.google.com`, sleeps 2s, pickles `driver.get_cookies()` to the random `.pkl` file. Isolated fresh sessions need no pre-visit and carry no cookies |
| `_load_saved_cookies()` | `scrape()` | **Omitted** with the bootstrap above: unpickles the cookie file and `add_cookie`s each entry before navigation. No cookie file is written or read |
| `_load_browser_cookies()` | `setup_driver()` (only when `use_browser_cookies`, which no baseline code sets) | **Omitted:** imported `browser_cookie3` (Chrome/Firefox; unsupported-browser message otherwise; missing package prints install instructions and returns). Cookie theft from a local browser profile is not reproduced; sessions are isolated |
| `_cleanup_cookie_file()` | `scrape()` `finally` | Omitted with the cookie file; nothing on disk to remove |
| `_generate_random_string(length)` | `__init__` (cookie filename) | Not ported; its only use was the cookie filename. Session isolation comes from one factory-created session per scrape |
| `_get_domain()` | none (unused; strips a leading `www.` from the URL netloc) | Not ported |
| `_add_header()` | `scrape()` | **Omitted:** executes the contents of `browser/js/overlay.js` (path via `FILE_DIR`) in the page. **The baseline `overlay.js` is missing** (no `browser/js/` directory in the checkout), so this step always failed in Python (see probe note above). No overlay script is injected |
| `scrape_text_with_selenium()` | `scrape()` | `BrowserScraper::scrape_text_with_selenium` (R42): navigate (load timeout → `window.stop()`, continue), body-visible wait then `readyState == "complete"` wait (either timeout → `window.stop()`, continue with the partial DOM), scroll, then `.pdf` URLs forward to `scrape::pdf` (R38; joined page text replaces `scrape_skills.scrape_pdf_with_pymupdf`'s `str(doc)` repr) and other pages extract via `scrape::html::extract_html` (R32) over `document.documentElement.outerHTML`, matching the `clean_soup` → `get_text_from_soup` + `extract_title` sequence |
| `_scroll_to_bottom()` | `scrape_text_with_selenium()` | `scroll_to_bottom`: same height-stabilization loop (`window.scrollTo(0, document.body.scrollHeight);`, 2s pause), plus a cap (`BrowserConfig::max_scrolls`, default 50) where Python loops unbounded; `WebDriverException` during scrolling is swallowed and extraction continues, as in Python |
| `_scroll_to_percentage(ratio)` | none (unused inside the baseline flow) | `scroll_to_percentage`: same validation message (`Percentage should be between 0 and 1`) and script shape; kept as a public helper |

Prerequisite summary: a reachable W3C WebDriver service for the
configured browser is required for the default factory; injected
`BrowserDriverFactory` implementations need none. No cookies are
loaded, saved, or shared between scrapes, and no overlay script is
injected.

## R83 — parser and text test cases (`rust/tests/parity_parsing.rs`)

Every Python test method in the six R83 source files maps to one
Rust test function (60 total) against the public APIs in
`text`, `url`, `reasoning::fences`, `reasoning::literals`,
`reasoning::action`, `reasoning::output`, and `reasoning::trace`.
Baseline check: the seven runnable Python suites pass (77 pytest
items) under a minimal dependency set; `test_openai_client.py`
belongs to R84 below. Malformed and empty inputs are covered in
each group (blank URL, empty literal, empty action, empty model
output, empty trace).

| Python case | Rust test | Disposition |
| --- | --- | --- |
| `test_text_tools.TestTextTools.test_remove_all_line_breaks` | `text_remove_all_line_breaks` | Same five inputs incl. empty string |
| `test_text_tools.TestTextTools.test_choose_k` | `text_choose_k` | Seeded picks; same length/membership/uniqueness properties; unseeded API also property-checked |
| `test_text_tools.TestTextTools.test_choose_k_preserves_original` | `text_choose_k_preserves_original` | Input slice unchanged after sampling |
| `test_url_tools.TestNormalizeUrl.test_empty_url` | `url_normalize_empty` | `""` and `"   "` → input error containing `Empty URL` |
| `test_url_tools.TestNormalizeUrl.test_add_protocol` | `url_normalize_add_protocol` | Missing scheme gains `https://` |
| `test_url_tools.TestNormalizeUrl.test_normalize_hostname` | `url_normalize_hostname` | Case folding + one `www.` strip |
| `test_url_tools.TestNormalizeUrl.test_normalize_path` | `url_normalize_path` | Slash collapse, trailing slash, `%20` decoding |
| `test_url_tools.TestNormalizeUrl.test_debug_mode` | `url_debug_mode` | No `debug` flag in Rust (gated printing only); single-arg result pinned |
| `test_url_tools.TestGetUnvisitedUrls.test_empty_inputs` | `url_unvisited_empty_inputs` | Dict → ordered `(url, result)` pairs |
| `test_url_tools.TestGetUnvisitedUrls.test_filter_visited_urls` | `url_unvisited_filter_visited` | Exact-key filter; order preserved |
| `test_url_tools.TestGetUnvisitedUrls.test_all_urls_visited` | `url_unvisited_all_visited` | Empty result |
| `test_url_tools.TestGetUnvisitedUrls.test_no_urls_visited` | `url_unvisited_none_visited` | Both results in input order |
| `test_url_tools.TestExtractDomain.test_basic_domains` | `url_extract_domain_basic` | Netloc verbatim incl. port |
| `test_url_tools.TestExtractDomain.test_with_paths_and_parameters` | `url_extract_domain_paths_params_fragment` | Path/query/fragment excluded |
| `test_url_tools.TestExtractDomain.test_with_authentication` | `url_extract_domain_authentication` | Userinfo kept verbatim |
| `test_url_tools.TestExtractDomain.test_empty_domain` | `url_extract_domain_empty` | `https://` → `""` |
| `test_utils.TestParseCodeBlobs.test_extract_from_markdown_block` | `fences_extract_from_markdown_block` | Exact Python fixture text |
| `test_utils.TestParseCodeBlobs.test_extract_with_tool_names` | `fences_extract_with_tool_names` | Tool-name filter |
| `test_utils.TestParseCodeBlobs.test_direct_code_input` | `fences_direct_code_input` | Raw `ast.parse` fallback |
| `test_utils.TestParseCodeBlobs.test_no_code_found` | `fences_no_code_found` | Plus empty-string input |
| `test_utils.TestEvaluateAstNode.test_constant_value` | `literals_constant_value` | AST node → source `"42"` for `parse_literal` |
| `test_utils.TestEvaluateAstNode.test_list_value` | `literals_list_value` | Source `"[1, 2, 3]"` |
| `test_utils.TestEvaluateAstNode.test_dict_value` | `literals_dict_value` | Source dict; ordered entries |
| `test_utils.TestEvaluateAstNode.test_tuple_value` | `literals_tuple_value` | Tuple distinct from list |
| `test_utils.TestEvaluateAstNode.test_set_value` | `literals_set_value` | Contents equal; order-insensitive (Python set order is hash-based) |
| `test_utils.TestEvaluateAstNode.test_special_constants` | `literals_special_constants` | `True`/`False`/`None` names |
| `test_utils.TestEvaluateAstNode.test_unsupported_name` | `literals_unsupported_name` | `UnsupportedName` error; plus empty/truncated/call inputs |
| `test_action.TestAction.test_init` | `action_init` | Ordered `Vec<(String, LiteralValue)>` arguments |
| `test_action.TestAction.test_from_string_basic` | `action_from_string_basic` | |
| `test_action.TestAction.test_from_string_multiple_args` | `action_from_string_multiple_args` | |
| `test_action.TestAction.test_from_string_no_args` | `action_from_string_no_args` | Empty argument list |
| `test_action.TestAction.test_from_string_complex_values` | `action_from_string_complex_values` | List/dict/bool/None values |
| `test_action.TestAction.test_from_string_nested_structures` | `action_from_string_nested_structures` | Nested dict/list/tuple via `dict_get_str` |
| `test_action.TestAction.test_to_string_basic` | `action_to_string_basic` | |
| `test_action.TestAction.test_to_string_multiple_args` | `action_to_string_multiple_args` | Exact string (insertion order); Python substrings also asserted |
| `test_action.TestAction.test_to_string_no_args` | `action_to_string_no_args` | |
| `test_action.TestAction.test_from_string_invalid_formats` | `action_from_string_invalid_formats` | All six Python inputs plus `""`/`"   "` rejected |
| `test_action.TestAction.test_from_string_invalid_variable` | `action_from_string_invalid_variable` | Bare name value rejected |
| `test_action.TestAction.test_roundtrip_conversion` | `action_roundtrip_conversion` | Re-parse of rendered form equals first parse |
| `test_output.TestModelOutput.test_from_string_no_action` | `output_from_string_no_action` | Plus empty input |
| `test_output.TestModelOutput.test_from_string_with_action` | `output_from_string_with_action` | |
| `test_output.TestModelOutput.test_from_string_invalid_action` | `output_from_string_invalid_action` | Invalid candidate stays raw |
| `test_output.TestModelOutput.test_short_format` | `output_short_format` | Exact truncated form plus plain passthrough |
| `test_output.TestModelOutput.test_full_format` | `output_full_format` | Trim + single `<end_code>` |
| `test_output.TestModelOutput.test_to_string` | `output_to_string` | `</think>` removal (mutating, as Python) |
| `test_output.TestModelOutput.test_is_last_flag` | `output_is_last_flag` | |
| `test_output.TestCleanStreamedOutput.test_clean_normal_text` | `clean_normal_text` | Plus empty input |
| `test_output.TestCleanStreamedOutput.test_clean_text_with_end_code` | `clean_text_with_end_code` | |
| `test_output.TestCleanStreamedOutput.test_clean_text_with_partial_end_code` | `clean_text_with_partial_end_code` | Every non-empty prefix length |
| `test_output.TestCleanStreamedOutput.test_clean_text_with_multiple_end_codes` | `clean_text_with_multiple_end_codes` | Only trailing marker removed |
| `test_output.TestCleanStreamedOutput.test_clean_text_with_whitespace` | `clean_text_with_whitespace` | Leading trim; space before marker kept |
| `test_trace.TestTurn.test_init` | `turn_init` | `suffix` is `Option<String>` |
| `test_trace.TestTurn.test_to_string_with_action` | `turn_to_string_with_action` | Tool-response block + suffix; exact string also pinned |
| `test_trace.TestTurn.test_to_string_without_action` | `turn_to_string_without_action` | Raw passthrough |
| `test_trace.TestTurn.test_to_string_with_last_turn_flag` | `turn_to_string_with_last_turn_flag` | Both branches render identically |
| `test_trace.TestTrace.test_init` | `trace_init` | |
| `test_trace.TestTrace.test_to_string_empty_turns` | `trace_to_string_empty_turns` | Empty-turns header layout |
| `test_trace.TestTrace.test_to_string_with_turns` | `trace_to_string_with_turns` | Turn strings joined in order |
| `test_trace.TestTrace.test_to_string_with_instructions` | `trace_to_string_with_instructions` | Instructions in header position |
| `test_trace.TestTrace.test_to_string_with_last_turn` | `trace_to_string_with_last_turn` | Closing `</think>` appended exactly once |

## R84 — configuration and model-client test cases (`rust/tests/parity_model.rs`)

Every Python test method in `tests/reasoning/test_config.py` (17
methods) and `tests/reasoning/clients/test_openai_client.py` (7
methods) maps to a Rust test (28 tests including the `setUp`
constructor wiring and three R24 structured cases, which have no
direct Python case in these files). Python SDK mocks become
loopback-stub requests with captured-body assertions; environment
patching becomes `from_lookup` closures; the singleton functions
become owned-value construction plus per-run `with_overrides`
(deliberate R05 difference, see the test file header).

| Python case | Rust test | Disposition |
| --- | --- | --- |
| `test_config.TestConfigConstants.test_constants_exist` | `config_constants_exist` | All nine markers pinned to Python values |
| `test_config.TestConfigConstants.test_constant_values` | `config_constant_values` | `<think>`, `</think>`, fences |
| `test_config.TestConfigConstants.test_tool_call_example_format` | `config_tool_call_example_format` | Example contains both fences, `<end_code>`, both tools |
| `test_config.TestToolConfig.test_default_values` | `tool_config_default_values` | Caps 4/2/3; provider default `serpapi` pinned (Python asserts `str` type only) plus env override |
| `test_config.TestLLMConfig.test_env_variable_config` | `llm_config_env_variable_config` | `R_MODEL`/`R_TEMPERATURE`/`OPENAI_API_KEY` via lookup |
| `test_config.TestLLMConfig.test_default_values` | `llm_config_default_values` | Always-`None` lookup = cleared env; malformed temperature → config error |
| `test_config.TestLLMConfig.test_get_effective_stop_sequence` | `llm_config_effective_stop_sequence` | Later-stream set adds `</think>`, deduped |
| `test_config.TestAgentConfig.test_config_initialization` | `agent_config_initialization` | Typed fields; system prompt + `<instructions>` checks |
| `test_config.TestAgentConfig.test_templates` | `agent_config_templates` | Duplicate templates equal prompt constants |
| `test_config.TestReportConfig.test_config_initialization` | `report_config_initialization` | `ReportConfig.llm` defaults |
| `test_config.TestReportConfig.test_generate_introduction_messages` | `report_messages_introduction` | Roles + trace/query/`introduction`; explicit fixed date (Python read UTC clock) |
| `test_config.TestReportConfig.test_generate_subtopics_messages` | `report_messages_subtopics` | Roles + trace/query/`subtopics` |
| `test_config.TestReportConfig.test_generate_subtopic_report_messages` | `report_messages_subtopic_report` | Roles + trace/query/current/previous content |
| `test_config.TestReportConfig.test_generate_report_messages` | `report_messages_report` | Roles + trace/query/`report` |
| `test_config.TestConfigFunctions.test_get_config` | `config_get_config` | No singleton in Rust; construction value semantics |
| `test_config.TestConfigFunctions.test_get_report_config` | `config_get_report_config` | No singleton in Rust; construction value semantics |
| `test_config.TestConfigFunctions.test_update_config` | `config_update_config` | `with_overrides` per-run copy; baseline unchanged; unknown keys ignored |
| `test_openai_client.TestOpenAIClient.setUp` (constructor) | `client_constructor_wires_transport_url` | `ReasoningClient::from_config` URL joining; bearer auth pinned in completion tests |
| `test_openai_client.TestOpenAIClient.test_get_messages` | `client_get_messages` | Mocked tool descriptions → explicit argument; fixed date; prefix pinned |
| `test_openai_client.TestOpenAIClient.test_generate_completion` | `client_generate_completion` | Stub-captured model/knobs/raw stop; first choice returned |
| `test_openai_client.TestOpenAIClient.test_generate_completion_with_instructions` | `client_generate_completion_with_instructions` | Instructions reach the assistant trace on the wire |
| `test_openai_client.TestOpenAIClient.test_generate_completion_error` | `client_generate_completion_error` | Upstream status and malformed body as typed errors; missing choice/content malformed |
| `test_openai_client.TestOpenAIClientAsync.test_generate_completion_stream` | `client_generate_completion_stream` | SSE deltas `["Test ", "stream"]`; `stream=true`, raw stop |
| `test_openai_client.TestOpenAIClientAsync.test_generate_completion_stream_with_turns` | `client_generate_completion_stream_with_turns` | Effective stop adds `</think>` with turns |
| `test_openai_client.TestOpenAIClientAsync.test_generate_completion_stream_error` | `client_generate_completion_stream_error` | Status error at stream start (Python: during iteration); empty deltas skipped; bad JSON/non-text malformed; split-chunk decode |
| *(no Python case; R24)* structured subtopics schema | `structured_schema_request_shape` | Strict `Subtopics` schema shape |
| *(no Python case; R24)* structured decode | `structured_decode_ordered_and_invalid` | Ordered, empty list, invalid JSON/items/content, refusal |
| *(no Python case; R24)* structured request | `structured_generate_subtopics_against_stub` | Report-model schema request to stub; invalid content typed error |

## R96 — runtime, test, export, dependency, release, and benchmark inventory

Baseline is commit 59525d9 ("fix build").
"56 runtime Python files" = the 54 files under `ii_researcher/` at the
baseline plus `api.py` and `mcp/server.py`. The current checkout also
contains two post-baseline files from `ec1aa7d` (`ii_researcher/delivery.py`,
`tests/reasoning/test_research_delivery.py`); they are inventoried at the
end of this section and are **not** counted in the 56/23 baseline totals.
Line counts below are baseline (`git show 59525d9:<path> | wc -l`).

### Runtime files (56)

| Python file (lines) | Rust destination | Notes |
| --- | --- | --- |
| `api.py` (119) | `rust/src/bin/ii-researcher-api.rs`, `rust/src/http/search.rs`, `rust/src/http/sse.rs` | FastAPI app → axum; `GET /search` SSE (R77–R80) |
| `mcp/server.py` (32) | `rust/src/bin/ii-researcher-mcp.rs`, `rust/src/mcp/search.rs` | FastMCP `II-Researcher` → stdio JSON-RPC (R81–R82) |
| `ii_researcher/__init__.py` (5) | `rust/src/lib.rs` | `__version__ = "0.1.6"` → `VERSION` / Cargo version |
| `ii_researcher/cli.py` (69) | `rust/src/bin/ii-researcher.rs`, `rust/src/cli/report_file.rs` | Args + save (R74–R76). Current checkout `cli.py` additionally calls post-baseline `delivery.py`; the Rust CLI documents that gap at its module head |
| `ii_researcher/config.py` (21) | `rust/src/config/runtime.rs` | Provider/timeout/compression env keys (R03) |
| `ii_researcher/reasoning/__init__.py` (0) | `rust/src/reasoning/mod.rs` | Empty package marker |
| `ii_researcher/reasoning/agent.py` (187) | `rust/src/reasoning/agent.rs`, `rust/src/reasoning/stream.rs` | Run loop, deadline, cancellation (R69–R73) |
| `ii_researcher/reasoning/builders/report.py` (395) | `rust/src/report/mod.rs`, `basic.rs`, `advanced.rs`, `client.rs`, `references.rs`, `rust/src/model/structured.rs` | Report assembly (R24, R60–R68); no `builders/` subdir in Rust |
| `ii_researcher/reasoning/clients/__init__.py` (3) | `rust/src/model/mod.rs` | Re-exported `OpenAIClient`; Rust name is the model-client types in `model/` |
| `ii_researcher/reasoning/clients/openai_client.py` (99) | `rust/src/model/transport.rs`, `reasoning.rs`, `stream.rs` | HTTP transport, requests, SSE decode (R20–R23) |
| `ii_researcher/reasoning/config.py` (394) | `rust/src/config/settings.rs`, `rust/src/reasoning/prompts.rs`, `rust/src/report/prompts/{basic,outline,intro,subtopic}.rs` | `LLMConfig`/`ToolConfig`/`ReportConfig` + prompts (R04–R06, R60–R63) |
| `ii_researcher/reasoning/models/__init__.py` (5) | `rust/src/reasoning/mod.rs` (re-exports from `action.rs`, `output.rs`, `trace.rs`) | `Action`, `ModelOutput`, `Trace`, `Turn` |
| `ii_researcher/reasoning/models/action.py` (86) | `rust/src/reasoning/action.rs` | Parse + render (R14–R15) |
| `ii_researcher/reasoning/models/output.py` (72) | `rust/src/reasoning/output.rs` | Decode + render forms (R16–R17) |
| `ii_researcher/reasoning/models/trace.py` (59) | `rust/src/reasoning/trace.rs` | Turns/traces (R18) |
| `ii_researcher/reasoning/tools/__init__.py` (21) | `rust/src/tools/mod.rs`, `registry.rs` | Tool registry exports (R55) |
| `ii_researcher/reasoning/tools/base.py` (40) | `rust/src/tools/registry.rs`, `dispatch.rs` | `BaseTool` contract + dispatch (R55, R57) |
| `ii_researcher/reasoning/tools/registry.py` (81) | `rust/src/tools/registry.rs` | Explicit `web_search`/`page_visit` registration (R55) |
| `ii_researcher/reasoning/tools/tool_history.py` (42) | `rust/src/tools/history.rs` | Per-run dedup state (R56) |
| `ii_researcher/reasoning/tools/web_scraper.py` (111) | `rust/src/tools/page_visit.rs` | `WebScraperTool` → `PageVisitTool` (R59) |
| `ii_researcher/reasoning/tools/web_search.py` (85) | `rust/src/tools/web_search.rs` | (R58) |
| `ii_researcher/reasoning/utils.py` (94) | `rust/src/reasoning/fences.rs`, `literals.rs` | `parse_code_blobs`, `evaluate_ast_node` (R12–R13) |
| `ii_researcher/tool_clients/__init__.py` (0) | `rust/src/search/mod.rs`, `scrape/mod.rs`, `compress/mod.rs` | Empty marker; Rust splits by client kind |
| `ii_researcher/tool_clients/compressor/__init__.py` (6) | `rust/src/compress/mod.rs` | `Compressor`, `ContextCompressor`, `EmbeddingCompressor`, `LLMCompressor` |
| `ii_researcher/tool_clients/compressor/base.py` (8) | `rust/src/compress/mod.rs`, `chunks.rs` | Interface + chunking (R46) |
| `ii_researcher/tool_clients/compressor/compressor_client.py` (71) | `rust/src/compress/prompt.rs` | LLM compression prompt (R51) |
| `ii_researcher/tool_clients/compressor/context_compressor.py` (117) | `rust/src/compress/mod.rs`, `chunks.rs`, `select.rs` | Budget selection (R46–R47, R53) |
| `ii_researcher/tool_clients/compressor/embedding_compressor.py` (48) | `rust/src/compress/embedding.rs` | Cosine + embedding wiring (R48–R49) |
| `ii_researcher/tool_clients/compressor/llm_compressor.py` (57) | `rust/src/compress/segments.rs`, `llm.rs` | Segment ranges + wiring (R50, R52) |
| `ii_researcher/tool_clients/scrape_client.py` (114) | `rust/src/scrape/client.rs` | Orchestration (R54); compressor assembly R53 in `compress/mod.rs` |
| `ii_researcher/tool_clients/scraper/__init__.py` (17) | `rust/src/scrape/mod.rs` | Re-exports 7 scraper classes (see Exports) |
| `ii_researcher/tool_clients/scraper/beautiful_soup/__init__.py` (0) | `rust/src/scrape/mod.rs` | Empty marker |
| `ii_researcher/tool_clients/scraper/beautiful_soup/beautiful_soup.py` (39) | `rust/src/scrape/http_html.rs` | Plain HTML adapter (R34) |
| `ii_researcher/tool_clients/scraper/browser/__init__.py` (0) | `rust/src/scrape/mod.rs` | Empty marker |
| `ii_researcher/tool_clients/scraper/browser/browser.py` (257) | `rust/src/scrape/browser.rs` | Per-helper accounting in R43 above (R41–R43) |
| `ii_researcher/tool_clients/scraper/browser/processing/__init__.py` (0) | `rust/src/scrape/links.rs` (module parent) | Empty marker |
| `ii_researcher/tool_clients/scraper/browser/processing/html.py` (36) | `rust/src/scrape/links.rs` | Accounting in R33 above (R33) |
| `ii_researcher/tool_clients/scraper/browser/processing/scrape_skills.py` (15) | `rust/src/scrape/pdf.rs` | `scrape_pdf_with_pymupdf` (R38) |
| `ii_researcher/tool_clients/scraper/firecrawl/__init__.py` (0) | `rust/src/scrape/mod.rs` | Empty marker |
| `ii_researcher/tool_clients/scraper/firecrawl/firecrawl.py` (40) | `rust/src/scrape/firecrawl.rs` | (R35) |
| `ii_researcher/tool_clients/scraper/jina/__init__.py` (0) | `rust/src/scrape/mod.rs` | Empty marker |
| `ii_researcher/tool_clients/scraper/jina/jina.py` (40) | `rust/src/scrape/jina.rs` | (R36) |
| `ii_researcher/tool_clients/scraper/pymupdf/__init__.py` (0) | `rust/src/scrape/mod.rs` | Empty marker |
| `ii_researcher/tool_clients/scraper/pymupdf/pymupdf.py` (85) | `rust/src/scrape/pdf.rs` | PDF extraction (R38) |
| `ii_researcher/tool_clients/scraper/scraper.py` (196) | `rust/src/scrape/mod.rs`, `route.rs`, `clean.rs` | Dispatch/routing/normalization (R30–R31, R44–R45) |
| `ii_researcher/tool_clients/scraper/tavily_extract/__init__.py` (0) | `rust/src/scrape/mod.rs` | Empty marker |
| `ii_researcher/tool_clients/scraper/tavily_extract/tavily_extract.py` (63) | `rust/src/scrape/tavily.rs` | (R37) |
| `ii_researcher/tool_clients/scraper/utils.py` (69) | `rust/src/scrape/html.rs`, `route.rs` | Title/body + PDF URL check (R31–R32) |
| `ii_researcher/tool_clients/scraper/youtube/__init__.py` (0) | `rust/src/scrape/mod.rs` | Empty marker |
| `ii_researcher/tool_clients/scraper/youtube/youtube.py` (61) | `rust/src/scrape/youtube.rs` | Captions via external `yt-dlp` runner (R39–R40) |
| `ii_researcher/tool_clients/search_client.py` (149) | `rust/src/search/mod.rs`, `serpapi.rs`, `tavily.rs`, `jina.rs` | Provider dispatch (R25–R29) |
| `ii_researcher/utils/__init__.py` (3) | `rust/src/lib.rs` (doc comment only) | Docstring-only package |
| `ii_researcher/utils/prompt.py` (59) | — | All 10 templates unused at baseline; not ported (R07 above) |
| `ii_researcher/utils/stream.py` (56) | `rust/src/events.rs` | Stream event envelope (R19) |
| `ii_researcher/utils/text_tools.py` (39) | `rust/src/text.rs` | (R08) |
| `ii_researcher/utils/url_tools.py` (156) | `rust/src/url.rs` | (R09–R11) |

### Test files (23 baseline)

| Python test file | Rust destination (row) | Status at R96 writing |
| --- | --- | --- |
| `tests/utils/test_text_tools.py`, `tests/utils/test_url_tools.py`, `tests/reasoning/test_utils.py`, `tests/reasoning/models/test_action.py`, `test_output.py`, `test_trace.py` | `rust/tests/parity_parsing.rs` (R83) | Mapped in R83 section above |
| `tests/reasoning/test_config.py`, `tests/reasoning/clients/test_openai_client.py` | `rust/tests/parity_model.rs` (R84) | Mapped in R84 section above |
| `tests/reasoning/tools/test_registry.py`, `test_tool_history.py`, `test_web_search.py`, `test_web_scraper.py` | `rust/tests/parity_tools.rs` (R85) | File landed from concurrent R85 worker |
| `tests/tool_clients/test_search_client.py`, `test_scrape_client.py`, `tests/tool_clients/scraper/test_scraper.py`, `test_scraper_utils.py` | `rust/tests/parity_sources.rs` (R86) | File landed from concurrent R86 worker |
| `tests/tool_clients/compressors/test_compressor_client.py`, `test_context_compressor.py`, `test_embedding_compressor.py`, `test_llm_compressor.py` | `rust/tests/parity_compression.rs` (R87) | File landed from concurrent R87 worker |
| `tests/reasoning/builders/test_report.py`, `tests/reasoning/test_agent.py`, `tests/utils/test_stream.py` | `rust/tests/parity_research.rs` (R88) | File landed from concurrent R88 worker |
| *(no Python file)* frontend SSE, CLI, MCP entry-point checks | `rust/tests/frontend_sse.rs` (R89), `cli.rs` (R90), `mcp_stdio.rs` (R91) | All three files landed from concurrent workers (`frontend_sse.rs`, `cli.rs`, `mcp_stdio.rs`; plus `mcp_search_stdio.rs`/`mcp_discovery.rs` discovery suites) |

Python-only checks (monkeypatching module globals, package
auto-installation) have no Rust counterpart by construction; rows
R83–R88 record each such disposition in their own sections. The Rust
suites run offline against stubs, so no case needs a real credential.

### Package exports (`__init__.py` surfaces)

| Python surface | Rust equivalent |
| --- | --- |
| `ii_researcher` — `__version__` only | `ii_researcher::VERSION` (`rust/src/lib.rs`) |
| `reasoning.models` — `Action`, `ModelOutput`, `Trace`, `Turn` | `reasoning::{action,output,trace}` types |
| `reasoning.clients` — `OpenAIClient` | `model::{transport,reasoning,stream,structured}` client types |
| `reasoning.tools` — `BaseTool`, `WebSearchTool`, `WebScraperTool`, `register_tool`, `get_tool`, `list_tools`, `get_all_tools`, `format_tool_descriptions` | `tools::registry` (`WebSearchTool` same name; `WebScraperTool` → `PageVisitTool`) |
| `tool_clients.compressor` — `Compressor`, `ContextCompressor`, `EmbeddingCompressor`, `LLMCompressor` | `compress::*` |
| `tool_clients.scraper` — `BeautifulSoupScraper`, `PyMuPDFScraper`, `BrowserScraper`, `TavilyExtract`, `YoutubeScraper`, `FirecrawlScraper`, `Scraper` | `scrape::*` adapters behind the `ScrapeAdapter` seam + `scrape::Scraper` dispatch (R30, R45) |
| `utils`, `reasoning`, `tool_clients`, and all adapter subpackages | Module markers only; no exports to carry over |

### Declared dependencies (`pyproject.toml`) vs baseline imports

Import counts are direct `import`/`from` statements across the 56
runtime files at 59525d9. "Unused" means no direct import; transitive
use is noted where it exists.

| Declared | Direct import at baseline | Disposition |
| --- | --- | --- |
| `baml-py==0.77.0`, `baml-cli>=0.1.0` | none | **Declared but unused** |
| `markdownify>=1.0.0` | none | **Declared but unused** |
| `readability-lxml>=0.8.1` | none | **Declared but unused** |
| `click>=8.1.8` | none (CLI uses `argparse`) | **Declared but unused** |
| `litellm[proxy]>=1.63.6` | none in-process | Used only as the external proxy service (`docker/Dockerfile.litellm`); retained as an external service in Rust too |
| `lxml[html-clean]>=5.3.1` | no import; parser name `"lxml"` passed to BeautifulSoup in 3 files | Indirect need via bs4 parser choice; Rust uses its own HTML parser |
| `pydantic`, `fastapi`, `uvicorn` | yes | Python API surface; replaced by axum in Rust |
| `requests`, `bs4`, `tavily-python`, `colorama`, `langchain-community`, `langchain-openai`, `markdown`, `clean-text[gpl]`, `pymupdf` | yes | Replaced by reqwest/scraper/hand-written adapters, `lopdf` for PDF, etc. |
| `yt-dlp>=2025.2.19` | subprocess invocation | Retained as optional external tool (Rust spawns it from `PATH`) |

Used at baseline but **not declared** in `pyproject.toml`:
`selenium` (+ `browser_cookie3`, lazy imports in `browser.py`),
`openai`, `python-dotenv`, `numpy`. The Rust port declares every
dependency it uses in `rust/Cargo.toml` (locked by `rust/Cargo.lock`);
no Python dependency carries over. `uv.lock` (454 `[[package]]`
entries, Python`>=3.10` markers) freezes the Python environment
as-is and is **unchanged** by this port.

### Python releases — separate decision, unchanged

- `.github/workflows/release_pypi.yaml`: on every push builds the
  sdist/wheel (`python -m build`); publishing to PyPI (trusted
  publishing, `pypi` environment) only on `refs/tags/*`; then
  Sigstore-signs and attaches dists to a GitHub Release.
- `.github/workflows/release_testpypi.yaml`: on push to `main` builds
  and publishes to TestPyPI (`testpypi` environment).
- `.github/workflows/test.yml` (Python 3.10 flake8 + pytest) stays;
  `.github/workflows/rust.yml` (R94) adds fmt/clippy/locked tests.

This port changes **none** of the Python release or CI workflows and
does not stop, replace, or gate the Python distribution. Whether the
PyPI package continues, is deprecated, or is superseded by Rust
binaries/releases is a separate release decision for the maintainers;
Rust currently has no release workflow. `pyproject.toml`,
`uv.lock`, and both release workflows are retained byte-for-byte.

### Benchmark data

`benchs/ds_to_test_final_56.json` is JSON Lines, 56 rows, fields
`task_id`, `Question`, `Level`, `Final answer`, `file_name`,
`file_path`, `Annotator Metadata`, `tools`, `num_tools` (Level
distribution: 1×28, 2×24, 3×4). It is input data only: the Rust
offline replay runner (`rust/examples/replay_benchmark.rs`, R97)
reads the same file with scripted replies. Replay success proves
harness wiring only and is **not** the published model accuracy in
`README.md` (84.12%, DeepSeek-R1-0528); the dataset is unchanged.

### Post-baseline files in this checkout (not in the 56/23 baseline)

| File | Origin | Rust disposition |
| --- | --- | --- |
| `ii_researcher/delivery.py` | `ec1aa7d`, axiom `AX-II-RESEARCH-DURABLE-DELIVERY` (`.axioms.md`): checkpoint Markdown, publish Selfactor artifact + Brain chunks, retry per destination, `II_RESEARCH_LOCAL_ONLY=1` for local-only | **Not ported (no row).** Rust CLI runs effectively local-only; flagged in `rust/src/bin/ii-researcher.rs` module docs. Deferred integration, see `rust/docs/cutover.md` |
| `tests/reasoning/test_research_delivery.py` | `ec1aa7d` | Python-only until delivery is ported; no Rust counterpart |

Compose WebDriver limitation (verified against `docker-compose.yml`
and `rust/src/scrape/browser.rs`): the `api` container runs no
WebDriver service and the default factory endpoint
`http://127.0.0.1:4444` (`DEFAULT_WEBDRIVER_ENDPOINT`) is container
loopback, with no endpoint env var passed through Compose — so
`SCRAPER_PROVIDER=browser` under Compose cannot reach a host driver.
The public seam accepts a configured endpoint
(`WebDriverHttpFactory::new(endpoint)` via
`BrowserScraper::with_driver_factory`) for library embedders; wiring
it through Compose is deferred (see `rust/docs/cutover.md`).
