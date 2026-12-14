//! YouTube caption adapter (R39, R40).
//!
//! Port of `YoutubeScraper` in
//! `ii_researcher/tool_clients/scraper/youtube/youtube.py`.
//!
//! Python asks yt-dlp for video info, prefers manual subtitles for
//! the configured language (`"en"`), falls back to automatic
//! captions, downloads the first track's URL, and joins the `utf8`
//! segments of every timedtext event. The yt-dlp invocation and
//! the caption download sit behind injected seams ([`YtDlpRunner`],
//! [`CaptionFetcher`]) so tests never touch the network or a real
//! yt-dlp binary.
//!
//! Baseline quirks preserved or mapped deliberately:
//! - No captions returns the bare string `"No subtitles available
//!   for the requested language."` in Python, which the caller
//!   cannot unpack into `(content, title)`. Here it is the typed
//!   [`YoutubeError::MissingCaptions`] carrying the video title;
//!   at the [`ScrapeAdapter`] seam it becomes an empty-content
//!   result (the common too-short path drops it downstream).
//! - Any yt-dlp, download, or shape failure in Python returns the
//!   bare string `""` (same unpack failure). Here those are typed
//!   errors at the inherent boundary and [`ScrapedContent::empty`]
//!   at the seam, so the result type is never violated.
//! - Caption decoding follows the baseline loop strictly: events
//!   without a `segs` key are skipped (`if "segs" in event`), but
//!   a present `segs` that is not an array, a non-object event, or
//!   a segment without a string `utf8` aborts the whole track as
//!   malformed — Python raised `KeyError`/`TypeError` there and
//!   returned `""`, discarding any text already joined. A response
//!   without a usable `events` array is likewise malformed.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;

use super::{ScrapeAdapter, ScrapeError, ScrapedContent};

/// Default caption language (`self.lang = "en"` in Python).
pub const DEFAULT_LANG: &str = "en";
/// Message Python returns when no caption track exists for the
/// requested language.
pub const NO_SUBTITLES_MESSAGE: &str = "No subtitles available for the requested language.";
/// Timeout for the default caption fetcher. Python's
/// `requests.get(subtitle_url)` sets no timeout; the Rust default
/// bounds the wait instead.
pub const DEFAULT_FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// Failures from metadata extraction, track selection, or caption
/// download/decoding. At the [`ScrapeAdapter`] boundary every
/// variant maps to an empty-content result (missing captions keep
/// the video title); the typed form exists so callers and tests
/// can observe which stage failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YoutubeError {
    /// The yt-dlp runner could not spawn or exited unsuccessfully.
    Runner { message: String },
    /// No manual or automatic caption track exists for the
    /// configured language. Carries the video title when known.
    MissingCaptions { title: String },
    /// A metadata or caption payload had an unexpected shape
    /// (Python's `KeyError`/`TypeError` paths).
    Malformed {
        /// What was being decoded, e.g. `"yt-dlp info"`.
        context: String,
        /// Human-readable detail.
        message: String,
    },
    /// Downloading the caption track failed.
    Fetch {
        /// Caption URL that was requested.
        url: String,
        /// HTTP status code, when the server answered.
        status: Option<u16>,
        /// Transport error text.
        message: String,
    },
}

impl fmt::Display for YoutubeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            YoutubeError::Runner { message } => {
                write!(f, "Error fetching subtitles: yt-dlp failed: {message}")
            }
            YoutubeError::MissingCaptions { .. } => f.write_str(NO_SUBTITLES_MESSAGE),
            YoutubeError::Malformed { context, message } => {
                write!(f, "malformed {context}: {message}")
            }
            YoutubeError::Fetch {
                url,
                status: Some(status),
                message,
            } => write!(
                f,
                "fetching captions from {url} failed with HTTP {status}: {message}"
            ),
            YoutubeError::Fetch { url, message, .. } => {
                write!(f, "fetching captions from {url} failed: {message}")
            }
        }
    }
}

impl std::error::Error for YoutubeError {}

/// Runs yt-dlp metadata extraction for a video URL and returns the
/// parsed info JSON. The default impl spawns the `yt-dlp` binary;
/// tests inject canned info.
#[async_trait]
pub trait YtDlpRunner: Send + Sync + 'static {
    /// Extract the info dict for `url` without downloading media.
    async fn extract_info(&self, url: &str) -> Result<Value, YoutubeError>;
}

/// Downloads one caption track URL and parses its JSON body. The
/// default impl uses reqwest; tests inject canned payloads.
#[async_trait]
pub trait CaptionFetcher: Send + Sync + 'static {
    /// Fetch and JSON-decode the caption response at `url`.
    async fn fetch_json(&self, url: &str) -> Result<Value, YoutubeError>;
}

/// Default [`YtDlpRunner`] spawning the `yt-dlp` executable.
///
/// Python builds `YoutubeDL({"quiet": True, "no_warnings": True,
/// "writesubtitles": True, "writeautomaticsub": True,
/// "skip_download": True})` and calls `extract_info(link,
/// download=False)`. The CLI equivalent passes `--skip-download
/// --write-subs --write-auto-subs --quiet --no-warnings
/// --dump-single-json`, which prints the same info dict as JSON.
#[derive(Debug, Clone)]
pub struct CommandYtDlpRunner {
    program: PathBuf,
}

impl Default for CommandYtDlpRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandYtDlpRunner {
    /// Runner spawning `yt-dlp` from PATH.
    pub fn new() -> Self {
        Self {
            program: PathBuf::from("yt-dlp"),
        }
    }

    /// Runner spawning a specific executable (alternate installs,
    /// test doubles).
    pub fn with_program(program: impl Into<PathBuf>) -> Self {
        Self {
            program: program.into(),
        }
    }
}

#[async_trait]
impl YtDlpRunner for CommandYtDlpRunner {
    async fn extract_info(&self, url: &str) -> Result<Value, YoutubeError> {
        let output = tokio::process::Command::new(&self.program)
            .kill_on_drop(true)
            .args([
                "--skip-download",
                "--write-subs",
                "--write-auto-subs",
                "--quiet",
                "--no-warnings",
                "--dump-single-json",
            ])
            .arg(url)
            .output()
            .await
            .map_err(|error| YoutubeError::Runner {
                message: format!("spawning {}: {error}", self.program.display()),
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let detail = stderr.trim();
            let detail = if detail.is_empty() {
                format!("exit status {}", output.status)
            } else {
                detail.to_string()
            };
            return Err(YoutubeError::Runner { message: detail });
        }
        serde_json::from_slice(&output.stdout).map_err(|error| YoutubeError::Malformed {
            context: "yt-dlp info".to_string(),
            message: format!("invalid JSON from {}: {error}", self.program.display()),
        })
    }
}

/// Default [`CaptionFetcher`] over a reqwest client built with
/// [`DEFAULT_FETCH_TIMEOUT`].
#[derive(Debug, Clone)]
pub struct ReqwestCaptionFetcher {
    client: reqwest::Client,
}

impl ReqwestCaptionFetcher {
    /// Fetcher whose client times out after
    /// [`DEFAULT_FETCH_TIMEOUT`].
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .timeout(DEFAULT_FETCH_TIMEOUT)
            .build()
            .expect("default reqwest client");
        Self { client }
    }

    /// Fetcher over a caller-supplied client.
    pub fn with_client(client: reqwest::Client) -> Self {
        Self { client }
    }
}

impl Default for ReqwestCaptionFetcher {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl CaptionFetcher for ReqwestCaptionFetcher {
    async fn fetch_json(&self, url: &str) -> Result<Value, YoutubeError> {
        let response = self
            .client
            .get(url)
            .send()
            .await
            .map_err(|error| YoutubeError::Fetch {
                url: url.to_string(),
                status: error.status().map(|code| code.as_u16()),
                message: error.to_string(),
            })?;
        let status = response.status();
        if !status.is_success() {
            return Err(YoutubeError::Fetch {
                url: url.to_string(),
                status: Some(status.as_u16()),
                message: format!("server answered {status}"),
            });
        }
        response
            .json()
            .await
            .map_err(|error| YoutubeError::Malformed {
                context: "caption response".to_string(),
                message: format!("decoding JSON from {url}: {error}"),
            })
    }
}

/// The caption track chosen for a video: its download URL and the
/// video title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedCaption {
    pub url: String,
    pub title: String,
}

/// Video title from an info payload, or empty when absent (Python:
/// `info.get("title", "")`).
pub fn info_title(info: &Value) -> String {
    info.get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

/// First track URL under `info[key][lang]`, when that list exists
/// and is non-empty. A present-but-malformed first entry (missing
/// or non-string `url`) is [`YoutubeError::Malformed`], matching
/// Python's `subtitle_list[0]["url"]` failure; missing, non-object,
/// non-array, or empty lists yield `None` so the caller falls
/// through to the next source.
fn first_track_url(info: &Value, key: &str, lang: &str) -> Option<Result<String, YoutubeError>> {
    let tracks = info.get(key)?.as_object()?.get(lang)?;
    let list = tracks.as_array()?;
    let first = list.first()?;
    Some(
        first
            .get("url")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| YoutubeError::Malformed {
                context: "subtitle track".to_string(),
                message: format!("first {lang} caption track in {key} has no url string"),
            }),
    )
}

/// Choose the caption track for `lang`: manual subtitles first,
/// automatic captions as fallback, exactly Python's
/// `subtitles.get(lang, []) or automatic_captions.get(lang, [])`.
///
/// Returns `Ok(None)` when neither source has a track;
/// `Ok(Some(_))` with the first track's URL and the video title
/// otherwise. A non-object info payload is malformed.
pub fn select_caption_track(
    info: &Value,
    lang: &str,
) -> Result<Option<SelectedCaption>, YoutubeError> {
    if !info.is_object() {
        return Err(YoutubeError::Malformed {
            context: "yt-dlp info".to_string(),
            message: "expected a JSON object".to_string(),
        });
    }
    let title = info_title(info);
    for key in ["subtitles", "automatic_captions"] {
        if let Some(result) = first_track_url(info, key, lang) {
            return result.map(|url| Some(SelectedCaption { url, title }));
        }
    }
    Ok(None)
}

/// Join caption segments from a timedtext response (R40):
/// concatenate the `utf8` field of every segment of every event,
/// in order, with no separator — Python's `subtitle_text +=
/// seg["utf8"]` loop.
///
/// Baseline parity, strict: events without a `segs` key are
/// skipped, but anything malformed past that point fails the
/// whole extraction as [`YoutubeError::Malformed`] — a non-object
/// event, a `segs` value that is not an array, or a segment
/// without a string `utf8`. Python raised `KeyError`/`TypeError`
/// on exactly those shapes and returned `""`, discarding text
/// joined so far; valid segments before a bad one do not rescue
/// the track. A payload whose `events` is missing or not an
/// array is malformed for the same reason.
pub fn decode_captions(value: &Value) -> Result<String, YoutubeError> {
    let malformed = |message: &str| YoutubeError::Malformed {
        context: "caption response".to_string(),
        message: message.to_string(),
    };
    let events = value
        .get("events")
        .ok_or_else(|| malformed("missing events"))?;
    let events = events
        .as_array()
        .ok_or_else(|| malformed("events is not an array"))?;
    let mut text = String::new();
    for event in events {
        if !event.is_object() {
            return Err(malformed("event is not an object"));
        }
        let Some(segments) = event.get("segs") else {
            continue;
        };
        let segments = segments
            .as_array()
            .ok_or_else(|| malformed("segs is not an array"))?;
        for segment in segments {
            let utf8 = segment
                .get("utf8")
                .and_then(Value::as_str)
                .ok_or_else(|| malformed("segment missing utf8 string"))?;
            text.push_str(utf8);
        }
    }
    Ok(text)
}

/// YouTube adapter mirroring `YoutubeScraper` behind the shared
/// [`ScrapeAdapter`] seam. The metadata runner and caption fetcher
/// are injected at construction; the language defaults to `"en"`.
pub struct YoutubeScraper {
    lang: String,
    runner: Arc<dyn YtDlpRunner>,
    fetcher: Arc<dyn CaptionFetcher>,
}

impl Default for YoutubeScraper {
    fn default() -> Self {
        Self::new()
    }
}

impl YoutubeScraper {
    /// Adapter with the `yt-dlp` command runner, the reqwest
    /// caption fetcher, and English captions.
    pub fn new() -> Self {
        Self {
            lang: DEFAULT_LANG.to_string(),
            runner: Arc::new(CommandYtDlpRunner::new()),
            fetcher: Arc::new(ReqwestCaptionFetcher::new()),
        }
    }

    /// Adapter over injected runner and fetcher seams.
    pub fn with_runner_fetcher(
        runner: Arc<dyn YtDlpRunner>,
        fetcher: Arc<dyn CaptionFetcher>,
    ) -> Self {
        Self {
            lang: DEFAULT_LANG.to_string(),
            runner,
            fetcher,
        }
    }

    /// Select captions in `lang` instead of English.
    pub fn with_lang(mut self, lang: impl Into<String>) -> Self {
        self.lang = lang.into();
        self
    }

    /// Scrape one video URL with typed errors. Success returns the
    /// joined caption text and the video title; missing captions
    /// are [`YoutubeError::MissingCaptions`] (the empty-content
    /// path), everything else is a typed failure.
    pub async fn scrape_url(&self, url: &str) -> Result<ScrapedContent, YoutubeError> {
        let info = self.runner.extract_info(url).await?;
        let Some(selected) = select_caption_track(&info, &self.lang)? else {
            return Err(YoutubeError::MissingCaptions {
                title: info_title(&info),
            });
        };
        let payload = self.fetcher.fetch_json(&selected.url).await?;
        let text = decode_captions(&payload)?;
        Ok(ScrapedContent::new(text, selected.title))
    }
}

#[async_trait]
impl ScrapeAdapter for YoutubeScraper {
    fn name(&self) -> &'static str {
        "YoutubeScraper"
    }

    async fn scrape(&self, url: &str) -> Result<ScrapedContent, ScrapeError> {
        Ok(match self.scrape_url(url).await {
            Ok(content) => content,
            // Python's no-subtitles string cannot be unpacked by
            // the caller; the seam maps it to empty content with
            // the title kept, which the common <100-char path then
            // drops as raw_content None.
            Err(YoutubeError::MissingCaptions { title }) => ScrapedContent::new("", title),
            Err(_) => ScrapedContent::empty(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scrape::StubServer;
    use serde_json::json;

    struct FakeRunner {
        result: Result<Value, String>,
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl YtDlpRunner for FakeRunner {
        async fn extract_info(&self, url: &str) -> Result<Value, YoutubeError> {
            self.seen.lock().expect("seen").push(url.to_string());
            self.result
                .clone()
                .map_err(|message| YoutubeError::Runner { message })
        }
    }

    struct FakeFetcher {
        result: Result<Value, YoutubeError>,
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl CaptionFetcher for FakeFetcher {
        async fn fetch_json(&self, url: &str) -> Result<Value, YoutubeError> {
            self.seen.lock().expect("seen").push(url.to_string());
            self.result.clone()
        }
    }

    fn captions_payload() -> Value {
        // Baseline probe payload: events with and without segs.
        json!({"events": [
            {"tStartMs": 0, "segs": [{"utf8": "Hello "}, {"utf8": "world"}]},
            {"tStartMs": 100},
            {"segs": [{"utf8": "!"}]},
        ]})
    }

    type SeenUrls = Arc<std::sync::Mutex<Vec<String>>>;

    fn scraper_with(
        info: Value,
        payload: Result<Value, YoutubeError>,
    ) -> (YoutubeScraper, SeenUrls, SeenUrls) {
        let runner_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fetch_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let scraper = YoutubeScraper::with_runner_fetcher(
            Arc::new(FakeRunner {
                result: Ok(info),
                seen: runner_seen.clone(),
            }),
            Arc::new(FakeFetcher {
                result: payload,
                seen: fetch_seen.clone(),
            }),
        );
        (scraper, runner_seen, fetch_seen)
    }

    #[tokio::test]
    async fn prefer_manual_english_captions() {
        let (scraper, runner_seen, fetch_seen) = scraper_with(
            json!({"title": "T1",
                   "subtitles": {"en": [{"url": "manual-url"}]},
                   "automatic_captions": {"en": [{"url": "auto-url"}]}}),
            Ok(captions_payload()),
        );
        let content = scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .expect("scrape");
        assert_eq!(content.content, "Hello world!");
        assert_eq!(content.title, "T1");
        assert_eq!(scraper.name(), "YoutubeScraper");
        assert_eq!(
            runner_seen.lock().expect("seen").as_slice(),
            ["https://youtube.com/watch?v=x"]
        );
        assert_eq!(fetch_seen.lock().expect("seen").as_slice(), ["manual-url"]);
    }

    #[tokio::test]
    async fn falls_back_to_automatic_captions() {
        for info in [
            json!({"title": "T2", "subtitles": {},
                   "automatic_captions": {"en": [{"url": "auto-url"}]}}),
            // Empty manual list also falls back (Python `or`).
            json!({"title": "T2", "subtitles": {"en": []},
                   "automatic_captions": {"en": [{"url": "auto-url"}]}}),
        ] {
            let (scraper, _runner_seen, fetch_seen) = scraper_with(info, Ok(captions_payload()));
            let content = scraper
                .scrape_url("https://youtube.com/watch?v=x")
                .await
                .expect("scrape");
            assert_eq!(content.content, "Hello world!");
            assert_eq!(fetch_seen.lock().expect("seen").as_slice(), ["auto-url"]);
        }
    }

    #[tokio::test]
    async fn missing_captions_map_to_empty_content_path() {
        let (scraper, _runner_seen, fetch_seen) = scraper_with(
            json!({"title": "T4", "subtitles": {}, "automatic_captions": {}}),
            Ok(captions_payload()),
        );
        let error = scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .unwrap_err();
        assert_eq!(
            error,
            YoutubeError::MissingCaptions {
                title: "T4".to_string()
            }
        );
        assert_eq!(error.to_string(), NO_SUBTITLES_MESSAGE);
        assert!(fetch_seen.lock().expect("seen").is_empty());
        // At the shared seam: empty content, title kept — the
        // common path that yields raw_content None downstream.
        let content = scraper
            .scrape("https://youtube.com/watch?v=x")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::new("", "T4"));
    }

    #[tokio::test]
    async fn other_language_only_is_missing() {
        let (scraper, _r, _f) = scraper_with(
            json!({"title": "T6", "subtitles": {"de": [{"url": "u"}]}}),
            Ok(captions_payload()),
        );
        let error = scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .unwrap_err();
        assert!(
            matches!(error, YoutubeError::MissingCaptions { .. }),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn configured_language_selects_its_track() {
        let (scraper, _r, fetch_seen) = scraper_with(
            json!({"title": "German",
                   "subtitles": {"de": [{"url": "de-url"}], "en": [{"url": "en-url"}]}}),
            Ok(captions_payload()),
        );
        let scraper = scraper.with_lang("de");
        scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .expect("scrape");
        assert_eq!(fetch_seen.lock().expect("seen").as_slice(), ["de-url"]);
    }

    #[tokio::test]
    async fn malformed_first_track_does_not_fall_back() {
        let (scraper, _r, fetch_seen) = scraper_with(
            json!({"title": "T9",
                   "subtitles": {"en": [{"format": "json3"}]},
                   "automatic_captions": {"en": [{"url": "auto-url"}]}}),
            Ok(captions_payload()),
        );
        let error = scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .unwrap_err();
        assert!(matches!(error, YoutubeError::Malformed { .. }), "{error:?}");
        assert!(fetch_seen.lock().expect("seen").is_empty());
        let content = scraper
            .scrape("https://youtube.com/watch?v=x")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
    }

    #[test]
    fn decode_joins_segments_and_title_comes_from_info() {
        let info = json!({"title": "T1", "subtitles": {"en": [{"url": "u"}]}});
        let selected = select_caption_track(&info, "en")
            .expect("select")
            .expect("track");
        assert_eq!(selected.title, "T1");
        assert_eq!(
            decode_captions(&captions_payload()).expect("decode"),
            "Hello world!"
        );
    }

    #[test]
    fn decode_rejects_missing_or_nonarray_events() {
        for payload in [json!({}), json!({"events": "nope"}), json!({"events": 7})] {
            let error = decode_captions(&payload).unwrap_err();
            assert!(
                matches!(error, YoutubeError::Malformed { .. }),
                "{payload} -> {error:?}"
            );
        }
        assert_eq!(decode_captions(&json!({"events": []})).expect("empty"), "");
    }

    #[test]
    fn decode_valid_text_then_bad_segment_fails_whole_track() {
        // Review case: valid text followed by {"segs":[{}]} must
        // fail like the baseline (KeyError -> ""), not return the
        // valid prefix.
        let payload = json!({"events": [
            {"segs": [{"utf8": "Valid "}]},
            {"segs": [{}]},
        ]});
        let error = decode_captions(&payload).unwrap_err();
        assert!(
            matches!(error, YoutubeError::Malformed { .. }),
            "{payload} -> {error:?}"
        );
        assert!(
            error.to_string().contains("segment missing utf8"),
            "{error}"
        );
    }

    #[test]
    fn decode_rejects_each_malformed_shape_strictly() {
        for payload in [
            // seg without utf8 as the first segment
            json!({"events": [{"segs": [{"nope": 1}]}]}),
            // utf8 present but not a string (Python += TypeError)
            json!({"events": [{"segs": [{"utf8": 3}]}]}),
            json!({"events": [{"segs": [{"utf8": null}]}]}),
            // bare-string segment (Python seg["utf8"] TypeError)
            json!({"events": [{"segs": ["bare"]}]}),
            // segs present but not an array (incl. null)
            json!({"events": [{"segs": "not-an-array"}]}),
            json!({"events": [{"segs": null}]}),
            // non-object event
            json!({"events": ["not-an-object"]}),
            json!({"events": [7]}),
            // valid event, then malformed segs in a later event
            json!({"events": [{"segs": [{"utf8": "ok"}]}, {"segs": "bad"}]}),
        ] {
            let error = decode_captions(&payload).unwrap_err();
            assert!(
                matches!(error, YoutubeError::Malformed { .. }),
                "{payload} -> {error:?}"
            );
        }
    }

    #[test]
    fn decode_still_skips_events_without_segs_key() {
        // Baseline `if "segs" in event`: keyless events are the
        // one skipped shape (covered by the probe payload too).
        let payload = json!({"events": [
            {"tStartMs": 0},
            {"segs": [{"utf8": "Kept"}]},
            {"tStartMs": 5},
        ]});
        assert_eq!(decode_captions(&payload).expect("decode"), "Kept");
    }

    #[tokio::test]
    async fn malformed_caption_tail_fails_extraction_and_seam_is_empty() {
        let (scraper, _r, _f) = scraper_with(
            json!({"title": "BadTail", "subtitles": {"en": [{"url": "u"}]}}),
            Ok(json!({"events": [
                {"segs": [{"utf8": "Valid "}]},
                {"segs": [{}]},
            ]})),
        );
        let error = scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .unwrap_err();
        assert!(matches!(error, YoutubeError::Malformed { .. }), "{error:?}");
        // Seam contract intact: empty pair, no partial content,
        // no panic — Python's "" unpacked by the caller.
        let content = scraper
            .scrape("https://youtube.com/watch?v=x")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
    }

    #[test]
    fn select_rejects_non_object_info() {
        let error = select_caption_track(&json!(["nope"]), "en").unwrap_err();
        assert!(matches!(error, YoutubeError::Malformed { .. }), "{error:?}");
    }

    #[tokio::test]
    async fn runner_failure_maps_to_empty_at_seam() {
        let runner_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fetch_seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let scraper = YoutubeScraper::with_runner_fetcher(
            Arc::new(FakeRunner {
                result: Err("yt-dlp blew up".to_string()),
                seen: runner_seen,
            }),
            Arc::new(FakeFetcher {
                result: Ok(captions_payload()),
                seen: fetch_seen.clone(),
            }),
        );
        let error = scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .unwrap_err();
        assert!(matches!(error, YoutubeError::Runner { .. }), "{error:?}");
        assert!(error.to_string().contains("yt-dlp blew up"), "{error}");
        assert!(fetch_seen.lock().expect("seen").is_empty());
        let content = scraper
            .scrape("https://youtube.com/watch?v=x")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
    }

    #[tokio::test]
    async fn fetch_failure_is_typed_and_maps_to_empty() {
        let (scraper, _r, _f) = scraper_with(
            json!({"title": "T", "subtitles": {"en": [{"url": "u"}]}}),
            Err(YoutubeError::Fetch {
                url: "u".to_string(),
                status: Some(404),
                message: "server answered 404 Not Found".to_string(),
            }),
        );
        let error = scraper
            .scrape_url("https://youtube.com/watch?v=x")
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                YoutubeError::Fetch {
                    status: Some(404),
                    ..
                }
            ),
            "{error:?}"
        );
        let content = scraper
            .scrape("https://youtube.com/watch?v=x")
            .await
            .expect("seam");
        assert_eq!(content, ScrapedContent::empty());
    }

    #[tokio::test]
    async fn reqwest_fetcher_reads_loopback_captions() {
        let body = r#"{"events":[{"segs":[{"utf8":"Loop "},{"utf8":"back"}]}]}"#.to_string();
        let server = StubServer::start(1, move |_request| {
            (
                200,
                vec![("Content-Type".to_string(), "application/json".to_string())],
                body.clone(),
            )
        });
        let fetcher = ReqwestCaptionFetcher::new();
        let payload = fetcher
            .fetch_json(&server.url("/captions"))
            .await
            .expect("fetch");
        assert_eq!(decode_captions(&payload).expect("decode"), "Loop back");
        assert_eq!(server.hit_count(), 1);
    }

    #[cfg(unix)]
    fn write_script(dir: &std::path::Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, body).expect("write script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod script");
        path
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_runner_spawns_program_with_baseline_flags() {
        let dir = std::env::temp_dir().join(format!("ii-youtube-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let args_file = dir.join("args.txt");
        let script = write_script(
            &dir,
            "fake-yt-dlp",
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" >> '{}'\n\
                 printf '%s' '{{\"title\":\"CmdTitle\",\"subtitles\":{{\"en\":[{{\"url\":\"u1\"}}]}}}}'\n",
                args_file.display()
            ),
        );
        let runner = CommandYtDlpRunner::with_program(&script);
        let info = runner
            .extract_info("https://youtube.com/watch?v=abc")
            .await
            .expect("extract");
        assert_eq!(info_title(&info), "CmdTitle");
        let args = std::fs::read_to_string(&args_file).expect("args file");
        for flag in [
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--quiet",
            "--no-warnings",
            "--dump-single-json",
        ] {
            assert!(args.contains(flag), "missing {flag} in {args:?}");
        }
        assert!(
            args.ends_with("https://youtube.com/watch?v=abc\n"),
            "{args:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_runner_nonzero_exit_is_runner_error() {
        let dir = std::env::temp_dir().join(format!("ii-youtube-test-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let script = write_script(&dir, "fake-yt-dlp", "#!/bin/sh\necho boom >&2\nexit 3\n");
        let runner = CommandYtDlpRunner::with_program(&script);
        let error = runner
            .extract_info("https://youtube.com/watch?v=abc")
            .await
            .unwrap_err();
        assert!(
            matches!(error, YoutubeError::Runner { ref message } if message.contains("boom")),
            "{error:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_runner_cancellation_kills_subprocess() {
        use std::time::{Duration, Instant};

        let dir = std::env::temp_dir().join(format!("ii-youtube-test-kill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        let pid_file = dir.join("pid.txt");
        // `exec` keeps the recorded pid attached to the sleeper.
        let script = write_script(
            &dir,
            "fake-yt-dlp",
            &format!(
                "#!/bin/sh\necho $$ > '{}'\nexec sleep 30\n",
                pid_file.display()
            ),
        );
        let runner = CommandYtDlpRunner::with_program(&script);
        let task =
            tokio::spawn(
                async move { runner.extract_info("https://youtube.com/watch?v=abc").await },
            );

        // Wait until the subprocess is actually running (it records
        // its pid before sleeping), then abort the request task:
        // dropping the in-flight future must kill the child via
        // kill_on_drop instead of leaving it sleeping.
        let deadline = Instant::now() + Duration::from_secs(5);
        let pid = loop {
            // The redirect creates the file before the echo writes,
            // so an empty read means "not ready yet", not malformed.
            let ready = std::fs::read_to_string(&pid_file)
                .ok()
                .and_then(|contents| contents.trim().parse::<i32>().ok());
            match ready {
                Some(pid) => break pid,
                None if Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                None => panic!("pid file never appeared with a pid"),
            }
        };
        task.abort();
        let _ = task.await;
        let alive = |pid: i32| {
            std::process::Command::new("/bin/kill")
                .args(["-0", &pid.to_string()])
                .status()
                .map(|status| status.success())
                .unwrap_or(false)
        };
        while alive(pid) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !alive(pid),
            "subprocess {pid} must be killed when the request is cancelled"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
