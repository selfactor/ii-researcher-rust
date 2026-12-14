//! URL handling utilities. Port of `ii_researcher/utils/url_tools.py`.
//!
//! The implementation reproduces the Python `urllib.parse` based
//! normalization step for step, including its quirks: the scheme regex
//! treats a leading `host:port` as a scheme, blank query values are
//! dropped by `parse_qsl`, only the fragments `top` and `/` are removed,
//! and path segments are percent-decoded without re-encoding.

use crate::error::{Result, ServiceError};

/// Schemes for which `urlparse` splits a `;params` suffix off the path.
const USES_PARAMS: &[&str] = &[
    "", "ftp", "hdl", "prospero", "http", "imap", "https", "shttp", "rtsp", "rtsps", "rtspu",
    "sip", "sips", "mms", "sftp", "tel",
];

/// Schemes for which `urlunparse` keeps an (empty) netloc component.
const USES_NETLOC: &[&str] = &[
    "",
    "ftp",
    "http",
    "gopher",
    "nntp",
    "telnet",
    "imap",
    "wais",
    "file",
    "mms",
    "https",
    "shttp",
    "snews",
    "prospero",
    "rtsp",
    "rtsps",
    "rtspu",
    "rsync",
    "svn",
    "svn+ssh",
    "sftp",
    "nfs",
    "git",
    "git+ssh",
    "ws",
    "wss",
    "itms-services",
];

/// Non-ASCII characters whose NFKC decomposition contains one of `/?#@:`,
/// mirroring the netloc check in `urllib.parse._checknetloc`.
const NFKC_SEPARATOR_CHARS: &[char] = &[
    '\u{2047}', '\u{2048}', '\u{2049}', '\u{2100}', '\u{2101}', '\u{2105}', '\u{2106}', '\u{2a74}',
    '\u{fe13}', '\u{fe16}', '\u{fe55}', '\u{fe56}', '\u{fe5f}', '\u{fe6b}', '\u{ff03}', '\u{ff0f}',
    '\u{ff1a}', '\u{ff1f}', '\u{ff20}',
];

/// Normalize a URL by standardizing format, removing default ports,
/// sorting query parameters, and handling encoding.
///
/// Mirrors `normalize_url` in `url_tools.py` (the Python `debug` flag only
/// controlled printing on decode failures, which cannot occur for valid
/// UTF-8 input, so it has no counterpart here).
///
/// # Errors
/// `ServiceError::Input` with message `Empty URL` for blank input, or
/// `Invalid URL "<url>": <cause>` matching the Python `ValueError` text.
pub fn normalize_url(url_string: &str) -> Result<String> {
    if url_string.is_empty() || python_trim(url_string).is_empty() {
        return Err(ServiceError::input("Empty URL"));
    }
    let stripped = python_trim(url_string);
    let working: String = if has_scheme_prefix(stripped) {
        stripped.to_string()
    } else {
        format!("https://{stripped}")
    };
    normalize_inner(&working)
        .map_err(|inner| ServiceError::input(format!("Invalid URL \"{working}\": {inner}")))
}

/// Filter a list of `(url, result)` pairs to those not yet visited.
///
/// Mirrors `get_unvisited_urls`: results keep input order and URLs are
/// compared by exact string equality against `visited_urls`.
pub fn get_unvisited_urls<'a, K, V, S>(all_urls: &'a [(K, V)], visited_urls: &[S]) -> Vec<&'a V>
where
    K: AsRef<str>,
    S: AsRef<str>,
{
    all_urls
        .iter()
        .filter(|(url, _)| {
            !visited_urls
                .iter()
                .any(|visited| visited.as_ref() == url.as_ref())
        })
        .map(|(_, result)| result)
        .collect()
}

/// Extract the domain (netloc) from a URL.
///
/// Mirrors `extract_domain`: no scheme is added and the netloc is returned
/// verbatim, including case, userinfo, and port.
///
/// # Errors
/// `ServiceError::Input` carrying the `urllib.parse` error message for
/// invalid bracketed hosts or netlocs that fail NFKC normalization.
pub fn extract_domain(url: &str) -> Result<String> {
    parse_url(url)
        .map(|parsed| parsed.netloc)
        .map_err(ServiceError::input)
}

/// `str.strip()` in Python: whitespace per `str.isspace()`, which covers
/// Unicode whitespace plus the C0 separators \x1c-\x1f.
fn python_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// The regex `^[a-zA-Z][a-zA-Z\d+\-.]*:` used to detect an existing scheme.
fn has_scheme_prefix(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() => {}
        _ => return false,
    }
    for c in chars {
        if c == ':' {
            return true;
        }
        let in_class = c.is_ascii_alphanumeric()
            || matches!(c, '+' | '-' | '.')
            || is_unicode_decimal_digit(c);
        if !in_class {
            return false;
        }
    }
    false
}

/// Codepoint ranges (Unicode 17) in category Nd, the `\d` class of the
/// Python scheme regex. Superscripts and fractions (category No, e.g.
/// `²`) are not decimal digits and must not match.
const UNICODE_ND_RANGES: &[(char, char)] = &[
    ('\u{30}', '\u{39}'),
    ('\u{660}', '\u{669}'),
    ('\u{6f0}', '\u{6f9}'),
    ('\u{7c0}', '\u{7c9}'),
    ('\u{966}', '\u{96f}'),
    ('\u{9e6}', '\u{9ef}'),
    ('\u{a66}', '\u{a6f}'),
    ('\u{ae6}', '\u{aef}'),
    ('\u{b66}', '\u{b6f}'),
    ('\u{be6}', '\u{bef}'),
    ('\u{c66}', '\u{c6f}'),
    ('\u{ce6}', '\u{cef}'),
    ('\u{d66}', '\u{d6f}'),
    ('\u{de6}', '\u{def}'),
    ('\u{e50}', '\u{e59}'),
    ('\u{ed0}', '\u{ed9}'),
    ('\u{f20}', '\u{f29}'),
    ('\u{1040}', '\u{1049}'),
    ('\u{1090}', '\u{1099}'),
    ('\u{17e0}', '\u{17e9}'),
    ('\u{1810}', '\u{1819}'),
    ('\u{1946}', '\u{194f}'),
    ('\u{19d0}', '\u{19d9}'),
    ('\u{1a80}', '\u{1a89}'),
    ('\u{1a90}', '\u{1a99}'),
    ('\u{1b50}', '\u{1b59}'),
    ('\u{1bb0}', '\u{1bb9}'),
    ('\u{1c40}', '\u{1c49}'),
    ('\u{1c50}', '\u{1c59}'),
    ('\u{a620}', '\u{a629}'),
    ('\u{a8d0}', '\u{a8d9}'),
    ('\u{a900}', '\u{a909}'),
    ('\u{a9d0}', '\u{a9d9}'),
    ('\u{a9f0}', '\u{a9f9}'),
    ('\u{aa50}', '\u{aa59}'),
    ('\u{abf0}', '\u{abf9}'),
    ('\u{ff10}', '\u{ff19}'),
    ('\u{104a0}', '\u{104a9}'),
    ('\u{10d30}', '\u{10d39}'),
    ('\u{10d40}', '\u{10d49}'),
    ('\u{11066}', '\u{1106f}'),
    ('\u{110f0}', '\u{110f9}'),
    ('\u{11136}', '\u{1113f}'),
    ('\u{111d0}', '\u{111d9}'),
    ('\u{112f0}', '\u{112f9}'),
    ('\u{11450}', '\u{11459}'),
    ('\u{114d0}', '\u{114d9}'),
    ('\u{11650}', '\u{11659}'),
    ('\u{116c0}', '\u{116c9}'),
    ('\u{116d0}', '\u{116e3}'),
    ('\u{11730}', '\u{11739}'),
    ('\u{118e0}', '\u{118e9}'),
    ('\u{11950}', '\u{11959}'),
    ('\u{11bf0}', '\u{11bf9}'),
    ('\u{11c50}', '\u{11c59}'),
    ('\u{11d50}', '\u{11d59}'),
    ('\u{11da0}', '\u{11da9}'),
    ('\u{11de0}', '\u{11de9}'),
    ('\u{11f50}', '\u{11f59}'),
    ('\u{16130}', '\u{16139}'),
    ('\u{16a60}', '\u{16a69}'),
    ('\u{16ac0}', '\u{16ac9}'),
    ('\u{16b50}', '\u{16b59}'),
    ('\u{16d70}', '\u{16d79}'),
    ('\u{1ccf0}', '\u{1ccf9}'),
    ('\u{1d7ce}', '\u{1d7ff}'),
    ('\u{1e140}', '\u{1e149}'),
    ('\u{1e2f0}', '\u{1e2f9}'),
    ('\u{1e4f0}', '\u{1e4f9}'),
    ('\u{1e5f1}', '\u{1e5fa}'),
    ('\u{1e950}', '\u{1e959}'),
    ('\u{1fbf0}', '\u{1fbf9}'),
];

fn is_unicode_decimal_digit(c: char) -> bool {
    // Ranges are sorted and disjoint; find the candidate range whose
    // start is the greatest one <= c.
    let idx = UNICODE_ND_RANGES.partition_point(|&(lo, _)| lo <= c);
    idx > 0 && c <= UNICODE_ND_RANGES[idx - 1].1
}

fn normalize_inner(working: &str) -> std::result::Result<String, String> {
    let parsed = parse_url(working)?;

    // Normalize hostname: lowercase the whole netloc, strip one leading
    // "www.", and drop the port only when it is the scheme default
    // (compared as a string, so "080" is kept).
    let netloc_lower = parsed.netloc.to_lowercase();
    let (hostname_part, port_part) = match netloc_lower.find(':') {
        Some(idx) => (&netloc_lower[..idx], Some(&netloc_lower[idx + 1..])),
        None => (netloc_lower.as_str(), None),
    };
    let hostname = hostname_part.strip_prefix("www.").unwrap_or(hostname_part);
    let netloc = match port_part {
        Some(port)
            if (parsed.scheme == "http" && port == "80")
                || (parsed.scheme == "https" && port == "443") =>
        {
            hostname.to_string()
        }
        Some(port) => format!("{hostname}:{port}"),
        None => hostname.to_string(),
    };

    // Normalize path: percent-decode each non-empty segment, keep a
    // trailing slash when the parsed path ended with one, then collapse
    // runs of slashes (decoding can introduce new ones, e.g. %2F).
    let mut segments: Vec<String> = Vec::new();
    for segment in parsed.path.split('/') {
        if !segment.is_empty() {
            segments.push(unquote(segment));
        }
    }
    let mut normalized_path = format!("/{}", segments.join("/"));
    if parsed.path.ends_with('/') && normalized_path != "/" {
        normalized_path.push('/');
    }
    let normalized_path = collapse_slashes(&normalized_path);

    // Sort query parameters by key (stable, so repeated keys keep their
    // relative order). Blank values never reach this loop: `parse_qsl`
    // drops them by default.
    let mut query_items: Vec<(String, String)> = Vec::new();
    let mut parsed_query = parse_qsl(&parsed.query);
    parsed_query.sort_by(|a, b| a.0.cmp(&b.0));
    for (key, value) in parsed_query {
        if key.is_empty() {
            continue;
        }
        if value.is_empty() {
            query_items.push((key, String::new()));
            continue;
        }
        let decoded_value = unquote(&value);
        if quote(&decoded_value, "/") == value {
            query_items.push((key, decoded_value));
        } else {
            query_items.push((key, value));
        }
    }
    let query = urlencode(&query_items);

    // Handle fragment: "", "top", and "/" are dropped.
    let mut fragment = parsed.fragment.clone();
    if fragment == "top" || fragment == "/" {
        fragment.clear();
    } else if !fragment.is_empty() {
        let decoded_fragment = unquote(&fragment);
        if quote(&decoded_fragment, "/") == fragment {
            fragment = decoded_fragment;
        }
    }

    let mut normalized_url = reconstruct(
        &parsed.scheme,
        &netloc,
        &normalized_path,
        &parsed.params,
        &query,
        &fragment,
    );

    // Final decode pass from the Python original.
    let decoded_url = unquote(&normalized_url);
    if quote(&decoded_url, "/") == normalized_url {
        normalized_url = decoded_url;
    }
    Ok(normalized_url)
}

struct ParsedUrl {
    scheme: String,
    netloc: String,
    path: String,
    params: String,
    query: String,
    fragment: String,
}

/// Replica of the `urllib.parse.urlparse` subset used by `url_tools.py`.
/// `Err` carries the Python `ValueError` message verbatim.
fn parse_url(url: &str) -> std::result::Result<ParsedUrl, String> {
    // urlsplit only lstrips C0 controls and space, then removes \t \r \n
    // everywhere.
    let stripped = url.trim_start_matches(|c: char| c <= ' ');
    let cleaned: String = stripped
        .chars()
        .filter(|c| *c != '\t' && *c != '\r' && *c != '\n')
        .collect();

    let (scheme, rest) = split_scheme(&cleaned);
    let mut rest = rest.to_string();
    let mut netloc = String::new();

    if let Some(after_slashes) = rest.strip_prefix("//") {
        let after_slashes = after_slashes.to_string();
        let delim = after_slashes
            .find(['/', '?', '#'])
            .unwrap_or(after_slashes.len());
        netloc = after_slashes[..delim].to_string();
        rest = after_slashes[delim..].to_string();
        let has_open = netloc.contains('[');
        let has_close = netloc.contains(']');
        if (has_open && !has_close) || (has_close && !has_open) {
            return Err("Invalid IPv6 URL".to_string());
        }
        if has_open && has_close {
            check_bracketed_netloc(&netloc)?;
        }
    }

    let mut fragment = String::new();
    if let Some(idx) = rest.find('#') {
        fragment = rest[idx + 1..].to_string();
        rest.truncate(idx);
    }
    let mut query = String::new();
    if let Some(idx) = rest.find('?') {
        query = rest[idx + 1..].to_string();
        rest.truncate(idx);
    }
    check_netloc_nfkc(&netloc)?;

    let mut path = rest;
    let mut params = String::new();
    if USES_PARAMS.contains(&scheme.as_str()) && path.contains(';') {
        if let Some(idx) = split_params_index(&path) {
            params = path[idx + 1..].to_string();
            path.truncate(idx);
        }
    }

    Ok(ParsedUrl {
        scheme,
        netloc,
        path,
        params,
        query,
        fragment,
    })
}

fn split_scheme(url: &str) -> (String, &str) {
    if let Some(colon) = url.find(':') {
        if colon > 0 {
            let prefix = &url[..colon];
            let mut chars = prefix.chars();
            let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphabetic());
            let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '+' | '.'));
            if first_ok && rest_ok {
                return (prefix.to_lowercase(), &url[colon + 1..]);
            }
        }
    }
    (String::new(), url)
}

/// `_splitparams`: params start at the first `;` after the last `/`.
fn split_params_index(path: &str) -> Option<usize> {
    match path.rfind('/') {
        Some(last_slash) => path[last_slash..].find(';').map(|i| last_slash + i),
        None => path.find(';'),
    }
}

fn check_bracketed_netloc(netloc: &str) -> std::result::Result<(), String> {
    let hostname_and_port = netloc.rsplit('@').next().unwrap_or(netloc);
    if let Some(open_idx) = hostname_and_port.find('[') {
        if !hostname_and_port[..open_idx].is_empty() {
            return Err("Invalid IPv6 URL".to_string());
        }
        let bracketed = &hostname_and_port[open_idx + 1..];
        let (hostname, port) = match bracketed.find(']') {
            Some(close_idx) => (&bracketed[..close_idx], &bracketed[close_idx + 1..]),
            None => (bracketed, ""),
        };
        if !port.is_empty() && !port.starts_with(':') {
            return Err("Invalid IPv6 URL".to_string());
        }
        check_bracketed_host(hostname)
    } else {
        let hostname = hostname_and_port.split(':').next().unwrap_or("");
        check_bracketed_host(hostname)
    }
}

fn check_bracketed_host(hostname: &str) -> std::result::Result<(), String> {
    if hostname.starts_with('v') || hostname.starts_with('V') {
        if !is_valid_ipvfuture(hostname) {
            return Err("IPvFuture address is invalid".to_string());
        }
        return Ok(());
    }
    if is_python_ipv4(hostname) {
        return Err("An IPv4 address cannot be in brackets".to_string());
    }
    if is_python_ipv6(hostname) {
        return Ok(());
    }
    Err(format!(
        "'{hostname}' does not appear to be an IPv4 or IPv6 address"
    ))
}

/// Matches the regex `\A[vV][a-fA-F0-9]+\..+\z` from `_check_bracketed_host`.
fn is_valid_ipvfuture(hostname: &str) -> bool {
    let mut chars = hostname.chars();
    match chars.next() {
        Some(c) if c == 'v' || c == 'V' => {}
        _ => return false,
    }
    let mut seen_hex = false;
    for c in chars.by_ref() {
        if c == '.' {
            // `.+` after the dot: at least one char, and `.` excludes \n.
            let tail: String = chars.collect();
            return !tail.is_empty() && seen_hex && !tail.contains('\n');
        }
        if !c.is_ascii_hexdigit() {
            return false;
        }
        seen_hex = true;
    }
    false
}

/// `ipaddress.IPv4Address` string form: four decimal octets, no leading
/// zeros unless the octet is exactly "0".
fn is_python_ipv4(hostname: &str) -> bool {
    let mut parts = hostname.split('.');
    let mut count = 0;
    for part in &mut parts {
        count += 1;
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if part.len() > 1 && part.starts_with('0') {
            return false;
        }
        match part.parse::<u32>() {
            Ok(value) if value <= 255 => {}
            _ => return false,
        }
    }
    count == 4
}

fn is_python_ipv6(hostname: &str) -> bool {
    let (addr, zone) = match hostname.find('%') {
        Some(idx) => (&hostname[..idx], Some(&hostname[idx + 1..])),
        None => (hostname, None),
    };
    if let Some(zone) = zone {
        // Python's ipaddress rejects an empty scope and a scope that
        // itself contains a second '%' separator.
        if zone.is_empty() || zone.contains('%') {
            return false;
        }
    }
    addr.parse::<std::net::Ipv6Addr>().is_ok()
}

/// `_checknetloc`: reject non-ASCII netlocs whose NFKC form gains one of
/// the separator characters `/?#@:`.
fn check_netloc_nfkc(netloc: &str) -> std::result::Result<(), String> {
    if netloc.is_empty() || netloc.is_ascii() {
        return Ok(());
    }
    let stripped: String = netloc
        .chars()
        .filter(|c| !matches!(c, '@' | ':' | '#' | '?'))
        .collect();
    if stripped.chars().any(|c| NFKC_SEPARATOR_CHARS.contains(&c)) {
        return Err(format!(
            "netloc '{netloc}' contains invalid characters under NFKC normalization"
        ));
    }
    Ok(())
}

/// `urlunparse` with empty components treated as missing, followed by
/// `_urlunsplit`, as run on the tuple built in `normalize_url`.
fn reconstruct(
    scheme: &str,
    netloc: &str,
    path: &str,
    params: &str,
    query: &str,
    fragment: &str,
) -> String {
    let netloc_opt: Option<&str> = if netloc.is_empty() {
        // Python requires a non-empty scheme here: `if scheme and scheme
        // in uses_netloc`. An empty scheme drops the netloc entirely.
        if !scheme.is_empty()
            && USES_NETLOC.contains(&scheme)
            && (path.is_empty() || path.starts_with('/'))
        {
            Some("")
        } else {
            None
        }
    } else {
        Some(netloc)
    };

    let mut url = path.to_string();
    if !params.is_empty() {
        url.push(';');
        url.push_str(params);
    }
    if let Some(n) = netloc_opt {
        if !url.is_empty() && !url.starts_with('/') {
            url = format!("/{url}");
        }
        url = format!("//{n}{url}");
    } else if url.starts_with("//") {
        url = format!("//{url}");
    }
    if !scheme.is_empty() {
        url = format!("{scheme}:{url}");
    }
    if !query.is_empty() {
        url.push('?');
        url.push_str(query);
    }
    if !fragment.is_empty() {
        url.push('#');
        url.push_str(fragment);
    }
    url
}

fn collapse_slashes(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut last_was_slash = false;
    for c in path.chars() {
        if c == '/' {
            if last_was_slash {
                continue;
            }
            last_was_slash = true;
        } else {
            last_was_slash = false;
        }
        out.push(c);
    }
    out
}

fn hex_value(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// `urllib.parse.unquote` with utf-8/replace semantics: `%XX` bytes are
/// decoded as UTF-8 with invalid sequences replaced by U+FFFD, and
/// malformed `%` sequences are left literal.
fn unquote(s: &str) -> String {
    percent_decode(s.as_bytes(), false)
}

/// `unquote_plus`: `+` becomes a space before percent decoding.
fn unquote_plus(s: &str) -> String {
    percent_decode(s.as_bytes(), true)
}

fn percent_decode(bytes: &[u8], plus_as_space: bool) -> String {
    if !(bytes.contains(&b'%') || (plus_as_space && bytes.contains(&b'+'))) {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                match (hex_value(bytes[i + 1]), hex_value(bytes[i + 2])) {
                    (Some(hi), Some(lo)) => {
                        out.push((hi << 4) | lo);
                        i += 3;
                    }
                    _ => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            b'+' if plus_as_space => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn is_always_safe(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'~')
}

/// `urllib.parse.quote` with the given ASCII `safe` set (only "/" is used).
fn quote(s: &str, safe: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if is_always_safe(b) || safe.as_bytes().contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// `quote_plus` as used by `urlencode`: space becomes `+`.
fn quote_plus(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b == b' ' {
            out.push('+');
        } else if is_always_safe(b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn urlencode(items: &[(String, String)]) -> String {
    items
        .iter()
        .map(|(key, value)| format!("{}={}", quote_plus(key), quote_plus(value)))
        .collect::<Vec<_>>()
        .join("&")
}

/// `parse_qsl` with defaults (`keep_blank_values=False`): empty fields are
/// skipped and pairs whose raw value is empty (including a missing `=`)
/// are dropped. Names and values are `unquote_plus`-decoded.
fn parse_qsl(qs: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if qs.is_empty() {
        return out;
    }
    for field in qs.split('&') {
        if field.is_empty() {
            continue;
        }
        let (name, value) = match field.find('=') {
            Some(idx) => (&field[..idx], &field[idx + 1..]),
            None => (field, ""),
        };
        if !value.is_empty() {
            out.push((unquote_plus(name), unquote_plus(value)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn norm(url: &str) -> String {
        normalize_url(url).expect("normalize_url should succeed")
    }

    fn norm_err(url: &str) -> String {
        normalize_url(url)
            .expect_err("normalize_url should fail")
            .public_message()
    }

    // --- R09: authority and path (tests/utils/test_url_tools.py) ---

    #[test]
    fn empty_url_rejected() {
        assert_eq!(norm_err(""), "Empty URL");
        assert_eq!(norm_err("   "), "Empty URL");
    }

    #[test]
    fn add_protocol_when_missing() {
        assert_eq!(norm("example.com"), "https://example.com/");
        assert_eq!(norm("http://example.com"), "http://example.com/");
    }

    #[test]
    fn hostname_case_and_www() {
        assert_eq!(norm("WWW.EXAMPLE.COM"), "https://example.com/");
        assert_eq!(norm("www.example.com"), "https://example.com/");
        assert_eq!(norm("https://www.EXAMPLE.com"), "https://example.com/");
        assert_eq!(
            norm("https://www.www.example.com/"),
            "https://www.example.com/"
        );
        assert_eq!(norm("https://wwwexample.com/"), "https://wwwexample.com/");
        assert_eq!(norm("HTTP://EXAMPLE.COM/PATH"), "http://example.com/PATH");
    }

    #[test]
    fn default_and_nondefault_ports() {
        assert_eq!(
            norm("http://example.com:80/path"),
            "http://example.com/path"
        );
        assert_eq!(norm("https://example.com:443/"), "https://example.com/");
        assert_eq!(norm("http://example.com:8080/"), "http://example.com:8080/");
        assert_eq!(
            norm("https://example.com:8080/path"),
            "https://example.com:8080/path"
        );
        assert_eq!(norm("http://example.com:443/"), "http://example.com:443/");
        assert_eq!(norm("https://example.com:80/"), "https://example.com:80/");
        // Port compared as a string: leading zero keeps it non-default.
        assert_eq!(norm("http://example.com:080/"), "http://example.com:080/");
        assert_eq!(
            norm("ftp://example.com:21/path"),
            "ftp://example.com:21/path"
        );
    }

    #[test]
    fn host_port_without_scheme_is_a_scheme() {
        // The Python scheme regex matches "example.com:" as a scheme.
        assert_eq!(norm("example.com:8080/path"), "example.com:/8080/path");
    }

    #[test]
    fn path_slashes_and_decoding() {
        assert_eq!(
            norm("example.com/path//to///page"),
            "https://example.com/path/to/page"
        );
        assert_eq!(norm("example.com/path/"), "https://example.com/path/");
        assert_eq!(
            norm("example.com/path%20with%20spaces"),
            "https://example.com/path with spaces"
        );
        assert_eq!(norm("example.com/%41%42"), "https://example.com/AB");
        assert_eq!(norm("example.com/a%2Fb"), "https://example.com/a/b");
        assert_eq!(norm("example.com/%2f"), "https://example.com/");
        assert_eq!(norm("example.com/a%2520b"), "https://example.com/a%20b");
        assert_eq!(norm("example.com/%zz"), "https://example.com/%zz");
        assert_eq!(norm("example.com//"), "https://example.com/");
        assert_eq!(norm("example.com/a/../b"), "https://example.com/a/../b");
    }

    #[test]
    fn userinfo_and_ipv6_netloc_quirks() {
        assert_eq!(
            norm("https://user:pass@example.com/"),
            "https://user:pass@example.com/"
        );
        // Netloc is split at the first colon, so the default https port
        // after userinfo is not recognized as a port.
        assert_eq!(
            norm("https://USER:pass@EXAMPLE.com:443/"),
            "https://user:pass@example.com:443/"
        );
        assert_eq!(norm("http://[::1]/path"), "http://[::1]/path");
        assert_eq!(
            norm("http://[2001:db8::1]:8080/path"),
            "http://[2001:db8::1]:8080/path"
        );
        assert_eq!(norm("https://[::1]:443/"), "https://[::1]:443/");
        assert_eq!(norm("http://[v7.test]/"), "http://[v7.test]/");
    }

    #[test]
    fn path_params_preserved_for_uses_params_schemes() {
        assert_eq!(
            norm("https://example.com/path;params=1"),
            "https://example.com/path;params=1"
        );
        assert_eq!(
            norm("https://example.com/foo;bar/baz;qux"),
            "https://example.com/foo;bar/baz;qux"
        );
        // Empty params are dropped on reconstruction.
        assert_eq!(
            norm("https://example.com/path;"),
            "https://example.com/path"
        );
        // Params are passed through undecoded.
        assert_eq!(
            norm("https://example.com/a;b%20c/d;e%20f"),
            "https://example.com/a;b c/d;e%20f"
        );
    }

    #[test]
    fn invalid_urls_report_python_messages() {
        assert_eq!(
            norm_err("http://[::1/path"),
            "Invalid URL \"http://[::1/path\": Invalid IPv6 URL"
        );
        assert_eq!(
            norm_err("http://[1.2.3.4]/"),
            "Invalid URL \"http://[1.2.3.4]/\": An IPv4 address cannot be in brackets"
        );
        assert_eq!(
            norm_err("http://[gggg]/"),
            "Invalid URL \"http://[gggg]/\": 'gggg' does not appear to be an IPv4 or IPv6 address"
        );
        assert_eq!(
            norm_err("http://[vZZ.test]/"),
            "Invalid URL \"http://[vZZ.test]/\": IPvFuture address is invalid"
        );
    }

    #[test]
    fn unicode_superscript_is_not_a_scheme_digit() {
        // Regression (Sol differential): Python's `\d` is Unicode category
        // Nd only. Superscript two (No) and vulgar fractions (No) do not
        // count, so the string gets the https:// prefix as a host.
        assert_eq!(norm("x\u{b2}:33/"), "https://x\u{b2}:33/");
        assert_eq!(norm("x\u{b2}:33"), "https://x\u{b2}:33/");
        assert_eq!(norm("x\u{bd}:33/"), "https://x\u{bd}:33/");
        // True Nd digits (Arabic-Indic, fullwidth) do count as scheme
        // characters for the regex; urlparse then finds no scheme.
        assert_eq!(norm("x\u{663}:33/"), "/x\u{663}:33/");
        assert_eq!(norm("x\u{ff11}\u{ff12}:33/"), "/x\u{ff11}\u{ff12}:33/");
    }

    #[test]
    fn ipv6_zone_with_second_percent_rejected() {
        // Regression (Sol differential): ipaddress rejects a scope that
        // contains a second '%'.
        assert_eq!(
            norm_err("http://[::1%a%b]/"),
            "Invalid URL \"http://[::1%a%b]/\": '::1%a%b' does not appear to be an IPv4 or IPv6 address"
        );
        assert_eq!(
            norm_err("http://[::1%%]/"),
            "Invalid URL \"http://[::1%%]/\": '::1%%' does not appear to be an IPv4 or IPv6 address"
        );
        assert_eq!(
            norm_err("http://[::1%a%25b]/"),
            "Invalid URL \"http://[::1%a%25b]/\": '::1%a%25b' does not appear to be an IPv4 or IPv6 address"
        );
        // A single zone separator stays valid, raw or percent-encoded.
        assert_eq!(norm("http://[fe80::1%eth0]/"), "http://[fe80::1%eth0]/");
        assert_eq!(norm("http://[fe80::1%25eth0]/"), "http://[fe80::1%25eth0]/");
        // extract_domain surfaces the same rejection (R11).
        let err = extract_domain("http://[::1%a%b]/")
            .expect_err("should fail")
            .public_message();
        assert_eq!(
            err,
            "'::1%a%b' does not appear to be an IPv4 or IPv6 address"
        );
    }

    // --- R10: query and fragment ---

    #[test]
    fn debug_mode_does_not_change_output() {
        // Python records the same result with debug=True; the Rust API
        // has no debug flag because decode failures cannot occur.
        assert_eq!(
            norm("example.com/path?a=1#section"),
            "https://example.com/path?a=1#section"
        );
    }

    #[test]
    fn query_sorted_by_key_stably() {
        assert_eq!(norm("example.com/?b=2&a=1"), "https://example.com/?a=1&b=2");
        assert_eq!(
            norm("example.com/?a=2&b=1&a=1"),
            "https://example.com/?a=2&a=1&b=1"
        );
        assert_eq!(
            norm("example.com/?b=2&A=1&a=0"),
            "https://example.com/?A=1&a=0&b=2"
        );
    }

    #[test]
    fn query_blank_values_dropped() {
        // parse_qsl drops blank values by default despite the explicit
        // empty-value branch in the Python code.
        assert_eq!(norm("example.com/?a=&b=2"), "https://example.com/?b=2");
        assert_eq!(norm("example.com/?a"), "https://example.com/");
        assert_eq!(norm("example.com/?a="), "https://example.com/");
        assert_eq!(norm("example.com/?=value&a=1"), "https://example.com/?a=1");
        assert_eq!(
            norm("example.com/?a=1&&b=2"),
            "https://example.com/?a=1&b=2"
        );
    }

    #[test]
    fn query_encoding_round_trips() {
        assert_eq!(norm("example.com/?a=%20"), "https://example.com/?a=+");
        assert_eq!(
            norm("example.com/?a=hello%20world"),
            "https://example.com/?a=hello+world"
        );
        assert_eq!(
            norm("example.com/?a=hello+world"),
            "https://example.com/?a=hello+world"
        );
        assert_eq!(norm("example.com/?a=%41"), "https://example.com/?a=A");
        assert_eq!(norm("example.com/?a=%zz"), "https://example.com/?a=%25zz");
        assert_eq!(norm("example.com/?a=%2F"), "https://example.com/?a=%2F");
        assert_eq!(norm("example.com/?a=%2520"), "https://example.com/?a=+");
        assert_eq!(norm("example.com/?a=%252F"), "https://example.com/?a=%252F");
        assert_eq!(
            norm("example.com/?a=caf%C3%A9"),
            "https://example.com/?a=caf%C3%A9"
        );
        assert_eq!(norm("example.com/?a%20b=1"), "https://example.com/?a+b=1");
        assert_eq!(
            norm("example.com/?q=a%20b&q=c+d"),
            "https://example.com/?q=a+b&q=c+d"
        );
    }

    #[test]
    fn fragments_top_and_slash_ignored_others_kept() {
        assert_eq!(norm("example.com/#top"), "https://example.com/");
        assert_eq!(norm("example.com/#/"), "https://example.com/");
        assert_eq!(norm("example.com/#"), "https://example.com/");
        assert_eq!(norm("example.com/#section"), "https://example.com/#section");
        assert_eq!(norm("example.com/page#TOP"), "https://example.com/page#TOP");
        assert_eq!(
            norm("example.com/#%73ection"),
            "https://example.com/#%73ection"
        );
        assert_eq!(norm("example.com/#a%20b"), "https://example.com/#a b");
    }

    #[test]
    fn non_netloc_schemes_gain_slash_from_path_normalization() {
        assert_eq!(norm("mailto:foo@example.com"), "mailto:/foo@example.com");
        assert_eq!(norm("http:example.com/path"), "http:///example.com/path");
        assert_eq!(norm("//example.com/path"), "https:///example.com/path");
    }

    // --- R11: lookup helpers ---

    #[test]
    fn unvisited_empty_inputs() {
        let visited: [&str; 0] = [];
        assert!(get_unvisited_urls::<String, &str, _>(&[], &visited).is_empty());
        let all = [("url".to_string(), "data")];
        let none: [&str; 0] = [];
        assert_eq!(get_unvisited_urls(&all, &none), vec![&"data"]);
        assert!(get_unvisited_urls(&all, &["url"]).is_empty());
    }

    #[test]
    fn unvisited_filters_exact_keys_in_input_order() {
        let all = [
            ("http://example1.com".to_string(), 1),
            ("http://example2.com".to_string(), 2),
            ("http://example3.com".to_string(), 3),
        ];
        let visited = ["http://example1.com", "http://example3.com"];
        assert_eq!(get_unvisited_urls(&all, &visited), vec![&2]);

        let visited: [&str; 0] = [];
        assert_eq!(get_unvisited_urls(&all, &visited), vec![&1, &2, &3]);

        // Exact comparison: a different spelling is not visited.
        let visited = ["http://EXAMPLE2.com"];
        assert_eq!(get_unvisited_urls(&all, &visited), vec![&1, &2, &3]);

        let visited = [
            "http://example1.com",
            "http://example2.com",
            "http://example3.com",
        ];
        assert!(get_unvisited_urls(&all, &visited).is_empty());
    }

    #[test]
    fn extract_domain_fixtures() {
        assert_eq!(
            extract_domain("https://example.com").unwrap(),
            "example.com"
        );
        assert_eq!(
            extract_domain("http://subdomain.example.com").unwrap(),
            "subdomain.example.com"
        );
        assert_eq!(
            extract_domain("https://example.com:8080").unwrap(),
            "example.com:8080"
        );
        assert_eq!(
            extract_domain("https://example.com/path").unwrap(),
            "example.com"
        );
        assert_eq!(
            extract_domain("https://example.com/path?param=value").unwrap(),
            "example.com"
        );
        assert_eq!(
            extract_domain("https://example.com#fragment").unwrap(),
            "example.com"
        );
        assert_eq!(
            extract_domain("https://user:pass@example.com").unwrap(),
            "user:pass@example.com"
        );
        assert_eq!(extract_domain("https://").unwrap(), "");
        // No scheme is added, so a bare host has an empty netloc.
        assert_eq!(extract_domain("example.com").unwrap(), "");
        assert_eq!(
            extract_domain("https://EXAMPLE.COM/").unwrap(),
            "EXAMPLE.COM"
        );
        assert_eq!(extract_domain("http://[::1]:8080/x").unwrap(), "[::1]:8080");
    }

    #[test]
    fn extract_domain_invalid_ipv6_message() {
        let err = extract_domain("http://[::1/path")
            .expect_err("should fail")
            .public_message();
        assert_eq!(err, "Invalid IPv6 URL");
    }
}
