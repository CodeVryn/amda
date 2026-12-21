//! Structured runtime & ABI trace mode (`AMDA_TRACE=1|true`) and real-time GPU profiler
//! event stream (`AMDA_PROFILE_LOG=<file.jsonl>`) powering `amda profile`.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static TRACE_ENABLED: OnceLock<bool> = OnceLock::new();
static PROFILE_START: OnceLock<Instant> = OnceLock::new();
static PROFILE_FILE: OnceLock<Option<Mutex<File>>> = OnceLock::new();

/// Single profiled GPU kernel, memory transfer, or module load event.
#[derive(Debug, Clone)]
pub struct ProfileEvent {
    pub name: String,
    pub category: String,
    pub device: usize,
    pub start_us: f64,
    pub dur_us: f64,
    pub hw_timed: bool,
    pub details: String,
}

/// Parses an environment flag string (`"1"` or `"true"`, case-insensitive).
pub fn parse_trace_flag(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true")
}

/// Returns `true` when `AMDA_TRACE` is enabled (`1` or `true`).
pub fn trace_enabled() -> bool {
    *TRACE_ENABLED.get_or_init(|| {
        std::env::var("AMDA_TRACE")
            .ok()
            .map(|v| parse_trace_flag(&v))
            .unwrap_or(false)
    })
}

fn profile_sink() -> Option<&'static Mutex<File>> {
    PROFILE_FILE
        .get_or_init(|| {
            let path = std::env::var_os("AMDA_PROFILE_LOG").filter(|v| !v.is_empty())?;
            let _ = PROFILE_START.get_or_init(Instant::now);
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()?;
            Some(Mutex::new(file))
        })
        .as_ref()
}

/// Returns `true` when `AMDA_PROFILE_LOG` is active in this process.
pub fn profile_enabled() -> bool {
    profile_sink().is_some()
}

/// Monotonic microseconds elapsed since profiler initialization in this process.
pub fn profile_now_us() -> f64 {
    let base = PROFILE_START.get_or_init(Instant::now);
    base.elapsed().as_nanos() as f64 / 1_000.0
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Appends a real-time JSONL profiler record to `AMDA_PROFILE_LOG` when active.
pub fn record_profile_event(
    category: &str,
    name: &str,
    device: usize,
    start_us: f64,
    dur_us: f64,
    hw_timed: bool,
    details: &str,
) {
    let Some(sink) = profile_sink() else {
        return;
    };
    let line = format!(
        "{{\"cat\":\"{}\",\"name\":\"{}\",\"dev\":{},\"ts\":{:.3},\"dur\":{:.3},\"hw\":{},\"args\":\"{}\"}}\n",
        json_escape(category),
        json_escape(name),
        device,
        start_us.max(0.0),
        dur_us.max(0.001),
        if hw_timed { 1 } else { 0 },
        json_escape(details),
    );
    if let Ok(mut f) = sink.lock() {
        let _ = f.write_all(line.as_bytes());
        let _ = f.flush();
    }
}

fn extract_json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let start = line.find(&pat)? + pat.len();
    let rest = &line[start..];
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    other => out.push(other),
                }
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn extract_json_num(line: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let start = line.find(&pat)? + pat.len();
    let rest = &line[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '.' && c != '-' && c != 'e' && c != 'E' && c != '+')
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Parses a JSONL log written by [`record_profile_event`].
pub fn load_profile_events_jsonl(path: &Path) -> std::io::Result<Vec<ProfileEvent>> {
    let raw = std::fs::read_to_string(path)?;
    let mut events = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(name) = extract_json_str(trimmed, "name") else {
            continue;
        };
        let category = extract_json_str(trimmed, "cat").unwrap_or_else(|| "gpu".to_owned());
        let device = extract_json_num(trimmed, "dev").unwrap_or(0.0) as usize;
        let start_us = extract_json_num(trimmed, "ts").unwrap_or(0.0);
        let dur_us = extract_json_num(trimmed, "dur").unwrap_or(0.0);
        let hw_timed = extract_json_num(trimmed, "hw").unwrap_or(0.0) >= 0.5;
        let details = extract_json_str(trimmed, "args").unwrap_or_default();
        events.push(ProfileEvent {
            name,
            category,
            device,
            start_us,
            dur_us,
            hw_timed,
            details,
        });
    }
    Ok(events)
}

/// Exports `events` into standard Chrome Trace Event Format (`chrome://tracing` / Perfetto UI).
pub fn export_chrome_trace_json(events: &[ProfileEvent]) -> String {
    use core::fmt::Write as _;
    let mut out = String::with_capacity(events.len() * 160 + 64);
    out.push_str("{\n  \"displayTimeUnit\": \"ms\",\n  \"traceEvents\": [\n");
    for (idx, ev) in events.iter().enumerate() {
        if idx > 0 {
            out.push_str(",\n");
        }
        let _ = write!(
            out,
            "    {{\"ph\":\"X\",\"name\":\"{}\",\"cat\":\"{}\",\"pid\":1,\"tid\":{},\"ts\":{:.3},\"dur\":{:.3},\"args\":{{\"hw_timed\":{},\"detail\":\"{}\"}}}}",
            json_escape(&ev.name),
            json_escape(&ev.category),
            ev.device,
            ev.start_us,
            ev.dur_us,
            ev.hw_timed,
            json_escape(&ev.details),
        );
    }
    out.push_str("\n  ]\n}\n");
    out
}

/// Emits a structured diagnostic line to `stderr` when `AMDA_TRACE` is enabled.
pub fn trace_log(category: &str, msg: &str) {
    if trace_enabled() {
        eprintln!("[amda:trace][{category}] {msg}");
    }
}

/// Formats a compact hexadecimal preview of the first up to `max_bytes` bytes.
pub fn format_hex_preview(bytes: &[u8], max_bytes: usize) -> String {
    let take = bytes.len().min(max_bytes);
    let mut s = String::with_capacity(take * 2 + 4);
    for &b in &bytes[..take] {
        use core::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    if bytes.len() > take {
        s.push_str("..");
    }
    s
}
