//! Per-kernel GPU hardware timestamp profiler (`AMDA_PROFILE=1`).
//!
//! When `AMDA_PROFILE` is unset or not `"1"`, [`gpu_profile_enabled`] reduces to a single
//! `OnceLock<bool>` read with zero allocations, zero lock acquisitions, and no changes to
//! asynchronous `completion_signal = 0` kernel dispatches.
//!
//! When `AMDA_PROFILE=1`:
//! - Each dispatched kernel attaches a pooled HSA signal retired through a small per-context
//!   lazy ring ([`PROFILE_RING_CAP`]) so back-to-back GPU dispatches stay pipelined and hardware
//!   timestamps are never overwritten before readout. Pending entries are drained opportunistically
//!   before acquiring the next signal and waited on during stream/context synchronization, queue
//!   flushes, and context drop.
//! - Hardware durations are read via `amda_hal::DeviceBackend::signal_timestamps_ns`, the exact
//!   same helper used by `cudaEventElapsedTime` (`amda_cuda::cudaEventElapsedTime` ->
//!   `cuEventElapsedTime` -> `Context::event_elapsed_ms` -> `Event::elapsed_ms_with_backend` ->
//!   `DeviceBackend::signal_timestamps_ns`). Linux KFD sysfs `topology/nodes/<n>/properties` does
//!   not expose `wall_clock_freq` / `timestamp_freq_hz`, so the KFD backend
//!   (`crates/amda-hal/src/kfd.rs`) reads `HsaSignalStruct::{start_ts, end_ts}` via
//!   `read_volatile` and scales ticks with `saturating_mul(10)` (100 MHz GPU wall clock = 10 ns/tick).
//! - Backends that do not populate signal timestamps (e.g. `MockBackend` packets without recorded
//!   timestamps) safely record `0` ns without panicking.
//!
//! Optional environment variables:
//! - `AMDA_PROFILE_OUT=<path>`: write aggregated stats on exit (`.csv` for CSV, otherwise JSON).
//! - `AMDA_PROFILE_EVERY=<N>`: print the sorted top-30 table to `stderr` every `N` recorded launches.

use crate::trace::json_escape;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Default number of rows shown in the summary table printed to `stderr`.
pub const PROFILE_TOP_N: usize = 30;

/// Maximum number of in-flight HSA profiling signals retained per context before waiting on the
/// oldest pending entry.
pub const PROFILE_RING_CAP: usize = 64;

static GPU_PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();
static GPU_PROFILE_EVERY: OnceLock<Option<u64>> = OnceLock::new();
static GPU_PROFILE_OUT: OnceLock<Option<PathBuf>> = OnceLock::new();
static GPU_PROFILER: OnceLock<Mutex<GpuProfilerState>> = OnceLock::new();
static ATEXIT_REGISTERED: OnceLock<()> = OnceLock::new();

/// Parses the `AMDA_PROFILE` environment flag (`"1"` enables profiling; anything else disables).
pub fn parse_profile_flag(raw: &str) -> bool {
    raw == "1"
}

/// Parses `AMDA_PROFILE_EVERY=<N>` into a positive reporting interval.
pub fn parse_profile_every(raw: &str) -> Option<u64> {
    raw.trim().parse::<u64>().ok().filter(|&n| n > 0)
}

/// Returns `true` when `AMDA_PROFILE=1` is set in the process environment.
///
/// Backed by a single `OnceLock<bool>` check for zero overhead on the hot dispatch path when off.
#[inline]
pub fn gpu_profile_enabled() -> bool {
    *GPU_PROFILE_ENABLED.get_or_init(|| {
        let enabled = std::env::var("AMDA_PROFILE")
            .ok()
            .is_some_and(|v| parse_profile_flag(&v));
        if enabled {
            register_atexit_once();
        }
        enabled
    })
}

fn gpu_profile_every() -> Option<u64> {
    *GPU_PROFILE_EVERY.get_or_init(|| {
        std::env::var("AMDA_PROFILE_EVERY")
            .ok()
            .and_then(|v| parse_profile_every(&v))
    })
}

fn gpu_profile_out_path() -> Option<&'static Path> {
    GPU_PROFILE_OUT
        .get_or_init(|| {
            std::env::var_os("AMDA_PROFILE_OUT")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_deref()
}

fn global_profiler() -> &'static Mutex<GpuProfilerState> {
    GPU_PROFILER.get_or_init(|| {
        register_atexit_once();
        Mutex::new(GpuProfilerState::default())
    })
}

#[cfg(unix)]
fn register_atexit_once() {
    extern "C" {
        fn atexit(func: extern "C" fn()) -> core::ffi::c_int;
    }
    ATEXIT_REGISTERED.get_or_init(|| {
        extern "C" fn dump_on_exit() {
            let _ = std::panic::catch_unwind(flush_gpu_profile_on_exit);
        }
        // SAFETY: `dump_on_exit` is a plain `extern "C" fn()` with static lifetime, does not
        // unwind, and only accesses `OnceLock`-backed globals safely.
        unsafe {
            let _ = atexit(dump_on_exit);
        }
    });
}

#[cfg(not(unix))]
fn register_atexit_once() {
    ATEXIT_REGISTERED.get_or_init(|| {});
}

/// Aggregation key combining kernel identity (including interception replacement) and launch shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProfileKey {
    /// Effective kernel symbol launched on GPU (e.g. `amda_ggml_mmvq_*` or CUDA symbol name).
    pub name: String,
    /// Original CUDA symbol name when replaced by an AMDA native interception, else `None`.
    pub orig_name: Option<String>,
    /// CUDA grid dimensions in blocks `[x, y, z]`.
    pub grid: [u32; 3],
    /// CUDA block dimensions in threads `[x, y, z]`.
    pub block: [u32; 3],
    /// Effective dynamic + static LDS/shared memory size in bytes.
    pub lds_bytes: u32,
}

impl ProfileKey {
    /// Builds a [`ProfileKey`] from launch metadata.
    pub fn new(
        name: &str,
        orig_name: Option<&str>,
        grid: [u32; 3],
        block: [u32; 3],
        lds_bytes: u32,
    ) -> Self {
        Self {
            name: name.to_owned(),
            orig_name: orig_name.filter(|s| !s.is_empty() && *s != name).map(str::to_owned),
            grid,
            block,
            lds_bytes,
        }
    }

    /// Formats the kernel display label, including original CUDA symbol when intercepted.
    pub fn display_name(&self) -> String {
        match &self.orig_name {
            Some(orig) => format!("{} (from {})", self.name, orig),
            None => self.name.clone(),
        }
    }
}

/// Aggregated GPU hardware timing statistics for a single [`ProfileKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelProfileStats {
    pub launches: u64,
    pub total_ns: u128,
    pub min_ns: u64,
    pub max_ns: u64,
    pub hw_timed_launches: u64,
}

impl KernelProfileStats {
    fn new(dur_ns: u64, hw_timed: bool) -> Self {
        Self {
            launches: 1,
            total_ns: u128::from(dur_ns),
            min_ns: dur_ns,
            max_ns: dur_ns,
            hw_timed_launches: u64::from(hw_timed),
        }
    }

    fn update(&mut self, dur_ns: u64, hw_timed: bool) {
        self.launches = self.launches.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(u128::from(dur_ns));
        self.min_ns = self.min_ns.min(dur_ns);
        self.max_ns = self.max_ns.max(dur_ns);
        if hw_timed {
            self.hw_timed_launches = self.hw_timed_launches.saturating_add(1);
        }
    }

    /// Total accumulated GPU time in microseconds.
    pub fn total_us(&self) -> f64 {
        self.total_ns as f64 / 1_000.0
    }

    /// Total accumulated GPU time in milliseconds.
    pub fn total_ms(&self) -> f64 {
        self.total_ns as f64 / 1_000_000.0
    }

    /// Average GPU duration per launch in microseconds.
    pub fn avg_us(&self) -> f64 {
        if self.launches == 0 {
            0.0
        } else {
            self.total_us() / self.launches as f64
        }
    }

    /// Minimum observed GPU duration in microseconds.
    pub fn min_us(&self) -> f64 {
        self.min_ns as f64 / 1_000.0
    }

    /// Maximum observed GPU duration in microseconds.
    pub fn max_us(&self) -> f64 {
        self.max_ns as f64 / 1_000.0
    }
}

/// Sorted summary row produced from [`GpuProfilerState`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileRow {
    pub key: ProfileKey,
    pub stats: KernelProfileStats,
    pub share_pct: f64,
}

/// In-memory aggregator for per-kernel GPU timestamp samples.
#[derive(Debug, Default)]
pub struct GpuProfilerState {
    entries: HashMap<ProfileKey, KernelProfileStats>,
    total_launches: u64,
    total_ns: u128,
}

impl GpuProfilerState {
    /// Creates an empty profiler state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a single kernel launch sample (`dur_ns` from `end_ts.saturating_sub(start_ts)`).
    /// Returns the cumulative launch count after recording.
    pub fn record(&mut self, key: ProfileKey, dur_ns: u64, hw_timed: bool) -> u64 {
        self.total_launches = self.total_launches.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(u128::from(dur_ns));
        match self.entries.get_mut(&key) {
            Some(stats) => stats.update(dur_ns, hw_timed),
            None => {
                self.entries
                    .insert(key, KernelProfileStats::new(dur_ns, hw_timed));
            }
        }
        self.total_launches
    }

    /// Total number of recorded kernel launches across all signatures.
    pub fn total_launches(&self) -> u64 {
        self.total_launches
    }

    /// Grand total accumulated GPU time in milliseconds.
    pub fn total_ms(&self) -> f64 {
        self.total_ns as f64 / 1_000_000.0
    }

    /// Returns all entries sorted by descending total GPU time (tie-broken by launch count desc,
    /// then display name asc for deterministic output).
    pub fn sorted_rows(&self) -> Vec<ProfileRow> {
        let denom = self.total_ns as f64;
        let mut rows: Vec<ProfileRow> = self
            .entries
            .iter()
            .map(|(key, &stats)| {
                let share_pct = if denom > 0.0 {
                    (stats.total_ns as f64 / denom) * 100.0
                } else {
                    0.0
                };
                ProfileRow {
                    key: key.clone(),
                    stats,
                    share_pct,
                }
            })
            .collect();
        rows.sort_by(|a, b| {
            b.stats
                .total_ns
                .cmp(&a.stats.total_ns)
                .then_with(|| b.stats.launches.cmp(&a.stats.launches))
                .then_with(|| a.key.name.cmp(&b.key.name))
                .then_with(|| a.key.orig_name.cmp(&b.key.orig_name))
                .then_with(|| a.key.grid.cmp(&b.key.grid))
                .then_with(|| a.key.block.cmp(&b.key.block))
                .then_with(|| a.key.lds_bytes.cmp(&b.key.lds_bytes))
        });
        rows
    }

    /// Formats a sorted human-readable summary table showing the top `top_n` kernels.
    pub fn format_table(&self, top_n: usize) -> String {
        let rows = self.sorted_rows();
        let shown = rows.len().min(top_n);
        let mut out = String::with_capacity(shown * 128 + 256);
        let _ = writeln!(
            out,
            "[amda:profile] GPU kernel summary (top {shown}/{} signatures, {} total launches, {:.3} ms total):",
            rows.len(),
            self.total_launches,
            self.total_ms(),
        );
        let _ = writeln!(
            out,
            "{:>4}  {:>10}  {:>6}  {:>7}  {:>10}  {:>10}  {:>10}  {:>13}  {:>13}  {:>8}  Kernel",
            "#", "Total ms", "%", "Calls", "Avg us", "Min us", "Max us", "Grid", "Block", "LDS"
        );
        let _ = writeln!(out, "{}", "-".repeat(124));
        let mut any_missing_hw = false;
        for (idx, row) in rows.iter().take(shown).enumerate() {
            if row.stats.hw_timed_launches < row.stats.launches {
                any_missing_hw = true;
            }
            let grid_s = format_dim(row.key.grid);
            let block_s = format_dim(row.key.block);
            let lds_s = format!("{}B", row.key.lds_bytes);
            let _ = writeln!(
                out,
                "{:>4}  {:>10.3}  {:>5.1}%  {:>7}  {:>10.2}  {:>10.2}  {:>10.2}  {:>13}  {:>13}  {:>8}  {}",
                idx + 1,
                row.stats.total_ms(),
                row.share_pct,
                row.stats.launches,
                row.stats.avg_us(),
                row.stats.min_us(),
                row.stats.max_us(),
                grid_s,
                block_s,
                lds_s,
                row.key.display_name(),
            );
        }
        let _ = writeln!(out, "{}", "-".repeat(124));
        let _ = writeln!(
            out,
            "Grand total: {:.3} ms across {} launches ({} distinct signatures)",
            self.total_ms(),
            self.total_launches,
            rows.len(),
        );
        if rows.len() > shown {
            let hidden_ns: u128 = rows[shown..].iter().map(|r| r.stats.total_ns).sum();
            let hidden_ms = hidden_ns as f64 / 1_000_000.0;
            let hidden_pct = if self.total_ns > 0 {
                (hidden_ns as f64 / self.total_ns as f64) * 100.0
            } else {
                0.0
            };
            let _ = writeln!(
                out,
                "... {} additional signatures omitted ({:.3} ms, {:.1}%)",
                rows.len() - shown,
                hidden_ms,
                hidden_pct,
            );
        }
        if any_missing_hw {
            let _ = writeln!(
                out,
                "Note: one or more launches lacked hardware signal timestamps and were recorded as 0.00 us."
            );
        }
        out
    }

    /// Formats all recorded entries as JSON.
    pub fn format_json(&self) -> String {
        let rows = self.sorted_rows();
        let mut out = String::with_capacity(rows.len() * 200 + 128);
        let _ = writeln!(out, "{{");
        let _ = writeln!(out, "  \"total_ms\": {:.6},", self.total_ms());
        let _ = writeln!(out, "  \"total_launches\": {},", self.total_launches);
        let _ = writeln!(out, "  \"kernels\": [");
        for (idx, row) in rows.iter().enumerate() {
            let comma = if idx + 1 < rows.len() { "," } else { "" };
            let orig_json = match &row.key.orig_name {
                Some(o) => format!("\"{}\"", json_escape(o)),
                None => "null".to_owned(),
            };
            let _ = writeln!(
                out,
                "    {{\"name\":\"{}\",\"orig_name\":{},\"launches\":{},\"hw_timed_launches\":{},\"total_us\":{:.3},\"avg_us\":{:.3},\"min_us\":{:.3},\"max_us\":{:.3},\"share_pct\":{:.3},\"grid\":[{},{},{}],\"block\":[{},{},{}],\"lds_bytes\":{}}}{}",
                json_escape(&row.key.name),
                orig_json,
                row.stats.launches,
                row.stats.hw_timed_launches,
                row.stats.total_us(),
                row.stats.avg_us(),
                row.stats.min_us(),
                row.stats.max_us(),
                row.share_pct,
                row.key.grid[0],
                row.key.grid[1],
                row.key.grid[2],
                row.key.block[0],
                row.key.block[1],
                row.key.block[2],
                row.key.lds_bytes,
                comma,
            );
        }
        let _ = writeln!(out, "  ]");
        let _ = writeln!(out, "}}");
        out
    }

    /// Formats all recorded entries as RFC-4180 CSV.
    pub fn format_csv(&self) -> String {
        let rows = self.sorted_rows();
        let mut out = String::with_capacity(rows.len() * 120 + 128);
        out.push_str(
            "name,orig_name,launches,hw_timed_launches,total_us,avg_us,min_us,max_us,share_pct,grid,block,lds_bytes\n",
        );
        for row in &rows {
            let _ = writeln!(
                out,
                "{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{}",
                csv_escape(&row.key.name),
                csv_escape(row.key.orig_name.as_deref().unwrap_or("")),
                row.stats.launches,
                row.stats.hw_timed_launches,
                row.stats.total_us(),
                row.stats.avg_us(),
                row.stats.min_us(),
                row.stats.max_us(),
                row.share_pct,
                format_dim(row.key.grid),
                format_dim(row.key.block),
                row.key.lds_bytes,
            );
        }
        out
    }
}

fn format_dim(d: [u32; 3]) -> String {
    format!("{}x{}x{}", d[0], d[1], d[2])
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

fn write_output_file(path: &Path, state: &GpuProfilerState) -> std::io::Result<()> {
    let is_csv = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("csv"));
    let content = if is_csv {
        state.format_csv()
    } else {
        state.format_json()
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, content)
}

/// Records a kernel hardware timing sample into the process-wide profiler state, printing an
/// incremental table to `stderr` when `AMDA_PROFILE_EVERY=<N>` triggers.
pub fn record_kernel_profile_sample(key: ProfileKey, dur_ns: u64, hw_timed: bool) {
    let interval = gpu_profile_every();
    let periodic_table = {
        let Ok(mut state) = global_profiler().lock() else {
            return;
        };
        let total = state.record(key, dur_ns, hw_timed);
        if interval.is_some_and(|n| total.is_multiple_of(n)) {
            Some(state.format_table(PROFILE_TOP_N))
        } else {
            None
        }
    };
    if let Some(table) = periodic_table {
        write_stderr_best_effort(&table);
    }
}

/// Returns a sorted snapshot of the process-wide GPU profiler state.
pub fn gpu_profile_snapshot() -> Vec<ProfileRow> {
    GPU_PROFILER
        .get()
        .and_then(|m| m.lock().ok())
        .map(|s| s.sorted_rows())
        .unwrap_or_default()
}

fn write_stderr_best_effort(text: &str) {
    use std::io::Write;
    let _ = std::io::stderr().write_all(text.as_bytes());
}

fn flush_gpu_profile_on_exit() {
    let Some(lock) = GPU_PROFILER.get() else {
        return;
    };
    let Ok(state) = lock.lock() else {
        return;
    };
    if state.total_launches() == 0 {
        return;
    }
    let table = state.format_table(PROFILE_TOP_N);
    write_stderr_best_effort(&table);
    if let Some(path) = gpu_profile_out_path() {
        if let Err(e) = write_output_file(path, &state) {
            let msg = format!(
                "[amda:profile] warning: failed to write {}: {e}\n",
                path.display()
            );
            write_stderr_best_effort(&msg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_profile_flag_requires_exact_one() {
        assert!(parse_profile_flag("1"));
        assert!(!parse_profile_flag(""));
        assert!(!parse_profile_flag("0"));
        assert!(!parse_profile_flag("true"));
        assert!(!parse_profile_flag("2"));
        assert!(!parse_profile_flag(" 1"));
    }

    #[test]
    fn parse_profile_every_rejects_zero_and_invalid() {
        assert_eq!(parse_profile_every("100"), Some(100));
        assert_eq!(parse_profile_every(" 42 "), Some(42));
        assert_eq!(parse_profile_every("0"), None);
        assert_eq!(parse_profile_every("-5"), None);
        assert_eq!(parse_profile_every("abc"), None);
    }

    #[test]
    fn aggregator_sorts_by_total_time_and_tracks_min_max_avg() {
        let mut st = GpuProfilerState::new();
        let mmvq = ProfileKey::new(
            "amda_ggml_mmvq_w64_q4_k",
            Some("mul_mat_vec_q"),
            [128, 1, 1],
            [64, 1, 1],
            0,
        );
        let elem = ProfileKey::new("vec_add", None, [64, 1, 1], [256, 1, 1], 1024);

        st.record(elem.clone(), 5_000, true);
        st.record(elem.clone(), 15_000, true);
        st.record(mmvq.clone(), 50_000, true);
        st.record(mmvq.clone(), 10_000, true);
        st.record(mmvq.clone(), 30_000, true);

        assert_eq!(st.total_launches(), 5);
        let rows = st.sorted_rows();
        assert_eq!(rows.len(), 2);

        // Highest total time comes first (`mmvq` = 90 us / 110 us).
        assert_eq!(rows[0].key, mmvq);
        assert_eq!(rows[0].stats.launches, 3);
        assert_eq!(rows[0].stats.total_ns, 90_000);
        assert_eq!(rows[0].stats.min_ns, 10_000);
        assert_eq!(rows[0].stats.max_ns, 50_000);
        assert!((rows[0].stats.avg_us() - 30.0).abs() < 1e-6);
        assert!((rows[0].share_pct - (90.0 / 110.0) * 100.0).abs() < 1e-6);

        assert_eq!(rows[1].key, elem);
        assert_eq!(rows[1].stats.launches, 2);
        assert_eq!(rows[1].stats.total_ns, 20_000);
        assert_eq!(rows[1].stats.min_ns, 5_000);
        assert_eq!(rows[1].stats.max_ns, 15_000);
        assert!((rows[1].stats.avg_us() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn format_table_truncates_to_top_n_and_shows_grand_total() {
        let mut st = GpuProfilerState::new();
        for i in 1..=35u64 {
            let key = ProfileKey::new(
                &format!("kernel_{i:02}"),
                (i == 35).then_some("orig_cuda_sym"),
                [i as u32, 1, 1],
                [64, 1, 1],
                (i as u32) * 16,
            );
            st.record(key, i * 1_000, true);
        }

        let table = st.format_table(PROFILE_TOP_N);
        assert!(table.contains("top 30/35 signatures"));
        assert!(table.contains("kernel_35 (from orig_cuda_sym)"));
        assert!(!table.contains("kernel_01 "));
        assert!(table.contains("Grand total:"));
        assert!(table.contains("5 additional signatures omitted"));
        assert!(table.contains("35 launches"));
    }

    #[test]
    fn format_table_notes_missing_hw_timestamps_and_formats_json_csv() {
        let mut st = GpuProfilerState::new();
        let key = ProfileKey::new("amda_asm_gemm_128x128_f16", Some("gemm,ex"), [8, 8, 1], [256, 1, 1], 32768);
        st.record(key, 0, false);

        let table = st.format_table(PROFILE_TOP_N);
        assert!(table.contains("lacked hardware signal timestamps"));
        assert!(table.contains("32768B"));

        let json = st.format_json();
        assert!(json.contains("\"name\":\"amda_asm_gemm_128x128_f16\""));
        assert!(json.contains("\"orig_name\":\"gemm,ex\""));
        assert!(json.contains("\"lds_bytes\":32768"));

        let csv = st.format_csv();
        assert!(csv.starts_with("name,orig_name,launches,"));
        assert!(csv.contains("amda_asm_gemm_128x128_f16,\"gemm,ex\",1,0,0.000"));
    }

    #[test]
    fn profile_key_omits_orig_name_when_identical() {
        let key = ProfileKey::new("vec_add", Some("vec_add"), [1, 1, 1], [64, 1, 1], 0);
        assert_eq!(key.orig_name, None);
        assert_eq!(key.display_name(), "vec_add");
    }
}
