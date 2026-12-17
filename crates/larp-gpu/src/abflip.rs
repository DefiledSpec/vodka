//! `VODKA_AB=<switch>` with `VODKA_AB_FLIP=<seconds>` (default 20): one
//! drive compares a switch off (A) and on (B) on the same streets. The
//! switch's behaviour follows one global phase, flipped at the frame
//! meter's five-second report boundary every `round(FLIP / 5)` windows, so
//! every report window is all A or all B. What the switch needs from the
//! start (`restore_late`'s wait hooks) is installed whenever `VODKA_AB`
//! names it; only the behaviour flips.
//!
//! Switches: `restore_late` (`VODKA_RECORD_RESTORE_LATE`, `crate::lateprio`),
//! `owner_boost` (`VODKA_THIN_OWNER_BOOST`, `crate::list::thin`),
//! `stage_cache_off` (the promoted-stage cache off, `crate::draw`) and
//! `no_raise` (no render-phase or subrender priority raise), `pacer`
//! (`crate::pacer`, a present pacer without frame generation). A `+`-joined
//! list (`stage_cache_off+no_raise`) flips together.
//!
//! Lines of a report window carry ` ab=A` / ` ab=B` ([`tag`]); each flip
//! says `ab flip: now B (restore_late) window=N`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Switch {
    RestoreLate,
    OwnerBoost,
    StageCacheOff,
    NoRaise,
    Pacer,
}

impl Switch {
    const ALL: [Switch; 5] = [Self::RestoreLate, Self::OwnerBoost, Self::StageCacheOff, Self::NoRaise, Self::Pacer];

    fn bit(self) -> u8 {
        1 << self as u8
    }

    fn label(self) -> &'static str {
        match self {
            Self::RestoreLate => "restore_late",
            Self::OwnerBoost => "owner_boost",
            Self::StageCacheOff => "stage_cache_off",
            Self::NoRaise => "no_raise",
            Self::Pacer => "pacer",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        match name {
            "restore_late" | "restore-late" | "record_restore_late" => Some(Self::RestoreLate),
            "owner_boost" | "owner-boost" | "thin_owner_boost" => Some(Self::OwnerBoost),
            "stage_cache_off" | "stage-cache-off" => Some(Self::StageCacheOff),
            "no_raise" | "no-raise" => Some(Self::NoRaise),
            "pacer" => Some(Self::Pacer),
            _ => None,
        }
    }
}

struct Config {
    /// [`Switch::bit`]s of the switches named.
    mask: u8,
    label: String,
    /// Report windows per phase.
    every: u64,
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let asked = std::env::var("VODKA_AB").ok()?.trim().to_ascii_lowercase();
            if matches!(asked.as_str(), "" | "0" | "off") {
                return None;
            }
            let mut mask = 0u8;
            for name in asked.split('+').map(str::trim) {
                let Some(switch) = Switch::parse(name) else {
                    tracing::warn!(
                        "ab: VODKA_AB={asked:?}: {name:?} names no switch (restore_late, owner_boost,                          stage_cache_off, no_raise, pacer); no A/B"
                    );
                    return None;
                };
                mask |= switch.bit();
            }
            let label = Switch::ALL
                .iter()
                .filter(|s| mask & s.bit() != 0)
                .map(|s| s.label())
                .collect::<Vec<_>>()
                .join("+");
            let flip = std::env::var("VODKA_AB_FLIP")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(20.0);
            let every = ((flip / 5.0).round() as u64).max(1);
            tracing::info!(
                "ab: VODKA_AB={label} flips every {every} report windows (~{} s), starting at A (off)",
                every * 5
            );
            Some(Config { mask, label, every })
        })
        .as_ref()
}

/// The phase: false = A (switch off), true = B (on).
static PHASE_B: AtomicBool = AtomicBool::new(false);
/// Report windows ended so far.
static WINDOW: AtomicU64 = AtomicU64::new(0);
/// The last ended window's number and phase (`n << 1 | b`), for lines
/// reported off the frame meter's thread (`crate::gpuprofile`).
static ENDED: AtomicU64 = AtomicU64::new(0);

/// Whether `VODKA_AB` names `switch` (its start-up parts are installed).
pub fn names(switch: Switch) -> bool {
    config().is_some_and(|c| c.mask & switch.bit() != 0)
}

/// Flips so far: a cache kept while its switch was on can tell it was off
/// in between.
pub fn flips() -> u64 {
    FLIPS.load(Relaxed)
}

static FLIPS: AtomicU64 = AtomicU64::new(0);

/// Lines kept outside this crate, said at each window's end (before the
/// flip, so [`tag`] is that window's), with the window's frames.
static WINDOW_LINES: std::sync::Mutex<Vec<fn(f64)>> = std::sync::Mutex::new(Vec::new());

/// Says `line` at each report window's end under A/B.
pub fn on_window(line: fn(f64)) {
    WINDOW_LINES.lock().unwrap_or_else(|e| e.into_inner()).push(line);
}

/// Whether `VODKA_AB` names `switch` and the phase is B now.
#[inline]
pub fn on(switch: Switch) -> bool {
    PHASE_B.load(Relaxed) && names(switch)
}

/// Whether an A/B runs.
pub fn active() -> bool {
    config().is_some()
}

/// ` ab=A` / ` ab=B` for the current window's lines; empty without A/B.
pub fn tag() -> &'static str {
    if !active() {
        ""
    } else if PHASE_B.load(Relaxed) {
        " ab=B"
    } else {
        " ab=A"
    }
}

/// The last ended window and its tag, once one has ended.
pub(crate) fn ended() -> Option<(u64, &'static str)> {
    let e = ENDED.load(Relaxed);
    (e != 0).then(|| (e >> 1, if e & 1 != 0 { " ab=B" } else { " ab=A" }))
}

/// Under A/B, whether a line with its own about-five-second count is due
/// now: at the report boundary only ([`set_reporting`]). Without, `secs`
/// past `own`.
pub(crate) fn due(secs: f64, own: f64) -> bool {
    if active() { REPORTING.load(Relaxed) } else { secs >= own }
}

static REPORTING: AtomicBool = AtomicBool::new(false);

/// The frame meter's second: whether this second ends a report window.
pub(crate) fn set_reporting(now: bool) {
    REPORTING.store(now, Relaxed);
}

/// Frames, seconds and draws of the current window.
static SECOND_FRAMES: AtomicU64 = AtomicU64::new(0);
static SECOND_US: AtomicU64 = AtomicU64::new(0);
static SECOND_DRAWS: AtomicU64 = AtomicU64::new(0);

/// The frame meter's second, counted into the window.
pub(crate) fn second(frames: u32, secs: f64, draws: u64) {
    if !active() {
        return;
    }
    SECOND_FRAMES.fetch_add(u64::from(frames), Relaxed);
    SECOND_US.fetch_add((secs * 1e6) as u64, Relaxed);
    SECOND_DRAWS.fetch_add(draws, Relaxed);
}

/// A report window ended (after its lines): its `ab window:` line, then the
/// phase flips where due.
pub(crate) fn boundary() {
    let Some(c) = config() else { return };
    let b = PHASE_B.load(Relaxed);
    let n = WINDOW.fetch_add(1, Relaxed) + 1;
    ENDED.store(n << 1 | u64::from(b), Relaxed);
    let frames = SECOND_FRAMES.swap(0, Relaxed);
    let us = SECOND_US.swap(0, Relaxed);
    let draws = SECOND_DRAWS.swap(0, Relaxed);
    let secs = us as f64 / 1e6;
    let fps = if secs > 0.0 { frames as f64 / secs } else { 0.0 };
    let ms = if frames > 0 { us as f64 / 1e3 / frames as f64 } else { 0.0 };
    let dpf = if frames > 0 { draws as f64 / frames as f64 } else { 0.0 };
    let (holds, held_ms) = crate::pacer::take();
    let pacer = if c.mask & Switch::Pacer.bit() != 0 {
        format!(
            " | pacer holds={holds} held_ms_per_frame={:.2} change_median_ms={:.1}",
            if frames > 0 { held_ms / frames as f64 } else { 0.0 },
            crate::host::change_median_us() as f64 / 1e3,
        )
    } else {
        String::new()
    };
    tracing::info!(
        "ab window: {n} ({}) secs={secs:.1} frames={frames} {fps:.1} fps {ms:.1} ms/frame {dpf:.0} draws/frame{pacer} ab={}",
        c.label,
        if b { "B" } else { "A" },
    );
    let lines = WINDOW_LINES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for line in lines {
        line(frames as f64);
    }
    if n % c.every != 0 {
        return;
    }
    let now_b = !b;
    PHASE_B.store(now_b, Relaxed);
    FLIPS.fetch_add(1, Relaxed);
    if !now_b && c.mask & Switch::OwnerBoost.bit() != 0 {
        // As at a wait's end: owners at HIGHEST go back to ABOVE_NORMAL.
        crate::list::thin_lower_all_highest();
    }
    tracing::info!(
        "ab flip: now {} ({}) window={}",
        if now_b { "B" } else { "A" },
        c.label,
        n + 1
    );
}
