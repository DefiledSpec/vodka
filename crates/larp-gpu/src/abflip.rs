//! `VODKA_AB=<switch>` with `VODKA_AB_FLIP=<seconds>` (default 20): one
//! drive compares a switch off (A) and on (B) on the same streets. The
//! switch's behaviour follows one global phase, flipped at the frame
//! meter's five-second report boundary every `round(FLIP / 5)` windows, so
//! every report window is all A or all B. What the switch needs from the
//! start (`restore_late`'s wait hooks) is installed whenever `VODKA_AB`
//! names it; only the behaviour flips.
//!
//! Switches: `restore_late` (`VODKA_RECORD_RESTORE_LATE`, `crate::lateprio`)
//! and `owner_boost` (`VODKA_THIN_OWNER_BOOST`, `crate::list::thin`).
//!
//! Lines of a report window carry ` ab=A` / ` ab=B` ([`tag`]); each flip
//! says `ab flip: now B (restore_late) window=N`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Switch {
    RestoreLate,
    OwnerBoost,
}

impl Switch {
    fn label(self) -> &'static str {
        match self {
            Self::RestoreLate => "restore_late",
            Self::OwnerBoost => "owner_boost",
        }
    }
}

struct Config {
    switch: Switch,
    /// Report windows per phase.
    every: u64,
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let asked = std::env::var("VODKA_AB").ok()?;
            let switch = match asked.trim().to_ascii_lowercase().as_str() {
                "restore_late" | "restore-late" | "record_restore_late" => Switch::RestoreLate,
                "owner_boost" | "owner-boost" | "thin_owner_boost" => Switch::OwnerBoost,
                "" | "0" | "off" => return None,
                other => {
                    tracing::warn!("ab: VODKA_AB={other:?} names no switch (restore_late, owner_boost); no A/B");
                    return None;
                }
            };
            let flip = std::env::var("VODKA_AB_FLIP")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(20.0);
            let every = ((flip / 5.0).round() as u64).max(1);
            tracing::info!(
                "ab: VODKA_AB={} flips every {every} report windows (~{} s), starting at A (off)",
                switch.label(),
                every * 5
            );
            Some(Config { switch, every })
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
    config().is_some_and(|c| c.switch == switch)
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
    tracing::info!(
        "ab window: {n} ({}) secs={secs:.1} frames={frames} {fps:.1} fps {ms:.1} ms/frame {dpf:.0} draws/frame ab={}",
        c.switch.label(),
        if b { "B" } else { "A" },
    );
    if n % c.every != 0 {
        return;
    }
    let now_b = !b;
    PHASE_B.store(now_b, Relaxed);
    if !now_b && c.switch == Switch::OwnerBoost {
        // As at a wait's end: owners at HIGHEST go back to ABOVE_NORMAL.
        crate::list::thin_lower_all_highest();
    }
    tracing::info!(
        "ab flip: now {} ({}) window={}",
        if now_b { "B" } else { "A" },
        c.switch.label(),
        n + 1
    );
}
