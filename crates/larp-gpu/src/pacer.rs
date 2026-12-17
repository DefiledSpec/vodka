//! `VODKA_PACER=1` (the whole run) or `VODKA_AB=pacer` (phase B; with
//! `pacer` in `VODKA_AB`, it decides): a present pacer without frame
//! generation.
//! Right before the swap chain's `Present` (on whichever thread presents:
//! the title's, or `larp-submit-ahead` with `VODKA_PRESENT_AHEAD`), a
//! present that comes sooner than 0.75 x the running median of the last
//! present-to-present intervals since the present before is held, by a
//! plain timed sleep, until 0.75 x that median, at most
//! `VODKA_PACER_CAP_MS` (default 10). The ratio is `VODKA_PACER_RATIO`
//! (0.5-0.95, default 0.75). Long frames stay as they are; only a
//! short one after a long one waits a little.
//!
//! Never while frame generation runs (it paces its own), and not for the
//! first frames of a swap chain, after its buffers were made again, or
//! after a present that failed: the history starts over then.
//!
//! The state lives in the presenter, under its lock: no lock of its own.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Intervals kept for the median.
const RING: usize = 32;
/// Intervals needed before any hold.
const LEAST: usize = 8;

pub(crate) struct Pacer {
    last: Option<Instant>,
    ring: [u32; RING],
    kept: usize,
    next: usize,
}

impl Default for Pacer {
    fn default() -> Self {
        Self { last: None, ring: [0; RING], kept: 0, next: 0 }
    }
}

/// Holds and the time held (us), taken by each `ab window:` line.
static HOLDS: AtomicU64 = AtomicU64::new(0);
static HELD_US: AtomicU64 = AtomicU64::new(0);
/// Presents seen, for the `pacer:` line.
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// `VODKA_PACER=1`, read once.
fn whole_run() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VODKA_PACER").ok().is_some_and(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
        })
    })
}

/// Whether presents are paced now: `VODKA_AB` decides where it names
/// `pacer`, else `VODKA_PACER`.
#[inline]
fn active() -> bool {
    use crate::abflip::{Switch, names, on};
    if names(Switch::Pacer) { on(Switch::Pacer) } else { whole_run() }
}

/// Whether the pacer can run at all this run (either switch): its
/// start-up line, once.
fn configured() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let by_ab = crate::abflip::names(crate::abflip::Switch::Pacer);
        let on = by_ab || whole_run();
        if on {
            tracing::info!(
                "pacer: on ({}), ratio {:.2} of the running median present interval, hold cap {:.1} ms (VODKA_PACER_RATIO, VODKA_PACER_CAP_MS); never under frame generation",
                if by_ab { "VODKA_AB phase B" } else { "VODKA_PACER, whole run" },
                ratio(),
                cap().as_secs_f64() * 1e3,
            );
        }
        on
    })
}

/// `VODKA_PACER_RATIO` (0.5-0.95, default 0.75), read once.
fn ratio() -> f64 {
    static RATIO: OnceLock<f64> = OnceLock::new();
    *RATIO.get_or_init(|| {
        std::env::var("VODKA_PACER_RATIO")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .map_or(0.75, |v| v.clamp(0.5, 0.95))
    })
}

fn cap() -> Duration {
    static CAP: OnceLock<Duration> = OnceLock::new();
    *CAP.get_or_init(|| {
        let ms = std::env::var("VODKA_PACER_CAP_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(10.0)
            .min(50.0);
        Duration::from_micros((ms * 1000.0) as u64)
    })
}

impl Pacer {
    /// The history starts over: a swap chain's buffers made again, a
    /// present that failed, frame generation running.
    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }

    fn median_us(&self) -> u64 {
        let mut v = [0u32; RING];
        let v = &mut v[..self.kept];
        v.copy_from_slice(&self.ring[..self.kept]);
        let mid = v.len() / 2;
        u64::from(*v.select_nth_unstable(mid).1)
    }

    /// Right before the swap chain's `Present`. `generating`: frame
    /// generation runs (never held; the history starts over).
    pub(crate) fn before(&mut self, generating: bool) {
        if !configured() {
            return;
        }
        PRESENTS.fetch_add(1, Relaxed);
        if generating {
            self.reset();
            return;
        }
        if let Some(last) = self.last
            && self.kept >= LEAST
            && active()
        {
            let target = Duration::from_micros((self.median_us() as f64 * ratio()) as u64);
            let since = last.elapsed();
            if since < target {
                let hold = (target - since).min(cap());
                if !hold.is_zero() {
                    let t0 = Instant::now();
                    std::thread::sleep(hold);
                    HOLDS.fetch_add(1, Relaxed);
                    HELD_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                }
            }
        }
        let now = Instant::now();
        if let Some(last) = self.last {
            let us = now.duration_since(last).as_micros().min(u128::from(u32::MAX)) as u32;
            self.ring[self.next] = us;
            self.next = (self.next + 1) % RING;
            self.kept = (self.kept + 1).min(RING);
        }
        self.last = Some(now);
    }

    /// Right after the swap chain's `Present`: a failure starts over.
    pub(crate) fn after(&mut self, result: windows::core::HRESULT) {
        if result.is_err() {
            self.reset();
        }
    }
}

/// Holds and the ms held since the last call.
pub(crate) fn take() -> (u64, f64) {
    PRESENTS.store(0, Relaxed);
    (HOLDS.swap(0, Relaxed), HELD_US.swap(0, Relaxed) as f64 / 1e3)
}

/// `VODKA_PACER` without `pacer` in `VODKA_AB` (whose window line has these
/// fields): the `pacer:` line, each five-second report (after the
/// intervals line, whose change median it repeats).
pub(crate) fn line() {
    if !whole_run() || crate::abflip::names(crate::abflip::Switch::Pacer) {
        return;
    }
    let presents = PRESENTS.swap(0, Relaxed);
    let (holds, held_ms) = (HOLDS.swap(0, Relaxed), HELD_US.swap(0, Relaxed) as f64 / 1e3);
    tracing::info!(
        "pacer: presents={presents} holds={holds} held_ms_per_frame={:.2} change_median_ms={:.1} ratio={:.2} cap_ms={:.1}{}",
        if presents > 0 { held_ms / presents as f64 } else { 0.0 },
        crate::host::change_median_us() as f64 / 1e3,
        ratio(),
        cap().as_secs_f64() * 1e3,
        crate::abflip::tag(),
    );
}
