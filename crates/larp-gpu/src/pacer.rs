//! `VODKA_AB=pacer` (phase B): a present pacer without frame generation.
//! Right before the swap chain's `Present` (on whichever thread presents:
//! the title's, or `larp-submit-ahead` with `VODKA_PRESENT_AHEAD`), a
//! present that comes sooner than 0.75 x the running median of the last
//! present-to-present intervals since the present before is held, by a
//! plain timed sleep, until 0.75 x that median, at most
//! `VODKA_PACER_CAP_MS` (default 10). Long frames stay as they are; only a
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
        if generating {
            self.reset();
            return;
        }
        if let Some(last) = self.last
            && self.kept >= LEAST
            && crate::abflip::on(crate::abflip::Switch::Pacer)
        {
            let target = Duration::from_micros(self.median_us() * 3 / 4);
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
    (HOLDS.swap(0, Relaxed), HELD_US.swap(0, Relaxed) as f64 / 1e3)
}
