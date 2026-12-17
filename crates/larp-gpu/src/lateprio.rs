//! `VODKA_RECORD_RESTORE_LATE=1` (default off, read once): the render
//! phases' priority wrapper (`larp-hle`'s `placement::with_recording_priority`)
//! does not lower a thread back to its own priority as its phase ends. It
//! leaves the restore pending ([`defer`]) and the restore is made when the
//! thread next blocks in a title wait ([`restore_pending`], from the title's
//! wait imports in `larp-hle`'s `waits`), or the next phase on the thread
//! takes the raise over as it is ([`carry`]), whichever comes first.
//!
//! Lowering a thread lets the job workers and translators take its CPU at
//! once, before it reaches its phase's done-signal; restoring as it blocks
//! lowers it where it gives the CPU up anyway.
//!
//! The restore keeps the eager wrapper's rule: only a thread still at the
//! raised level is lowered; one the title moved meanwhile is left where it is.
//!
//! Until a title wait has come through a hook at least once, nothing is left
//! pending (the phase restores at once, counted as a fallback): a title whose
//! waits do not reach the hooks never keeps a raise.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Whether phases leave their restore pending now:
/// [`crate::perf_flags::record_restore_late`], or phase B of
/// `VODKA_AB=restore_late` (`crate::abflip`).
#[inline]
pub fn enabled() -> bool {
    crate::perf_flags::record_restore_late() || crate::abflip::on(crate::abflip::Switch::RestoreLate)
}

/// Whether the title wait hooks are installed: the switch, or
/// `VODKA_AB=restore_late` in either phase. A restore left pending is made at
/// the next block in phase A too.
pub fn installed() -> bool {
    crate::perf_flags::record_restore_late() || crate::abflip::names(crate::abflip::Switch::RestoreLate)
}

/// A phase about to raise and restore at once (phase A of
/// `VODKA_AB=restore_late`): a restore still pending from a phase of B is
/// made first, as at a next entry.
pub fn flush_pending() {
    if let Some(p) = PENDING.take() {
        held_for(p.since);
        let counter = if restore(p.before, p.target) { ENTRY_RESTORE } else { DROPPED };
        TOTAL[counter].fetch_add(1, Relaxed);
    }
}

#[derive(Clone, Copy)]
struct Pending {
    before: i32,
    target: i32,
    since: Instant,
}

thread_local! {
    static PENDING: Cell<Option<Pending>> = const { Cell::new(None) };
}

/// A title wait has come through a hook ([`restore_pending`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

const LAZY: usize = 0;
const CARRIED: usize = 1;
const DROPPED: usize = 2;
const FALLBACK: usize = 3;
const HELD_US: usize = 4;
const HELD_N: usize = 5;
const HELD_MAX: usize = 6;
const LONG: usize = 7;
const ENTRY_RESTORE: usize = 8;
const COUNTERS: usize = 9;

static TOTAL: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// A raise held past its phase this long or longer counts as `long`.
const LONG_US: u64 = 2_000;

fn held_for(since: Instant) {
    let us = since.elapsed().as_micros() as u64;
    TOTAL[HELD_US].fetch_add(us, Relaxed);
    TOTAL[HELD_N].fetch_add(1, Relaxed);
    TOTAL[HELD_MAX].fetch_max(us, Relaxed);
    if us >= LONG_US {
        TOTAL[LONG].fetch_add(1, Relaxed);
    }
}

/// Whether a phase may leave its restore pending: on, and a title wait has
/// reached a hook. Counts a fallback where on and not.
pub fn may_defer() -> bool {
    if HOOKED.load(Relaxed) {
        return true;
    }
    TOTAL[FALLBACK].fetch_add(1, Relaxed);
    false
}

/// Leaves the calling thread's restore from `target` to `before` pending.
/// A panicking phase restores at once.
pub fn defer(before: i32, target: i32) {
    if std::thread::panicking() {
        TOTAL[FALLBACK].fetch_add(1, Relaxed);
        restore(before, target);
        return;
    }
    PENDING.set(Some(Pending { before, target, since: Instant::now() }));
}

fn restore(before: i32, target: i32) -> bool {
    if crate::threadprio::current() != target {
        return false;
    }
    if !crate::threadprio::set(before) {
        static WARNED: OnceLock<()> = OnceLock::new();
        WARNED.get_or_init(|| tracing::warn!("thread placement: could not restore priority after recording"));
    }
    true
}

/// A title wait is about to block the calling thread: a pending restore is
/// made now. Cheap where none is pending (a thread-local read).
#[inline]
pub fn restore_pending() {
    if !HOOKED.load(Relaxed) {
        HOOKED.store(true, Relaxed);
    }
    if let Some(p) = PENDING.take() {
        restore_now(p);
    }
}

#[cold]
fn restore_now(p: Pending) {
    held_for(p.since);
    let counter = if restore(p.before, p.target) { LAZY } else { DROPPED };
    TOTAL[counter].fetch_add(1, Relaxed);
}

/// A phase starts on the calling thread to be raised to `target`. Where the
/// thread is still at `target` from a pending restore, the raise is taken
/// over: the priority to restore to is returned, and nothing is set.
/// Otherwise a pending restore is made first (or dropped where the thread
/// was moved meanwhile) and `None` is returned.
pub fn carry(target: i32) -> Option<i32> {
    let p = PENDING.take()?;
    held_for(p.since);
    if p.target == target && crate::threadprio::current() == target {
        TOTAL[CARRIED].fetch_add(1, Relaxed);
        return Some(p.before);
    }
    let counter = if restore(p.before, p.target) { ENTRY_RESTORE } else { DROPPED };
    TOTAL[counter].fetch_add(1, Relaxed);
    None
}

/// The `record restore late:` line, about every five seconds of frames.
pub(crate) fn line(frames: f64) {
    if !installed() {
        return;
    }
    static SINCE: std::sync::Mutex<Option<(Instant, f64)>> = std::sync::Mutex::new(None);
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some((then, counted)) = *since else {
        *since = Some((now, 0.0));
        TOTAL.iter().for_each(|c| c.store(0, Relaxed));
        return;
    };
    let counted = counted + frames;
    let secs = now.duration_since(then).as_secs_f64();
    if !crate::abflip::due(secs, 4.5) {
        *since = Some((then, counted));
        return;
    }
    *since = Some((now, 0.0));
    drop(since);
    let c: [u64; COUNTERS] = std::array::from_fn(|i| TOTAL[i].swap(0, Relaxed));
    let f = |n: u64| if counted > 0.0 { n as f64 / counted } else { 0.0 };
    let avg = if c[HELD_N] > 0 { c[HELD_US] as f64 / c[HELD_N] as f64 } else { 0.0 };
    tracing::info!(
        "record restore late: secs={secs:.1} frames={counted:.0} per frame: lazy_at_block={:.1} at_next_entry: carried={:.1} restored={:.1} \
         dropped_moved={:.1} fallback_immediate={:.1} long_held(>={}us)={:.2} | held after phase: avg={avg:.0}us max={}us \
         sum={:.2}ms/f | hooks_seen={}{}",
        f(c[LAZY]),
        f(c[CARRIED]),
        f(c[ENTRY_RESTORE]),
        f(c[DROPPED]),
        f(c[FALLBACK]),
        LONG_US,
        f(c[LONG]),
        c[HELD_MAX],
        f(c[HELD_US]) / 1000.0,
        HOOKED.load(Relaxed),
        crate::abflip::tag(),
    );
}
