//! The calling thread's priority as last read or set here, so the render
//! phases' priority wrappers (`subrender::lpt_exec_task`'s boost,
//! `placement::with_recording_priority`) ask `GetThreadPriority` only where
//! the priority may have changed since (`VODKA_PRIORITY_CACHE`, default on).
//!
//! The value a thread keeps is good while [`EPOCH`] is what it was when the
//! value was had. Every change of a thread's priority made other than by
//! [`set`] moves the epoch after the change: the title's own
//! `SetThreadPriority` (its hook in `larp-hle`'s `placement`) and the list
//! translators' boosts (`crate::list::thin`), the only ones that can reach a
//! thread that records the title's phases (every other host setter changes
//! a thread of its own the title never runs on). A change by another thread
//! that lands before the epoch moves reads as if it had come after this
//! thread's read, an order the calls could have had anyway.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `GetThreadPriority`'s failure.
pub const ERROR_RETURN: i32 = i32::MAX;

/// Moved by every priority change not made by [`set`]; 0 is never a
/// thread's kept epoch, so a thread with none asks.
static EPOCH: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The epoch the thread's priority was had at, and that priority.
    static KNOWN: Cell<(u64, i32)> = const { Cell::new((0, 0)) };
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, crate::perf_flags::PRIORITY_CACHE, "thread priority kept between phases")
}

/// A thread's priority changed other than by [`set`]: every thread asks
/// again. Call after the change.
pub fn changed() {
    EPOCH.fetch_add(1, Ordering::AcqRel);
}

/// The calling thread's priority (`GetThreadPriority`; [`ERROR_RETURN`]
/// where it fails).
pub fn current() -> i32 {
    if !enabled() {
        return raw_get();
    }
    let epoch = EPOCH.load(Ordering::Acquire);
    let (at, priority) = KNOWN.get();
    if at == epoch {
        return priority;
    }
    let priority = raw_get();
    if priority != ERROR_RETURN {
        KNOWN.set((epoch, priority));
    }
    priority
}

/// Sets the calling thread's priority (`SetThreadPriority`); whether it took.
pub fn set(priority: i32) -> bool {
    if !enabled() {
        return raw_set(priority);
    }
    let epoch = EPOCH.load(Ordering::Acquire);
    let ok = raw_set(priority);
    KNOWN.set(if ok { (epoch, priority) } else { (0, 0) });
    ok
}

#[cfg(windows)]
fn raw_get() -> i32 {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    // SAFETY: the pseudo-handle of the calling thread, used on it.
    unsafe { GetThreadPriority(GetCurrentThread()) }
}

#[cfg(windows)]
fn raw_set(priority: i32) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: the pseudo-handle of the calling thread, used on it.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

#[cfg(not(windows))]
fn raw_get() -> i32 {
    ERROR_RETURN
}

#[cfg(not(windows))]
fn raw_set(_: i32) -> bool {
    false
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn kept_priority_follows_sets_and_outside_changes() {
        std::thread::spawn(|| {
            let before = raw_get();
            assert_eq!(current(), before);
            assert!(set(1));
            assert_eq!(current(), 1);
            assert_eq!(raw_get(), 1);
            // A change behind its back, announced: asked again.
            assert!(raw_set(-1));
            changed();
            assert_eq!(current(), -1);
            assert!(set(before));
            assert_eq!(current(), before);
            assert_eq!(raw_get(), before);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_failed_set_forgets() {
        std::thread::spawn(|| {
            let before = current();
            // Not a priority: refused, and nothing kept.
            assert!(!set(1234));
            assert_eq!(KNOWN.get().0, 0);
            assert_eq!(current(), before);
        })
        .join()
        .unwrap();
    }
}
