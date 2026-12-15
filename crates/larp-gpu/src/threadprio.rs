//! The calling thread's priority as last read or set here, so the render
//! phases' priority wrappers (`subrender::lpt_exec_task`'s boost,
//! `placement::with_recording_priority`) ask `GetThreadPriority` only where
//! the priority may have changed since (`VODKA_PRIORITY_CACHE`, default on).
//!
//! The value a thread keeps is good while [`EPOCH`] and its thread's slot of
//! [`SLOT_EPOCH`] are what they were when the value was had. Every change of
//! a thread's priority made other than by [`set`] moves one of them after
//! the change: the title's own `SetThreadPriority` (its hook in `larp-hle`'s
//! `placement`) and the list translators' boosts (`crate::list::thin`), the
//! only ones that can reach a thread that records the title's phases (every
//! other host setter changes a thread of its own the title never runs on).
//! Those name the thread they changed ([`changed_on`]), so only its slot
//! moves, and only threads that share the slot ask again; a thread that
//! cannot be named moves [`EPOCH`] ([`changed`]), and every thread asks. A
//! change by another thread that lands before the epoch moves reads as if
//! it had come after this thread's read, an order the calls could have had
//! anyway.
//!
//! A thread can also be held at a priority for good ([`hold`],
//! `VODKA_LPT_FIXED_PRIORITY` on the subrender workers): the wrappers then
//! see it is already there ([`held`]) and neither raise nor restore.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `GetThreadPriority`'s failure.
pub const ERROR_RETURN: i32 = i32::MAX;

/// Moved by every priority change not made by [`set`] whose thread is not
/// known; 0 is never a thread's kept epoch, so a thread with none asks.
static EPOCH: AtomicU64 = AtomicU64::new(1);

/// Slots of [`SLOT_EPOCH`], by thread id (a power of two).
const SLOTS: usize = 256;

/// A slot's epoch, a cache line of its own: a title call for one thread
/// does not take the line the others read.
#[repr(align(64))]
struct Slot(AtomicU64);

/// Moved by a priority change of a known thread not made by [`set`]: the
/// slot of that thread's id ([`slot_of`]).
static SLOT_EPOCH: [Slot; SLOTS] = [const { Slot(AtomicU64::new(0)) }; SLOTS];

/// No slot yet ([`SLOT`]).
const NO_SLOT: usize = usize::MAX;

/// Not held ([`HELD`]).
const NOT_HELD: i32 = i32::MIN;

thread_local! {
    /// The epoch and slot epoch the thread's priority was had at, and that
    /// priority.
    static KNOWN: Cell<(u64, u64, i32)> = const { Cell::new((0, 0, 0)) };
    /// The thread's slot of [`SLOT_EPOCH`], once had.
    static SLOT: Cell<usize> = const { Cell::new(NO_SLOT) };
    /// The priority the thread is held at ([`hold`]), or [`NOT_HELD`].
    static HELD: Cell<i32> = const { Cell::new(NOT_HELD) };
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, crate::perf_flags::PRIORITY_CACHE, "thread priority kept between phases")
}

/// `VODKA_LPT_FIXED_PRIORITY` (default off): the subrender workers are held
/// at the recording priority from their first task on, and their phases'
/// wrappers neither raise nor restore ([`hold`], [`held`]).
pub fn lpt_fixed_priority() -> bool {
    crate::perf_flags::lpt_fixed_priority()
}

/// The slot of [`SLOT_EPOCH`] of a thread id. Windows thread ids are
/// multiples of four.
fn slot_of(id: u32) -> usize {
    (id as usize >> 2) & (SLOTS - 1)
}

/// The calling thread's slot of [`SLOT_EPOCH`].
fn own_slot() -> usize {
    let slot = SLOT.get();
    if slot != NO_SLOT {
        return slot;
    }
    let slot = slot_of(current_id());
    SLOT.set(slot);
    slot
}

/// Both epochs the calling thread's kept value is good at.
fn epochs() -> (u64, u64) {
    let epoch = EPOCH.load(Ordering::Acquire);
    (epoch, SLOT_EPOCH[own_slot()].0.load(Ordering::Acquire))
}

/// A thread's priority changed other than by [`set`], the thread not known:
/// every thread asks again. Call after the change.
pub fn changed() {
    EPOCH.fetch_add(1, Ordering::AcqRel);
}

/// The priority of the thread behind `thread` (a handle, or the
/// pseudo-handle `GetCurrentThread` gives) changed other than by [`set`]:
/// that thread asks again, and the few that share its slot. Where the
/// handle names no thread, as [`changed`]. Call after the change.
pub fn changed_on(thread: usize) {
    match thread_id(thread) {
        Some(id) => {
            SLOT_EPOCH[slot_of(id)].0.fetch_add(1, Ordering::AcqRel);
        }
        None => changed(),
    }
}

/// The calling thread's priority (`GetThreadPriority`; [`ERROR_RETURN`]
/// where it fails).
pub fn current() -> i32 {
    if !enabled() {
        return raw_get();
    }
    let (epoch, own) = epochs();
    let (at, own_at, priority) = KNOWN.get();
    if at == epoch && own_at == own {
        return priority;
    }
    let priority = raw_get();
    if priority != ERROR_RETURN {
        KNOWN.set((epoch, own, priority));
    }
    priority
}

/// Sets the calling thread's priority (`SetThreadPriority`); whether it took.
pub fn set(priority: i32) -> bool {
    if !enabled() {
        return raw_set(priority);
    }
    let (epoch, own) = epochs();
    let ok = raw_set(priority);
    KNOWN.set(if ok { (epoch, own, priority) } else { (0, 0, 0) });
    ok
}

/// Holds the calling thread at `level` or above from now on: raised to it
/// where it runs lower, never lowered. Call again where the thread may have
/// been changed since (the subrender workers do, at each task): only a
/// thread whose priority was changed asks the system again.
pub fn hold(level: i32) {
    let now = current();
    let at = now != ERROR_RETURN && (now >= level || set(level));
    HELD.set(if at { level } else { NOT_HELD });
}

/// Whether the calling thread is held ([`hold`]) at `target` or above, and
/// is there still: a wrapper raising it to `target` has nothing to do.
pub fn held(target: i32) -> bool {
    let level = HELD.get();
    level != NOT_HELD && level >= target && current() >= level
}

/// `GetCurrentThread`'s pseudo-handle.
const CURRENT_THREAD: usize = -2isize as usize;

#[cfg(windows)]
fn current_id() -> u32 {
    // SAFETY: no arguments; reads the calling thread's id.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

#[cfg(windows)]
fn thread_id(thread: usize) -> Option<u32> {
    if thread == CURRENT_THREAD {
        return Some(current_id());
    }
    // SAFETY: a handle the caller passed to `SetThreadPriority`; an invalid
    // one makes the call fail (0).
    let id = unsafe { windows_sys::Win32::System::Threading::GetThreadId(thread as _) };
    (id != 0).then_some(id)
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
fn current_id() -> u32 {
    0
}

#[cfg(not(windows))]
fn thread_id(thread: usize) -> Option<u32> {
    (thread == CURRENT_THREAD).then_some(0)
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
    use std::sync::Mutex;

    /// The tests move the shared epochs; one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn kept_priority_follows_sets_and_outside_changes() {
        let _serial = serial();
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
        let _serial = serial();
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

    /// A change announced for one thread (by its handle or, on itself, the
    /// pseudo-handle) makes that thread ask again and leaves the kept value
    /// of a thread in another slot good; a handle that names no thread
    /// makes every thread ask.
    #[test]
    fn a_change_named_for_a_thread_is_asked_again_there_only() {
        use std::os::windows::io::AsRawHandle;
        use std::sync::mpsc;
        let _serial = serial();
        if !enabled() {
            return;
        }
        let (ready_tx, ready_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let other = std::thread::spawn(move || {
            let _ = current();
            ready_tx.send(own_slot()).unwrap();
            go_rx.recv().unwrap();
            let (_, own) = epochs();
            KNOWN.get().1 == own
        });
        let other_slot = ready_rx.recv().unwrap();
        let other_handle = other.as_raw_handle() as usize;
        std::thread::spawn(move || {
            let before = raw_get();
            assert_eq!(current(), before);
            // Changed behind its back, announced by the pseudo-handle: asked again.
            assert!(raw_set(1));
            changed_on(CURRENT_THREAD);
            assert_eq!(current(), 1);
            // A handle that names no thread: everyone asks.
            assert!(raw_set(-1));
            let epoch = EPOCH.load(Ordering::Acquire);
            changed_on(0);
            assert_ne!(EPOCH.load(Ordering::Acquire), epoch);
            assert_eq!(current(), -1);
            // The other thread's handle: its slot only.
            assert_eq!(thread_id(other_handle).map(slot_of), Some(other_slot));
            let kept = KNOWN.get();
            let epoch = EPOCH.load(Ordering::Acquire);
            changed_on(other_handle);
            assert_eq!(EPOCH.load(Ordering::Acquire), epoch);
            if own_slot() != other_slot {
                assert_eq!(epochs(), (kept.0, kept.1), "this thread's kept value is still good");
            }
            assert!(set(before));
        })
        .join()
        .unwrap();
        go_tx.send(()).unwrap();
        assert!(!other.join().unwrap(), "the other thread's slot moved: it asks again");
    }

    #[test]
    fn a_held_thread_is_raised_once_and_never_lowered() {
        let _serial = serial();
        std::thread::spawn(|| {
            let before = raw_get();
            assert!(!held(i32::MIN + 1), "not held");
            assert!(set(-1));
            hold(1);
            assert_eq!(raw_get(), 1);
            assert!(held(1));
            assert!(held(0));
            assert!(!held(2), "held below the target: the wrapper raises");
            if enabled() {
                // Lowered behind its back and announced: not there until held again.
                assert!(raw_set(-1));
                changed_on(CURRENT_THREAD);
                assert!(!held(1));
                hold(1);
                assert_eq!(raw_get(), 1);
                assert!(held(1));
            }
            // Higher already: left as it is.
            assert!(set(2));
            hold(1);
            assert_eq!(raw_get(), 2);
            assert!(held(1));
            assert!(set(before));
        })
        .join()
        .unwrap();
    }
}
