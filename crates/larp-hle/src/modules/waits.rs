//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use super::apu::workers;
use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<false>)
}

// Choose the entry point when registering imports. Regular Sleep calls
// have no audio bookkeeping, TLS lookups or extra timing checks.
#[unsafe(naked)]
extern "system" fn timed_Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<true>)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from<const TIMED: bool>(ms: u32, caller: usize) {
    larp_gpu::lateprio::restore_pending();
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    // SAFETY: plain wait.
    let sleep = || unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if TIMED {
            workers::timed_sleep(place, ms, sleep);
        } else {
            sleep();
        }
    });
}

// `VODKA_RECORD_RESTORE_LATE` (`larp_gpu::lateprio`): the title's blocking
// waits, passed to the host as they are, first lower a render phase's raise
// still pending on the calling thread. Listed only with the switch on.

use core::ffi::c_void;
use windows_sys::Win32::System::Threading as host;

type Handle = *mut c_void;

extern "system" fn WaitForSingleObject(handle: Handle, ms: u32) -> u32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::WaitForSingleObject(handle, ms) }
}

extern "system" fn WaitForSingleObjectEx(handle: Handle, ms: u32, alertable: i32) -> u32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::WaitForSingleObjectEx(handle, ms, alertable) }
}

extern "system" fn WaitForMultipleObjects(count: u32, handles: *const Handle, all: i32, ms: u32) -> u32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::WaitForMultipleObjects(count, handles, all, ms) }
}

extern "system" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const Handle,
    all: i32,
    ms: u32,
    alertable: i32,
) -> u32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::WaitForMultipleObjectsEx(count, handles, all, ms, alertable) }
}

extern "system" fn SignalObjectAndWait(signal: Handle, wait: Handle, ms: u32, alertable: i32) -> u32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::SignalObjectAndWait(signal, wait, ms, alertable) }
}

extern "system" fn SleepEx(ms: u32, alertable: i32) -> u32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: plain wait.
    unsafe { host::SleepEx(ms, alertable) }
}

extern "system" fn SleepConditionVariableSRW(
    cv: *mut host::CONDITION_VARIABLE,
    lock: *mut host::SRWLOCK,
    ms: u32,
    flags: u32,
) -> i32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::SleepConditionVariableSRW(cv, lock, ms, flags) }
}

extern "system" fn SleepConditionVariableCS(
    cv: *mut host::CONDITION_VARIABLE,
    section: *mut host::CRITICAL_SECTION,
    ms: u32,
) -> i32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::SleepConditionVariableCS(cv, section, ms) }
}

extern "system" fn WaitOnAddress(address: *const c_void, compare: *const c_void, size: usize, ms: u32) -> i32 {
    larp_gpu::lateprio::restore_pending();
    // SAFETY: the title's own arguments, passed on.
    unsafe { host::WaitOnAddress(address, compare, size, ms) }
}

pub(crate) fn module() -> HleModule {
    let mut export = hle_export!(Sleep);
    if workers::timing_enabled() {
        export.address = timed_Sleep as *const () as usize;
    }
    let mut exports = vec![export];
    if larp_gpu::lateprio::installed() {
        exports.extend([
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(WaitForMultipleObjectsEx),
            hle_export!(SignalObjectAndWait),
            hle_export!(SleepEx),
            hle_export!(SleepConditionVariableSRW),
            hle_export!(SleepConditionVariableCS),
            hle_export!(WaitOnAddress),
        ]);
    }
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports,
    }
}
