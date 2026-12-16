//! `VODKA_GPU_TIMING=1` (`crate::perf_flags::gpu_timing`, default off): the
//! card's time in and between the layer's `Barrier` calls, as a
//! `gpu barriers:` line every ~10 s behind the `barriers:` line
//! ([`text`], per frame).
//!
//! Each `Barrier` call the layer makes into a title list on the graphics
//! queue through [`super::record_on`] (the title's barriers, queued or not,
//! the layer's waits, the runs' waits) takes a timestamp of the card's just
//! ahead of it and just behind it, in a query heap of the list's own
//! ([`PAIRS`] pairs; calls past them are counted, not timed). The list's
//! close copies them into a read-back buffer of its own that stays mapped,
//! and when the list's flight lands (`crate::host`, the thread that lands
//! flights) they are read: nothing waits for them, on the CPU or the card.
//! Lists of the compute queue, the layer's own lists and barriers recorded
//! straight into a list (texture brackets of `super::record_textures`,
//! folded preludes) are not timed.
//!
//! What the numbers are. A timestamp is written when the work ahead of it
//! in the list has finished (the bottom of the pipe), so:
//! - In a barrier: from the end of the work ahead of the call to the end of
//!   the call itself, its cache flushes and the like. Not the time the card
//!   ran less work while it drained ahead of the call: that is spent before
//!   the first timestamp.
//! - Between barriers: from the end of one timed call to the end of the work
//!   ahead of the next in the same list: the work between them. Many short
//!   stretches (the line counts those under 20 and 100 µs) are where a
//!   drain's cost, the card emptying and filling again, is largest against
//!   the work.
//!
//! Timing adds two timestamps to each call; turn it off to measure frame
//! time.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{Global, SYNC_ALL, Texture};
use crate::host::HostList;

/// Kinds of a timed call: one with ALL in a SyncBefore or SyncAfter (a
/// drain); else one with a global barrier; else the rest (texture and
/// buffer barriers).
pub(crate) const DRAIN: usize = 0;
pub(crate) const GLOBAL: usize = 1;
pub(crate) const OTHER: usize = 2;
const KINDS: usize = 3;

/// Timed calls a list holds.
const PAIRS: u32 = 512;

/// Whether calls are timed in this run.
#[inline]
pub(crate) fn on() -> bool {
    crate::perf_flags::gpu_timing()
}

/// The kind of a call of `globals` and `textures`.
pub(crate) fn kind(globals: &[Global], textures: &[Texture]) -> usize {
    let drains = |sync: [u32; 2]| (sync[0] | sync[1]) & SYNC_ALL != 0;
    if globals.iter().any(|g| drains(g.sync)) || textures.iter().any(|t| drains(t.sync)) {
        DRAIN
    } else if !globals.is_empty() {
        GLOBAL
    } else {
        OTHER
    }
}

/// The kind of a call of buffer barriers of `syncs`.
pub(crate) fn kind_of_syncs(mut syncs: impl Iterator<Item = [u32; 2]>) -> usize {
    if syncs.any(|s| (s[0] | s[1]) & SYNC_ALL != 0) { DRAIN } else { OTHER }
}

/// A list's timestamps and where they are read.
struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives.
    at: *const u64,
}

#[derive(Default)]
struct Inner {
    stamps: Option<Stamps>,
    /// Making them failed: the list is not timed.
    failed: bool,
    /// The kind of each pair taken since the list was opened.
    kinds: Vec<u8>,
    /// Pairs its close copied out (0: none).
    closed: usize,
}

// SAFETY: the pointers are into a mapped buffer `Stamps` owns.
unsafe impl Send for Inner {}

/// A host list's timed calls (`HostList::bar_times`).
#[derive(Default)]
pub(crate) struct OnList {
    inner: Mutex<Inner>,
}

impl OnList {
    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// For a list opened again, or one whose recording will not run (its
    /// barriers folded elsewhere): nothing taken.
    pub(crate) fn reset(&self) {
        if !on() {
            return;
        }
        let mut i = self.inner();
        i.kinds.clear();
        i.closed = 0;
    }
}

/// A heap of `2 * PAIRS` timestamps and its read-back buffer, mapped.
fn stamps() -> Option<Stamps> {
    let device = &crate::host::host()?.device;
    let count = 2 * PAIRS;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; a read-back buffer may stay mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some(Stamps { heap: heap?, back: back?, at: at.cast() })
}

/// Ahead of a `Barrier` call of `kind` into `list`: its first timestamp, and
/// the pair's place for [`finish`]. `None`: not timed.
pub(crate) fn begin(list: &HostList, kind: usize) -> Option<u32> {
    if !on() || list.compute {
        return None;
    }
    let mut i = list.bar_times.inner();
    let n = i.kinds.len() as u32;
    if n >= PAIRS {
        COUNTS[NOT_TIMED].fetch_add(1, Relaxed);
        return None;
    }
    if i.stamps.is_none() {
        if i.failed {
            return None;
        }
        i.stamps = stamps();
        if i.stamps.is_none() {
            i.failed = true;
            tracing::warn!("gpu barriers (VODKA_GPU_TIMING): a list's timestamps could not be made; it is not timed");
            return None;
        }
    }
    let stamps = i.stamps.as_ref()?;
    // SAFETY: an open list and its own heap, at a place of it.
    unsafe { list.list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * n) };
    i.kinds.push(kind as u8);
    Some(n)
}

/// Behind the call [`begin`] gave `at` for: its second timestamp.
pub(crate) fn finish(list: &HostList, at: Option<u32>) {
    let Some(n) = at else {
        return;
    };
    let i = list.bar_times.inner();
    if let Some(stamps) = &i.stamps {
        // SAFETY: an open list and its own heap, at a place of it.
        unsafe { list.list.EndQuery(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * n + 1) };
    }
}

/// At the close of `list`, behind everything recorded into it: its
/// timestamps into its read-back buffer.
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    let mut i = list.bar_times.inner();
    let n = i.kinds.len();
    let Some(stamps) = i.stamps.as_ref().filter(|_| n != 0) else {
        return;
    };
    // SAFETY: an open list, its own heap (every place up to 2n written in
    // this recording) and read-back buffer, which holds 2 * PAIRS.
    unsafe { list.list.ResolveQueryData(&stamps.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * n as u32, &stamps.back, 0) };
    i.closed = n;
}

// Sums since the last line ([`COUNTS`]): per kind, calls timed, ticks in
// them and the longest; the stretches between two timed calls of one list,
// their ticks, and those under 20 and 100 µs; calls not timed (a list full).
const TIMED: usize = 0;
const TICKS: usize = TIMED + KINDS;
const LONGEST: usize = TICKS + KINDS;
const STRETCHES: usize = LONGEST + KINDS;
const STRETCH_TICKS: usize = STRETCHES + 1;
const UNDER_20: usize = STRETCH_TICKS + 1;
const UNDER_100: usize = UNDER_20 + 1;
const NOT_TIMED: usize = UNDER_100 + 1;
const BAD: usize = NOT_TIMED + 1;
const SUMS: usize = BAD + 1;

static COUNTS: [AtomicU64; SUMS] = [const { AtomicU64::new(0) }; SUMS];

/// The graphics queue's timestamp ticks a second (0: not known).
fn hz() -> u64 {
    static HZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HZ.get_or_init(|| {
        crate::host::host().and_then(|h| h.queue_clock(crate::queues::GRAPHICS)).map_or(0, |(_, hz)| hz)
    })
}

/// What [`landed`] adds of one list's pairs `t` (two timestamps each) of
/// kinds `kinds`, at `hz` ticks a second.
fn add(t: &[u64], kinds: &[u8], hz: u64, counts: &mut [u64; SUMS]) {
    let us = |ticks: u64| ticks.saturating_mul(1_000_000) / hz.max(1);
    let mut end: Option<u64> = None;
    for (k, &kind) in kinds.iter().enumerate() {
        let (a, b) = (t[2 * k], t[2 * k + 1]);
        let kind = usize::from(kind).min(KINDS - 1);
        // A pair the card did not write as asked (or a clock that went
        // back): not counted.
        if b < a || (hz != 0 && b - a > hz) {
            counts[BAD] += 1;
            end = None;
            continue;
        }
        counts[TIMED + kind] += 1;
        counts[TICKS + kind] += b - a;
        counts[LONGEST + kind] = counts[LONGEST + kind].max(b - a);
        if let Some(e) = end
            && a >= e
            && (hz == 0 || a - e <= hz)
        {
            let gap = a - e;
            counts[STRETCHES] += 1;
            counts[STRETCH_TICKS] += gap;
            counts[UNDER_20] += u64::from(us(gap) < 20);
            counts[UNDER_100] += u64::from(us(gap) < 100);
        }
        end = Some(b);
    }
}

/// When `list`'s flight has landed: its timed calls, added to the sums.
pub(crate) fn landed(list: &HostList) {
    if !on() {
        return;
    }
    let mut i = list.bar_times.inner();
    let n = std::mem::take(&mut i.closed);
    if n == 0 || n > i.kinds.len() {
        return;
    }
    let Some(stamps) = &i.stamps else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied 2n timestamps into;
    // the run is over.
    let t = unsafe { std::slice::from_raw_parts(stamps.at, 2 * n) };
    let mut counts = [0u64; SUMS];
    add(t, &i.kinds[..n], hz(), &mut counts);
    for (at, (&c, total)) in counts.iter().zip(&COUNTS).enumerate() {
        if c == 0 {
            continue;
        }
        if (LONGEST..LONGEST + KINDS).contains(&at) {
            total.fetch_max(c, Relaxed);
        } else {
            total.fetch_add(c, Relaxed);
        }
    }
}

/// The `gpu barriers:` line of `counts` over `secs` seconds and `frames`
/// frames at `hz` ticks a second: everything per frame.
fn line_of(counts: &[u64; SUMS], secs: f64, frames: f64, hz: u64) -> String {
    let per = |n: u64| if frames > 0.0 { n as f64 / frames } else { 0.0 };
    let ms = |ticks: u64| if hz == 0 { 0.0 } else { ticks as f64 * 1e3 / hz as f64 };
    let kinds = |at: usize, f: &dyn Fn(u64) -> f64| -> [f64; KINDS] { std::array::from_fn(|k| f(counts[at + k])) };
    let timed = kinds(TIMED, &per);
    let in_ms = kinds(TICKS, &|t| if frames > 0.0 { ms(t) / frames } else { 0.0 });
    let longest = kinds(LONGEST, &ms);
    format!(
        "gpu barriers (VODKA_GPU_TIMING): secs={secs:.1} frames={frames:.0} hz={hz} per frame: timed calls={:.1} \
         (drain={:.1} global={:.1} other={:.1}) ms in them={:.3} (drain={:.3} global={:.3} other={:.3}) longest ms \
         (drain={:.3} global={:.3} other={:.3}) | between timed calls of a list: stretches={:.1} ms={:.3} under_20us={:.1} \
         under_100us={:.1} | not timed (list full)={:.1} bad pairs={:.1}",
        timed.iter().sum::<f64>(),
        timed[DRAIN],
        timed[GLOBAL],
        timed[OTHER],
        in_ms.iter().sum::<f64>(),
        in_ms[DRAIN],
        in_ms[GLOBAL],
        in_ms[OTHER],
        longest[DRAIN],
        longest[GLOBAL],
        longest[OTHER],
        per(counts[STRETCHES]),
        if frames > 0.0 { ms(counts[STRETCH_TICKS]) / frames } else { 0.0 },
        per(counts[UNDER_20]),
        per(counts[UNDER_100]),
        per(counts[NOT_TIMED]),
        per(counts[BAD]),
    )
}

/// With the `barriers:` line (`super::totals::line`): the `gpu barriers:`
/// line of the sums since the last, which start again.
pub(crate) fn line(secs: f64, frames: f64) {
    if !on() {
        return;
    }
    let counts: [u64; SUMS] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    tracing::info!("{}", line_of(&counts, secs, frames, hz()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_adds_its_calls_and_the_stretches_between_them() {
        // 1 MHz: a tick is a microsecond.
        let t = [100, 110, 125, 130, 300, 305, 900, 899];
        let kinds = [DRAIN as u8, GLOBAL as u8, DRAIN as u8, OTHER as u8];
        let mut c = [0u64; SUMS];
        add(&t, &kinds, 1_000_000, &mut c);
        assert_eq!(c[TIMED + DRAIN], 2);
        assert_eq!(c[TIMED + GLOBAL], 1);
        assert_eq!(c[TIMED + OTHER], 0, "a pair that went back is not counted");
        assert_eq!(c[BAD], 1);
        assert_eq!(c[TICKS + DRAIN], 10 + 5);
        assert_eq!(c[LONGEST + DRAIN], 10);
        assert_eq!(c[STRETCHES], 2);
        assert_eq!(c[STRETCH_TICKS], 15 + 170);
        assert_eq!(c[UNDER_20], 1);
        assert_eq!(c[UNDER_100], 1);
    }

    #[test]
    fn the_line_is_per_frame() {
        let mut c = [0u64; SUMS];
        c[TIMED + DRAIN] = 900;
        c[TICKS + DRAIN] = 9_000_000;
        c[STRETCHES] = 100;
        let line = line_of(&c, 10.0, 10.0, 1_000_000_000);
        assert!(line.contains("timed calls=90.0 (drain=90.0 global=0.0 other=0.0) ms in them=0.900"), "{line}");
        assert!(line.contains("stretches=10.0"), "{line}");
    }

    #[test]
    fn kinds_follow_the_widest_sync() {
        let g = |sync| Global { sync, access: [0, 0] };
        assert_eq!(kind(&[g([SYNC_ALL, 0x200])], &[]), DRAIN);
        assert_eq!(kind(&[g([0x80, 0x200])], &[]), GLOBAL);
        assert_eq!(kind(&[], &[]), OTHER);
        assert_eq!(kind_of_syncs([[0x80, 0x1]].into_iter()), DRAIN);
        assert_eq!(kind_of_syncs([[0x80, 0x200]].into_iter()), OTHER);
    }
}
