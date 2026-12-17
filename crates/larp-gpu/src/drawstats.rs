//! b38: the `per-draw:` line every ~5 s, and the `mesh epoch:` line with
//! `VODKA_MESH_EPOCH_CHECK=1` (`crate::perf_flags::mesh_epoch_check`).
//!
//! Always counted (thread-local adds): the promoted-stage cache's lookups,
//! hits and misses (and misses of a stage whose entry the last epoch change
//! dropped, when only the indirect epoch had moved), and the indirect
//! epoch's advances by cause. With `VODKA_DRAW_STATS=1`
//! (`crate::perf_flags::draw_stats`) also: transient and persistent table
//! lists (`crate::draw` `stand`) that stood, were built again (and of
//! those, built from a prior fill whose every entry was carried), entries
//! carried and found anew; binds whose list, view heap, live serial,
//! refresh key, indirect epoch and stage sequence are the bind before's;
//! indirect executions whose arguments' host copy is the one before's;
//! promoted bundles from the cache, made, and views copied for them.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) const STAGE_LOOKUPS: usize = 0;
pub(crate) const STAGE_HITS: usize = 1;
pub(crate) const STAGE_MISSES: usize = 2;
pub(crate) const STAGE_MISS_EPOCH: usize = 3;
/// Every advance of a list's indirect epoch, and of them: after an
/// indirect or direct mesh execution, after a dispatch (indirect or
/// direct), after a storing draw (indirect, or the bind of a draw that
/// writes buffers); and indirect mesh executions that did not advance it
/// (`VODKA_MESH_EPOCH`).
pub(crate) const EPOCH_ALL: usize = 4;
pub(crate) const EPOCH_MESH: usize = 5;
pub(crate) const EPOCH_DISPATCH: usize = 6;
pub(crate) const EPOCH_STORE_DRAW: usize = 7;
pub(crate) const EPOCH_MESH_SKIPPED: usize = 8;
/// `VODKA_MESH_EPOCH_CHECK`: promoted-stage hits the old rule would have
/// missed, made anew and compared (same, different, not comparable: a
/// result not steady); hits of the SRV pad, fed pad and constant raw-SRV
/// caches the old rule would have missed (their results are fresh copies or
/// slots, not comparable by value).
pub(crate) const CHECK_STAGE_SAME: usize = 9;
pub(crate) const CHECK_STAGE_DIFFERENT: usize = 10;
pub(crate) const CHECK_STAGE_UNCHECKED: usize = 11;
pub(crate) const CHECK_PAD_SAVED: usize = 12;
pub(crate) const CHECK_FED_PAD_SAVED: usize = 13;
pub(crate) const CHECK_RAW_SAVED: usize = 14;
/// `VODKA_DRAW_STATS`.
pub(crate) const STAND_CALLS: usize = 15;
pub(crate) const STAND_STOOD: usize = 16;
pub(crate) const STAND_BUILT: usize = 17;
pub(crate) const STAND_IDENTICAL: usize = 18;
pub(crate) const STAND_ENTRIES: usize = 19;
pub(crate) const STAND_CARRIED: usize = 20;
pub(crate) const BINDS: usize = 21;
pub(crate) const BINDS_SAME_TUPLE: usize = 22;
pub(crate) const EIS: usize = 23;
pub(crate) const EIS_SAME_ARGS: usize = 24;
pub(crate) const BUNDLES_CACHED: usize = 25;
pub(crate) const BUNDLES_MADE: usize = 26;
pub(crate) const BUNDLE_VIEWS: usize = 27;
/// `HostHeap::raw_at` views made, and of them, ones whose (buffer, offset,
/// length) a view made earlier in the same list on this thread already had
/// (a lower bound: a list translated across threads counts on each alone).
const RAW_VIEWS: usize = 28;
const RAW_REPEATS: usize = 29;
const COUNTERS: usize = 30;

static TOTAL: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
const FLUSH_EVERY: u32 = 256;

struct Local {
    counts: [Cell<u64>; COUNTERS],
    events: Cell<u32>,
}

impl Local {
    fn flush(&self) {
        for (c, t) in self.counts.iter().zip(&TOTAL) {
            let n = c.replace(0);
            if n != 0 {
                t.fetch_add(n, Relaxed);
            }
        }
        self.events.set(0);
    }
}

impl Drop for Local {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTERS], events: Cell::new(0) } };
}

thread_local! {
    /// The list (`HostList::id`, fresh at each reset) whose raw views
    /// [`raw_view`] has seen on this thread, and those views.
    static RAW_SEEN: std::cell::RefCell<(u64, std::collections::HashSet<(usize, u64, u64)>)> =
        std::cell::RefCell::new((0, std::collections::HashSet::new()));
}

/// `VODKA_DRAW_STATS`: a raw buffer view of `len` bytes of `buffer` from
/// `offset` made for list `list` (`HostList::id`).
#[inline]
pub(crate) fn raw_view(list: u64, buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, offset: u64, len: u64) {
    if crate::perf_flags::draw_stats() {
        use windows::core::Interface;
        raw_view_seen(list, buffer.as_raw() as usize, offset, len);
    }
}

#[cold]
fn raw_view_seen(list: u64, buffer: usize, offset: u64, len: u64) {
    let repeat = RAW_SEEN
        .try_with(|seen| {
            let mut seen = seen.borrow_mut();
            if seen.0 != list {
                seen.0 = list;
                seen.1.clear();
            }
            !seen.1.insert((buffer, offset, len))
        })
        .unwrap_or(false);
    add([(RAW_VIEWS, 1), (RAW_REPEATS, u64::from(repeat))]);
}

/// Adds each `(counter, n)`.
#[inline]
pub(crate) fn add<const K: usize>(counts: [(usize, u64); K]) {
    let _ = LOCAL.try_with(|local| {
        for (c, n) in counts {
            let cell = &local.counts[c];
            cell.set(cell.get().wrapping_add(n));
        }
        let events = local.events.get() + 1;
        if events >= FLUSH_EVERY {
            local.flush();
        } else {
            local.events.set(events);
        }
    });
}

/// Called by the frame meter each second with that second's `frames`: the
/// lines once in about five seconds.
pub(crate) fn line(frames: f64) {
    static SINCE: std::sync::Mutex<Option<(std::time::Instant, f64)>> = std::sync::Mutex::new(None);
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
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
    let f = |i: usize| if counted > 0.0 { c[i] as f64 / counted } else { 0.0 };
    let other = c[EPOCH_ALL].saturating_sub(c[EPOCH_MESH] + c[EPOCH_DISPATCH] + c[EPOCH_STORE_DRAW]);
    let per = |n: u64| if counted > 0.0 { n as f64 / counted } else { 0.0 };
    let mut text = format!(
        "per-draw: secs={secs:.1} frames={counted:.0} per frame: promoted stage cache lookups={:.1} hits={:.1} misses={:.1} \
         misses_after_epoch={:.1} | indirect epoch advances={:.1} (mesh={:.1} dispatch={:.1} storing_draw={:.1} \
         barrier_or_other={:.1}) mesh_not_advanced={:.1} | mesh_epoch={}",
        f(STAGE_LOOKUPS),
        f(STAGE_HITS),
        f(STAGE_MISSES),
        f(STAGE_MISS_EPOCH),
        f(EPOCH_ALL),
        f(EPOCH_MESH),
        f(EPOCH_DISPATCH),
        f(EPOCH_STORE_DRAW),
        per(other),
        f(EPOCH_MESH_SKIPPED),
        u8::from(crate::perf_flags::mesh_epoch()),
    );
    if crate::perf_flags::draw_stats() {
        text.push_str(&format!(
            " | tables: stand calls={:.1} stood={:.1} built={:.1} identical_to_prior={:.1} entries={:.1} carried={:.1} \
             found_anew={:.1} | binds={:.1} same_tuple={:.1} | indirect={:.1} same_args_copy={:.1} | promoted bundles \
             cached={:.1} made={:.1} views_copied={:.1} | raw views made={:.1} same_in_list={:.1} ({:.0}%)",
            f(STAND_CALLS),
            f(STAND_STOOD),
            f(STAND_BUILT),
            f(STAND_IDENTICAL),
            f(STAND_ENTRIES),
            f(STAND_CARRIED),
            per(c[STAND_ENTRIES].saturating_sub(c[STAND_CARRIED])),
            f(BINDS),
            f(BINDS_SAME_TUPLE),
            f(EIS),
            f(EIS_SAME_ARGS),
            f(BUNDLES_CACHED),
            f(BUNDLES_MADE),
            f(BUNDLE_VIEWS),
            f(RAW_VIEWS),
            f(RAW_REPEATS),
            if c[RAW_VIEWS] > 0 { 100.0 * c[RAW_REPEATS] as f64 / c[RAW_VIEWS] as f64 } else { 0.0 },
        ));
    }
    text.push_str(crate::abflip::tag());
    tracing::info!("{text}");
    if crate::perf_flags::mesh_epoch_check() {
        tracing::info!(
            "mesh epoch: secs={secs:.1} hits_saved={} mismatches={} (promoted stage: same={} different={} \
             not_comparable={}; srv_pad hits_saved={} fed_pad hits_saved={} constant_raw_srv hits_saved={}, the last \
             three not comparable by value)",
            c[CHECK_STAGE_SAME] + c[CHECK_STAGE_DIFFERENT] + c[CHECK_PAD_SAVED] + c[CHECK_FED_PAD_SAVED] + c[CHECK_RAW_SAVED],
            c[CHECK_STAGE_DIFFERENT],
            c[CHECK_STAGE_SAME],
            c[CHECK_STAGE_DIFFERENT],
            c[CHECK_STAGE_UNCHECKED],
            c[CHECK_PAD_SAVED],
            c[CHECK_FED_PAD_SAVED],
            c[CHECK_RAW_SAVED],
        );
    }
}
