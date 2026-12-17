//! Always-on counts of the barriers the host is given and of where they
//! come from, said once in about ten seconds as the `barriers:` info line,
//! per frame ([`line`]). Measurement only: nothing here changes a barrier.
//!
//! A count is kept in the counting thread's own cells and added to the
//! shared atomics every [`FLUSH_EVERY`] events (and when the thread ends),
//! so the recording threads do not share a cache line per barrier call. A
//! line may miss the last few events of a thread; they are in the next.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// The host's enhanced `Barrier` calls (`super::record`,
// `super::record_buffers`), every one the layer makes.
/// `Barrier` calls.
pub(crate) const CALLS: usize = 0;
/// Calls with an entry whose SyncBefore or SyncAfter has ALL.
pub(crate) const DRAIN_CALLS: usize = 1;
/// Groups of global, texture and buffer barriers.
pub(crate) const GROUPS_GLOBAL: usize = 2;
pub(crate) const GROUPS_TEXTURE: usize = 3;
pub(crate) const GROUPS_BUFFER: usize = 4;
/// Global, texture and buffer barriers.
pub(crate) const GLOBALS: usize = 5;
pub(crate) const TEXTURES: usize = 6;
pub(crate) const BUFFERS: usize = 7;
/// Entries with ALL in SyncBefore or SyncAfter (full drains); with ALL in
/// SyncBefore; with ALL in SyncAfter.
pub(crate) const ALL_EITHER: usize = 8;
pub(crate) const ALL_BEFORE: usize = 9;
pub(crate) const ALL_AFTER: usize = 10;
/// Global barriers ALL / COMMON to ALL / COMMON (`super::FULL`).
pub(crate) const FULL_GLOBALS: usize = 11;
// The title's enhanced `Barrier` calls (`super::title_groups`), as the
// title passed them.
/// Calls.
pub(crate) const TITLE_CALLS: usize = 12;
/// Groups of buffer barriers, of texture barriers, and the rest (global,
/// of an unknown type, unreadable): each of the rest becomes `FULL`.
pub(crate) const TITLE_GROUPS_BUFFER: usize = 13;
pub(crate) const TITLE_GROUPS_TEXTURE: usize = 14;
pub(crate) const TITLE_GROUPS_OTHER: usize = 15;
/// Buffer and texture entries.
pub(crate) const TITLE_BUFFERS: usize = 16;
pub(crate) const TITLE_TEXTURES: usize = 17;
/// Entries the title gave ALL in SyncBefore or SyncAfter.
pub(crate) const TITLE_ASKED_ALL: usize = 18;
/// Global barriers (one per buffer entry, deduplicated) and texture
/// barriers the calls pass on.
pub(crate) const TITLE_PASSED_GLOBALS: usize = 19;
pub(crate) const TITLE_PASSED_TEXTURES: usize = 20;
/// Buffer entries dropped (SyncBefore or SyncAfter NONE).
pub(crate) const TITLE_DROPPED: usize = 21;
/// Texture entries not passed: no host texture.
pub(crate) const TITLE_NO_HOST: usize = 22;
/// Kept globals widened for the clamp's read (`Read::widen`).
pub(crate) const WIDENED_INDIRECT: usize = 23;
/// Kept globals whose access pair D3D12 refuses, widened to COMMON
/// (`Read::host_access`).
pub(crate) const WIDENED_REFUSED: usize = 24;
// Other sources of the host's barriers.
/// The title's pipeline syncs (`super::sync_wait`): one `FULL` each.
pub(crate) const SYNCS: usize = 25;
/// Legacy-state transitions of title textures recorded as texture
/// barriers SYNC_ALL to SYNC_ALL (`super::title_transition`).
pub(crate) const LEGACY_TRANSITIONS: usize = 26;
/// Waits of the layer's own (`super::wait`, `super::wait_for_copy`,
/// `super::clamp_after`, `super::card_copy_before` / `_after`): entries.
pub(crate) const HOST_WAITS: usize = 27;
/// Texture barriers of the layer's own (`super::record_textures`).
pub(crate) const HOST_TRANSITIONS: usize = 28;
// The title's legacy `ResourceBarrier` calls (`crate::list` `barrier`).
/// Calls and their barriers.
pub(crate) const LEGACY_CALLS: usize = 29;
pub(crate) const LEGACY_ENTRIES: usize = 30;
/// The host `ResourceBarrier` calls they make (UAV, aliasing, the wait for
/// buffers' shader writes) and their barriers.
pub(crate) const LEGACY_HOST_CALLS: usize = 31;
pub(crate) const LEGACY_HOST_ENTRIES: usize = 32;
// The default-off switches' work (`crate::perf_flags`).
/// `VODKA_COPY_RUNS` (`super::runs`): waits around copies on the card not
/// made (each would have been a `Barrier` call of its own); runs ended (one
/// wait each); of those, ended early by a copy whose ranges met the run's.
pub(crate) const RUN_SKIPPED: usize = 33;
pub(crate) const RUN_ENDED: usize = 34;
pub(crate) const RUN_ENDED_MET: usize = 35;
/// `VODKA_COPIES_ON_GRAPHICS`: copy-queue sends made on the graphics queue
/// (`crate::host::Host::copy_send`).
pub(crate) const GRAPHICS_COPY_SENDS: usize = 36;
/// Waits a host queue was given for the copy queue
/// (`crate::host::Host::behind_copies`), with the switch or without.
pub(crate) const COPY_QUEUE_WAITS: usize = 37;
/// `VODKA_BARRIER_DROP` (`crate::perf_flags::barrier_drop`): title buffer
/// entries dropped; kept as ordering indirect arguments, as copy or
/// resolve, as ray tracing; title texture entries dropped; legacy UAV
/// barriers dropped.
pub(crate) const DROP_BUFFER: usize = 38;
pub(crate) const DROP_KEPT_INDIRECT: usize = 39;
pub(crate) const DROP_KEPT_COPY: usize = 40;
pub(crate) const DROP_KEPT_RT: usize = 41;
pub(crate) const DROP_TEXTURE: usize = 42;
pub(crate) const DROP_LEGACY_UAV: usize = 43;
/// Adjacency of the host's calls (counted with `VODKA_BARRIER_JOIN` or
/// without): waits of the layer's own recorded right behind queued title
/// barriers (`super::wait`, `super::wait_for_copy`); card-copy waits
/// recorded while title barriers stay queued; title calls queued right
/// behind such a wait with nothing between; title calls the queue split
/// (textures queued, global entries next); and with the switch, the waits
/// and split title calls joined, the bridging global barriers added,
/// and joins refused (a split, discard or no-access entry).
pub(crate) const JOIN_WAIT_BEHIND_TITLE: usize = 44;
pub(crate) const JOIN_CARD_WAIT_QUEUED: usize = 45;
pub(crate) const JOIN_TITLE_BEHIND_WAIT: usize = 46;
pub(crate) const JOIN_TITLE_SPLIT: usize = 47;
pub(crate) const JOIN_WAITS: usize = 48;
pub(crate) const JOIN_TITLES: usize = 49;
pub(crate) const JOIN_BRIDGES: usize = 50;
pub(crate) const JOIN_REFUSED: usize = 51;
/// The b33d proof (`super::join` `check`, diagnostics builds): joins
/// checked and failed.
pub(crate) const JOIN_CHECKED: usize = 52;
pub(crate) const JOIN_CHECK_FAILED: usize = 53;
/// b33b: waits behind queued title barriers with texture entries (not
/// joined), and joins dropped for breaking D3D12's basic rules (must be 0).
pub(crate) const JOIN_WAIT_TEXTURES: usize = 54;
pub(crate) const JOIN_INVALID: usize = 55;
/// b35, always counted: the title's indirect executions (`crate::draw`
/// `execute_indirect`), the host ExecuteIndirect calls made of them, those
/// with a count buffer, the mesh ones; executions with the state of the one
/// before on the same list and nothing recorded between (`same`), of them
/// reading the records right behind the one before's (`adjacent`); runs
/// of such executions reaching 2, 5 and 17; and `VODKA_KNOCK` executions
/// knocked out and not (no scissors to empty).
pub(crate) const IND_EXECS: usize = 56;
pub(crate) const IND_EI_CALLS: usize = 57;
pub(crate) const IND_WITH_COUNT: usize = 58;
pub(crate) const IND_MESH: usize = 59;
pub(crate) const IND_SAME: usize = 60;
pub(crate) const IND_ADJACENT: usize = 61;
pub(crate) const IND_RUNS2: usize = 62;
pub(crate) const IND_RUNS5: usize = 63;
pub(crate) const IND_RUNS17: usize = 64;
pub(crate) const KNOCKED: usize = 65;
pub(crate) const KNOCK_NOT_APPLIED: usize = 66;
/// b36, always counted: indirect mesh executions against the one before on
/// the same list (`crate::draw` `mesh_census`), and direct mesh dispatches.
pub(crate) const M_FIRST: usize = 67;
pub(crate) const M_PAIRS: usize = 68;
pub(crate) const M_BETWEEN: usize = 69;
pub(crate) const M_BETWEEN_BARRIERS: usize = 70;
pub(crate) const M_BETWEEN_TITLE: usize = 71;
pub(crate) const M_BETWEEN_OWN: usize = 72;
pub(crate) const M_OWN_CMDS: usize = 73;
pub(crate) const M_QUIET: usize = 74;
pub(crate) const M_DIFF_PIPE: usize = 75;
pub(crate) const M_DIFF_ROOTSIG: usize = 76;
pub(crate) const M_DIFF_HEAPS: usize = 77;
pub(crate) const M_DIFF_FIXED: usize = 78;
pub(crate) const M_DIFF_TABLES: usize = 79;
pub(crate) const M_SBR: usize = 80;
pub(crate) const M_IDENTICAL: usize = 81;
pub(crate) const M_PIPE_ONLY: usize = 82;
pub(crate) const M_CONST_PAIRS: usize = 83;
pub(crate) const M_CONST_DWORDS: usize = 84;
pub(crate) const M_DESC_PAIRS: usize = 85;
pub(crate) const M_DESC_COUNT: usize = 86;
pub(crate) const M_SAME_BUFFER: usize = 87;
pub(crate) const M_CONTIGUOUS: usize = 88;
pub(crate) const M_MONOTONIC: usize = 89;
pub(crate) const M_FIXED_STRIDE: usize = 90;
pub(crate) const M_RUNS2: usize = 91;
pub(crate) const M_RUNS5: usize = 92;
pub(crate) const M_RUNS17: usize = 93;
pub(crate) const M_PRUNS2: usize = 94;
pub(crate) const M_PRUNS5: usize = 95;
pub(crate) const M_PRUNS17: usize = 96;
pub(crate) const DIRECT_MESH: usize = 97;
pub(crate) const COUNTERS: usize = 98;

/// The longest `same_but_root` run, and the longest run also letting the
/// pipeline change, since the line before.
pub(crate) static M_LONGEST: AtomicU64 = AtomicU64::new(0);
pub(crate) static M_PLONGEST: AtomicU64 = AtomicU64::new(0);

/// The longest run of same-state indirect executions since the line before.
pub(crate) static IND_LONGEST: AtomicU64 = AtomicU64::new(0);

static TOTAL: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Events a thread counts before it adds its cells to [`TOTAL`].
const FLUSH_EVERY: u32 = 64;

struct Local {
    counts: [Cell<u64>; COUNTERS],
    events: Cell<u32>,
}

impl Local {
    fn flush(&self) {
        for (cell, total) in self.counts.iter().zip(&TOTAL) {
            let n = cell.replace(0);
            if n != 0 {
                total.fetch_add(n, Relaxed);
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
    static LOCAL: Local = const {
        Local { counts: [const { Cell::new(0) }; COUNTERS], events: Cell::new(0) }
    };
}

/// One event: each `(counter, n)` added.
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

/// SyncBefore and SyncAfter: whether each has ALL.
#[inline]
pub(crate) fn drains(sync: [u32; 2]) -> [bool; 2] {
    sync.map(|s| s & super::SYNC_ALL != 0)
}

/// A host `Barrier` call of `globals`, `textures` and `buffers` (their
/// syncs) in `groups` groups of each kind.
#[inline]
pub(crate) fn host_call(
    groups: [u64; 3],
    globals: impl Iterator<Item = ([u32; 2], bool)>,
    textures: impl Iterator<Item = [u32; 2]>,
    buffers: impl Iterator<Item = [u32; 2]>,
) {
    let mut entries = [0u64; 3];
    let [mut either, mut before, mut after, mut full] = [0u64; 4];
    let mut tally = |sync: [u32; 2]| {
        let [b, a] = drains(sync);
        either += u64::from(b || a);
        before += u64::from(b);
        after += u64::from(a);
    };
    for (sync, is_full) in globals {
        entries[0] += 1;
        full += u64::from(is_full);
        tally(sync);
    }
    for sync in textures {
        entries[1] += 1;
        tally(sync);
    }
    for sync in buffers {
        entries[2] += 1;
        tally(sync);
    }
    add([
        (CALLS, 1),
        (DRAIN_CALLS, u64::from(either != 0)),
        (GROUPS_GLOBAL, groups[0]),
        (GROUPS_TEXTURE, groups[1]),
        (GROUPS_BUFFER, groups[2]),
        (GLOBALS, entries[0]),
        (TEXTURES, entries[1]),
        (BUFFERS, entries[2]),
        (ALL_EITHER, either),
        (ALL_BEFORE, before),
        (ALL_AFTER, after),
        (FULL_GLOBALS, full),
    ]);
}

/// The `barriers:` line of `counts` over `secs` seconds and `frames`
/// frames: everything per frame.
pub(crate) fn text(counts: &[u64; COUNTERS], secs: f64, frames: f64) -> String {
    let f = |i: usize| if frames > 0.0 { counts[i] as f64 / frames } else { 0.0 };
    let sum = |is: &[usize]| is.iter().map(|&i| f(i)).sum::<f64>();
    format!(
        "barriers: secs={secs:.1} frames={frames:.0} per frame: host Barrier calls={:.1} drain_calls={:.1} \
         groups={:.1} (global={:.1} texture={:.1} buffer={:.1}) entries={:.1} (global={:.1} texture={:.1} buffer={:.1}) \
         all_drains={:.1} (before={:.1} after={:.1} full_globals={:.1}) | title Barrier calls={:.1} groups={:.1} \
         (buffer={:.1} texture={:.1} other={:.1}) entries={:.1} (buffer={:.1} texture={:.1}) asked_all={:.1} \
         passed_global={:.1} passed_texture={:.1} dropped={:.1} no_host_texture={:.1} | from pipeline_syncs={:.1} \
         legacy_transitions={:.1} host_waits={:.1} host_transitions={:.1} widened_refused={:.1} widened_indirect={:.1} \
         | legacy ResourceBarrier calls={:.1} entries={:.1} host_calls={:.1} host_entries={:.1} \
         | copy_runs waits_skipped={:.1} runs_ended={:.1} ended_by_overlap={:.1} | copies_on_graphics sends={:.1} \
         | copy_queue_waits={:.1}",
        f(CALLS),
        f(DRAIN_CALLS),
        sum(&[GROUPS_GLOBAL, GROUPS_TEXTURE, GROUPS_BUFFER]),
        f(GROUPS_GLOBAL),
        f(GROUPS_TEXTURE),
        f(GROUPS_BUFFER),
        sum(&[GLOBALS, TEXTURES, BUFFERS]),
        f(GLOBALS),
        f(TEXTURES),
        f(BUFFERS),
        f(ALL_EITHER),
        f(ALL_BEFORE),
        f(ALL_AFTER),
        f(FULL_GLOBALS),
        f(TITLE_CALLS),
        sum(&[TITLE_GROUPS_BUFFER, TITLE_GROUPS_TEXTURE, TITLE_GROUPS_OTHER]),
        f(TITLE_GROUPS_BUFFER),
        f(TITLE_GROUPS_TEXTURE),
        f(TITLE_GROUPS_OTHER),
        sum(&[TITLE_BUFFERS, TITLE_TEXTURES]),
        f(TITLE_BUFFERS),
        f(TITLE_TEXTURES),
        f(TITLE_ASKED_ALL),
        f(TITLE_PASSED_GLOBALS),
        f(TITLE_PASSED_TEXTURES),
        f(TITLE_DROPPED),
        f(TITLE_NO_HOST),
        f(SYNCS),
        f(LEGACY_TRANSITIONS),
        f(HOST_WAITS),
        f(HOST_TRANSITIONS),
        f(WIDENED_REFUSED),
        f(WIDENED_INDIRECT),
        f(LEGACY_CALLS),
        f(LEGACY_ENTRIES),
        f(LEGACY_HOST_CALLS),
        f(LEGACY_HOST_ENTRIES),
        f(RUN_SKIPPED),
        f(RUN_ENDED),
        f(RUN_ENDED_MET),
        f(GRAPHICS_COPY_SENDS),
        f(COPY_QUEUE_WAITS),
    )
}

/// Called by the frame meter each second with that second's `frames`: the
/// `barriers:` info line ([`text`]) once in about ten seconds, of the counts
/// since the line before. The first call starts the count.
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
    if secs < 9.5 {
        *since = Some((then, counted));
        return;
    }
    *since = Some((now, 0.0));
    drop(since);
    let counts: [u64; COUNTERS] = std::array::from_fn(|i| TOTAL[i].swap(0, Relaxed));
    let f = |i: usize| if counted > 0.0 { counts[i] as f64 / counted } else { 0.0 };
    let drop = if crate::perf_flags::barrier_drop() == 0 {
        String::new()
    } else {
        format!(
            " | barrier_drop level={} dropped_buffer={:.1} kept_indirect={:.1} kept_copy={:.1} kept_rt={:.1} \
             dropped_texture={:.1} dropped_legacy_uav={:.1}",
            crate::perf_flags::barrier_drop(),
            f(DROP_BUFFER),
            f(DROP_KEPT_INDIRECT),
            f(DROP_KEPT_COPY),
            f(DROP_KEPT_RT),
            f(DROP_TEXTURE),
            f(DROP_LEGACY_UAV),
        )
    };
    tracing::info!(
        "{}{drop} | join on={} wait_behind_title={:.1} of_them_with_textures={:.1} card_wait_title_queued={:.1} title_behind_wait={:.1} \
         title_split={:.1} joined_waits={:.1} joined_titles={:.1} bridges={:.1} refused={:.1} invalid={} checked={:.1} check_failed={}",
        text(&counts, secs, counted),
        u8::from(crate::perf_flags::barrier_join()),
        f(JOIN_WAIT_BEHIND_TITLE),
        f(JOIN_WAIT_TEXTURES),
        f(JOIN_CARD_WAIT_QUEUED),
        f(JOIN_TITLE_BEHIND_WAIT),
        f(JOIN_TITLE_SPLIT),
        f(JOIN_WAITS),
        f(JOIN_TITLES),
        f(JOIN_BRIDGES),
        f(JOIN_REFUSED),
        counts[JOIN_INVALID],
        f(JOIN_CHECKED),
        counts[JOIN_CHECK_FAILED],
    );
    let census = crate::perf_flags::indirect_census();
    if census || crate::perf_flags::knock() != 0 {
    tracing::info!(
        "indirect: per frame: executions={:.1} ExecuteIndirect calls={:.1} with_count={:.1} mesh={:.1} same_state={:.1} adjacent={:.1} runs>=2={:.1} runs>=5={:.1} runs>=17={:.1} longest_run={} | knock={} knocked={:.1} not_knocked={:.1}",
        f(IND_EXECS),
        f(IND_EI_CALLS),
        f(IND_WITH_COUNT),
        f(IND_MESH),
        f(IND_SAME),
        f(IND_ADJACENT),
        f(IND_RUNS2),
        f(IND_RUNS5),
        f(IND_RUNS17),
        IND_LONGEST.swap(0, Relaxed),
        crate::perf_flags::knock(),
        f(KNOCKED),
        f(KNOCK_NOT_APPLIED),
    );
    }
    if census {
    tracing::info!(
        "indirect mesh: per frame: first_on_list={:.1} pairs={:.1} | between: any={:.1} title_barriers={:.1} title_ops={:.1} own={:.1} own_cmds={:.1} | nothing_between={:.1} differ: pipeline={:.1} root_sig={:.1} heaps={:.1} fixed={:.1} tables={:.1} | same_but_root={:.1} identical={:.1} pipeline_only={:.1} const_pairs={:.1} const_dwords={:.1} rootview_pairs={:.1} rootviews={:.1} | records: same_buffer={:.1} contiguous={:.1} monotonic={:.1} fixed_stride={:.1} | runs>=2={:.1} >=5={:.1} >=17={:.1} longest={} | with_pipeline_change runs>=2={:.1} >=5={:.1} >=17={:.1} longest={} | direct_mesh={:.1}",
        f(M_FIRST),
        f(M_PAIRS),
        f(M_BETWEEN),
        f(M_BETWEEN_BARRIERS),
        f(M_BETWEEN_TITLE),
        f(M_BETWEEN_OWN),
        f(M_OWN_CMDS),
        f(M_QUIET),
        f(M_DIFF_PIPE),
        f(M_DIFF_ROOTSIG),
        f(M_DIFF_HEAPS),
        f(M_DIFF_FIXED),
        f(M_DIFF_TABLES),
        f(M_SBR),
        f(M_IDENTICAL),
        f(M_PIPE_ONLY),
        f(M_CONST_PAIRS),
        f(M_CONST_DWORDS),
        f(M_DESC_PAIRS),
        f(M_DESC_COUNT),
        f(M_SAME_BUFFER),
        f(M_CONTIGUOUS),
        f(M_MONOTONIC),
        f(M_FIXED_STRIDE),
        f(M_RUNS2),
        f(M_RUNS5),
        f(M_RUNS17),
        M_LONGEST.swap(0, Relaxed),
        f(M_PRUNS2),
        f(M_PRUNS5),
        f(M_PRUNS17),
        M_PLONGEST.swap(0, Relaxed),
        f(DIRECT_MESH),
    );
    }
    super::gputime::line(secs, counted);
    super::census::line(secs, counted, if counted > 0.0 { counts[CALLS] as f64 / counted } else { 0.0 });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_each_count_per_frame() {
        let mut counts = [0u64; COUNTERS];
        for (i, n) in counts.iter_mut().enumerate() {
            *n = (i as u64 + 1) * 10;
        }
        let line = text(&counts, 10.04, 10.0);
        assert_eq!(
            line,
            "barriers: secs=10.0 frames=10 per frame: host Barrier calls=1.0 drain_calls=2.0 \
             groups=12.0 (global=3.0 texture=4.0 buffer=5.0) entries=21.0 (global=6.0 texture=7.0 buffer=8.0) \
             all_drains=9.0 (before=10.0 after=11.0 full_globals=12.0) | title Barrier calls=13.0 groups=45.0 \
             (buffer=14.0 texture=15.0 other=16.0) entries=35.0 (buffer=17.0 texture=18.0) asked_all=19.0 \
             passed_global=20.0 passed_texture=21.0 dropped=22.0 no_host_texture=23.0 | from pipeline_syncs=26.0 \
             legacy_transitions=27.0 host_waits=28.0 host_transitions=29.0 widened_refused=25.0 widened_indirect=24.0 \
             | legacy ResourceBarrier calls=30.0 entries=31.0 host_calls=32.0 host_entries=33.0 \
             | copy_runs waits_skipped=34.0 runs_ended=35.0 ended_by_overlap=36.0 | copies_on_graphics sends=37.0 \
             | copy_queue_waits=38.0"
        );
    }

    #[test]
    fn no_frames_says_zero() {
        let line = text(&[7; COUNTERS], 9.6, 0.0);
        assert!(line.starts_with("barriers: secs=9.6 frames=0 per frame: host Barrier calls=0.0 "), "{line}");
    }

    #[test]
    fn a_call_counts_its_groups_entries_and_drains() {
        use super::super::SYNC_ALL;
        const SHADE: u32 = 0x1000;
        LOCAL.with(Local::flush);
        let before: [u64; COUNTERS] = std::array::from_fn(|i| TOTAL[i].load(Relaxed));
        host_call(
            [1, 1, 0],
            [([SYNC_ALL, SYNC_ALL], true), ([SHADE, SHADE], false)].into_iter(),
            [[SHADE, SYNC_ALL]].into_iter(),
            std::iter::empty(),
        );
        LOCAL.with(Local::flush);
        let d = |i: usize| TOTAL[i].load(Relaxed) - before[i];
        // Other tests may count in parallel only through their own threads'
        // cells, flushed after 64 events; this thread's are exact here.
        assert!(d(CALLS) >= 1 && d(GLOBALS) >= 2 && d(TEXTURES) >= 1);
        assert!(d(ALL_EITHER) >= 2 && d(ALL_BEFORE) >= 1 && d(ALL_AFTER) >= 2 && d(FULL_GLOBALS) >= 1);
    }
}
