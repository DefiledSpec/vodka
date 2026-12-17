//! `VODKA_GPU_RANK` (`crate::perf_flags::gpu_rank`, default off): which
//! pipelines and which title lists take the card's time, as a `gpu rank:`
//! block in the log every ~10 s ([`report`]).
//!
//! One frame in N is sampled (`VODKA_GPU_RANK=1`: 16; `=<n>`: n; `=all`:
//! every frame). In a sampled frame each title list is cut into segments
//! at its title barrier calls (the layer's batches of them,
//! `HostList::flush_pending_barriers`): a GPU timestamp goes behind the
//! batch when work was recorded since the last one, one ahead of the
//! list's first draw or dispatch and one at its close. On NVIDIA a barrier
//! call drains the card, so a timestamp behind one is written when
//! everything ahead of it has run: a segment's time is its work and the
//! drain at its end. The time is split among the pipelines the segment's
//! draws and dispatches used, by their number (an indirect execution
//! counts once). Segments with no draw or dispatch (the layer's copies and
//! waits between two barrier calls) are summed apart. In the other frames
//! a list takes only its first and last timestamp: the summary sets the
//! lists' time per frame in plain frames beside that of sampled frames,
//! which is what the segment timestamps cost.
//!
//! Each segment keeps its draws, dispatches, indirect executions and
//! barrier batches. The summary gives: the pipelines by time; segments by
//! size (under 20 us, 20 to 100 us, over 100 us); the title lists by time
//! (by their place in the frame: title queue, submission and list, as
//! `crate::gpuprofile` names them, the stand-in for passes: the title
//! issues no PIX markers the layer sees) with their sizes and heaviest
//! pipeline; and the longest single segments with their pipelines.
//!
//! Pipelines are named as the layer names them: their shaders, by stage
//! and hash (`[vertex <hash>, pixel <hash>]`), the stems of
//! `LARP_SHADER_SAVE`'s and `shader-replace`'s files (`<hash>.<stage>`).
//!
//! The timestamps go into a query heap of the list's own and are copied
//! to a read-back buffer at its close, read when its flight lands. At most
//! [`MOST_STAMPS`] a recording: past that, the rest of the list is one
//! segment (counted as capped). Costs: in sampled frames a lock per draw
//! and dispatch on the recording threads and a timestamp per barrier batch
//! with work before it; two timestamps a list otherwise.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::host::HostList;

/// Whether the ranking runs.
#[inline(always)]
pub(crate) fn on() -> bool {
    crate::perf_flags::gpu_rank() != 0
}

/// Timestamps a list's recording takes at most.
const MOST_STAMPS: u32 = 2048;
/// Lines of the pipelines' ranking.
const TOP: usize = 20;
/// Lines of the lists' ranking and of the longest segments.
const TOP_LISTS: usize = 12;
const TOP_SEGMENTS: usize = 10;
/// Lines of the dispatch pipelines' ranking.
const TOP_DISPATCH: usize = 10;
const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a segment recorded: the pipelines its draws and dispatches used
/// (pipeline, draws, dispatches), its indirect executions and barrier
/// batches.
#[derive(Default)]
struct Segment {
    uses: smallvec::SmallVec<[(Arc<str>, u32, u32); 4]>,
    indirect: u32,
    /// Of the dispatches, indirect ones (b37).
    indirect_dispatches: u32,
    barriers: u32,
}

impl Segment {
    fn counts(&self) -> (u64, u64) {
        self.uses.iter().fold((0, 0), |(d, c), u| (d + u64::from(u.1), c + u64::from(u.2)))
    }
}

const UNDECIDED: u8 = 0;
const PLAIN: u8 = 1;
const SAMPLED: u8 = 2;

#[derive(Default)]
struct Inner {
    stamps: Option<(ID3D12QueryHeap, ID3D12Resource, usize)>,
    failed: bool,
    /// Timestamps written in this recording.
    written: u32,
    /// Segment `i`: from timestamp `i` to `i + 1` (sampled lists).
    segments: Vec<Segment>,
    /// Since the last timestamp.
    current: Segment,
    /// Timestamps the close copied out, and whether the list was sampled.
    closed: u32,
    closed_sampled: bool,
    capped: bool,
}

// SAFETY: the address is of a mapped buffer the struct owns.
unsafe impl Send for Inner {}

/// What a host list holds for the ranking (`HostList::rank`).
#[derive(Default)]
pub(crate) struct OnList {
    /// [`UNDECIDED`], [`PLAIN`] or [`SAMPLED`] for this recording.
    mode: AtomicU8,
    inner: Mutex<Inner>,
}

impl OnList {
    /// For a list opened again.
    pub(crate) fn reset(&self) {
        if !on() {
            return;
        }
        self.mode.store(UNDECIDED, Relaxed);
        let mut s = lock(&self.inner);
        s.written = 0;
        s.segments.clear();
        s.current = Segment::default();
        s.closed = 0;
        s.capped = false;
    }
}

fn stamps() -> Option<(ID3D12QueryHeap, ID3D12Resource, usize)> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(MOST_STAMPS) * 8,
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
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: MOST_STAMPS, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some((heap?, back?, at as usize))
}

/// Writes the next timestamp into `list`; `false`: none (no heap).
fn stamp(list: &HostList, s: &mut Inner) -> bool {
    if s.stamps.is_none() {
        if s.failed {
            return false;
        }
        s.stamps = stamps();
        if s.stamps.is_none() {
            s.failed = true;
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!("gpu rank (VODKA_GPU_RANK): no timestamp heap; lists are not ranked"));
            return false;
        }
    }
    let Some((heap, ..)) = &s.stamps else {
        return false;
    };
    // SAFETY: an open list and its own heap, at a place of it.
    unsafe { list.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, s.written) };
    s.written += 1;
    true
}

/// Whether the frame being recorded is sampled.
fn sampled_frame() -> bool {
    let every = u64::from(crate::perf_flags::gpu_rank().max(1));
    crate::gpuprofile::frame_number() % every == 0
}

/// A title draw (`compute`: dispatch) with the pipeline named `name` is
/// about to be recorded into `list`.
#[inline]
pub(crate) fn used(list: &HostList, name: &Arc<str>, compute: bool) {
    if !on() {
        return;
    }
    let rank = &list.rank;
    let mode = rank.mode.load(Relaxed);
    if mode == PLAIN {
        return;
    }
    let mut s = lock(&rank.inner);
    if mode == UNDECIDED {
        let sampled = sampled_frame();
        if !stamp(list, &mut s) {
            rank.mode.store(PLAIN, Relaxed);
            return;
        }
        rank.mode.store(if sampled { SAMPLED } else { PLAIN }, Relaxed);
        if !sampled {
            return;
        }
    }
    let (draw, dispatch) = if compute { (0, 1) } else { (1, 0) };
    // b37: a draw behind dispatches or a dispatch behind draws starts a
    // segment (so runs of dispatches are timed apart), while places last.
    let (draws, dispatches) = s.current.counts();
    if ((compute && draws > 0) || (!compute && dispatches > 0)) && s.written < MOST_STAMPS - 1 && stamp(list, &mut s) {
        let segment = std::mem::take(&mut s.current);
        s.segments.push(segment);
    }
    if let Some(u) = s.current.uses.iter_mut().find(|u| Arc::ptr_eq(&u.0, name) || *u.0 == **name) {
        u.1 += draw;
        u.2 += dispatch;
    } else {
        s.current.uses.push((Arc::clone(name), draw, dispatch));
    }
}

/// An indirect dispatch of the title's was recorded into `list` (b37).
#[inline]
pub(crate) fn indirect_dispatch(list: &HostList) {
    if !on() || list.rank.mode.load(Relaxed) != SAMPLED {
        return;
    }
    lock(&list.rank.inner).current.indirect_dispatches += 1;
}

/// An indirect execution of the title's was recorded into `list`.
#[inline]
pub(crate) fn indirect(list: &HostList) {
    if !on() || list.rank.mode.load(Relaxed) != SAMPLED {
        return;
    }
    lock(&list.rank.inner).current.indirect += 1;
}

/// A batch of title barriers was recorded into `list`: the segment since
/// the last timestamp ends behind it, if it has work.
#[inline]
pub(crate) fn boundary(list: &HostList) {
    if !on() || list.rank.mode.load(Relaxed) != SAMPLED {
        return;
    }
    let mut s = lock(&list.rank.inner);
    s.current.barriers += 1;
    if s.current.uses.is_empty() {
        return;
    }
    // One place stays for the close.
    if s.written >= MOST_STAMPS - 1 {
        s.capped = true;
        return;
    }
    if stamp(list, &mut s) {
        let segment = std::mem::take(&mut s.current);
        s.segments.push(segment);
    }
}

/// At the close of `list`, behind everything recorded into it: the last
/// segment's end, and the timestamps into the read-back buffer.
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    let mode = list.rank.mode.load(Relaxed);
    if mode == UNDECIDED {
        return;
    }
    let mut s = lock(&list.rank.inner);
    if s.written == 0 {
        return;
    }
    let sampled = mode == SAMPLED;
    if (!sampled || !s.current.uses.is_empty()) && stamp(list, &mut s) && sampled {
        let segment = std::mem::take(&mut s.current);
        s.segments.push(segment);
    }
    let n = s.written;
    if n < 2 {
        return;
    }
    let Some((heap, back, _)) = s.stamps.as_ref() else {
        return;
    };
    // SAFETY: an open list, its own heap (places 0..n written in this
    // recording) and read-back buffer, which holds them all.
    unsafe { list.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, n, back, 0) };
    s.closed = n;
    s.closed_sampled = sampled;
}

/// Time and counts of a set of segments.
#[derive(Default, Clone)]
struct Sum {
    ms: f64,
    draws: u64,
    dispatches: u64,
    indirect: u64,
    barriers: u64,
    segments: u64,
}

impl Sum {
    fn add(&mut self, ms: f64, s: &Segment) {
        self.ms += ms;
        self.segments += 1;
        self.indirect += u64::from(s.indirect);
        self.barriers += u64::from(s.barriers);
        for u in &s.uses {
            self.draws += u64::from(u.1);
            self.dispatches += u64::from(u.2);
        }
    }
}

/// Segment sizes: under 20 us, 20 to 100 us, over 100 us (count, ms).
#[derive(Default, Clone)]
struct Sizes([(u64, f64); 3]);

impl Sizes {
    fn add(&mut self, ms: f64) {
        let at = if ms < 0.020 {
            0
        } else if ms < 0.100 {
            1
        } else {
            2
        };
        self.0[at].0 += 1;
        self.0[at].1 += ms;
    }
}

/// A title list (its place in the frame) over the sampled frames.
#[derive(Default)]
struct ListSum {
    sum: Sum,
    sizes: Sizes,
    by: HashMap<Arc<str>, f64>,
}

/// One of the longest segments.
struct Long {
    ms: f64,
    who: u64,
    compute: bool,
    draws: u64,
    dispatches: u64,
    indirect: u32,
    barriers: u32,
    uses: Vec<(Arc<str>, f64)>,
}

#[derive(Default)]
struct Sums {
    /// Pipelines by name and queue (`true`: compute).
    by: HashMap<(Arc<str>, bool), Sum>,
    /// Segments with no draw or dispatch, by queue.
    none: [Sum; 2],
    sizes: [Sizes; 2],
    lists: HashMap<(u64, bool), ListSum>,
    longest: Vec<Long>,
    /// Lists' time from first to last timestamp, by queue: plain and
    /// sampled lists.
    plain_ms: [f64; 2],
    sampled_ms: [f64; 2],
    sampled_lists: u64,
    plain_lists: u64,
    stamps: u64,
    capped: u64,
    bad: u64,
    since: Option<std::time::Instant>,
    /// b37: segments by kind (dispatches only, draws only, both, neither)
    /// over all lists, by title submission (`who` without the list's place)
    /// and queue, and in all.
    kinds: HashMap<(u64, bool), Kinds>,
    all: Kinds,
    /// Runs of dispatches with no draw between them in a list (segments
    /// of neither between two of dispatches counted in): by dispatches,
    /// 1, 2-4, 5-16, 17-64, 65 and more (runs, ms).
    runs: [(u64, f64); 5],
    longest_run: (u64, f64),
}

/// b37: time and counts of segments by kind: dispatches only, draws only,
/// both, neither (ms, segments).
#[derive(Default, Clone)]
struct Kinds {
    ms: [(f64, u64); 4],
    draws: u64,
    dispatches: u64,
    indirect_dispatches: u64,
}

impl Kinds {
    fn add(&mut self, ms: f64, s: &Segment) {
        let (draws, dispatches) = s.counts();
        let k = match (dispatches > 0, draws > 0) {
            (true, false) => 0,
            (false, true) => 1,
            (true, true) => 2,
            (false, false) => 3,
        };
        self.ms[k].0 += ms;
        self.ms[k].1 += 1;
        self.draws += draws;
        self.dispatches += dispatches;
        self.indirect_dispatches += u64::from(s.indirect_dispatches);
    }

    fn text(&self, per: impl Fn(f64) -> f64) -> String {
        let [c, d, m, n] = &self.ms;
        format!(
            "dispatch-only {:.2} ms ({:.1} segs) draw {:.2} ms ({:.1}) mixed {:.2} ms ({:.1}) neither {:.2} ms ({:.1}); dispatches {:.1} (indirect {:.1}, direct {:.1}) draws {:.1}",
            per(c.0),
            per(c.1 as f64),
            per(d.0),
            per(d.1 as f64),
            per(m.0),
            per(m.1 as f64),
            per(n.0),
            per(n.1 as f64),
            per(self.dispatches as f64),
            per(self.indirect_dispatches as f64),
            per(self.dispatches.saturating_sub(self.indirect_dispatches) as f64),
            per(self.draws as f64),
        )
    }
}

/// Adds a finished run of `dispatches` dispatches over `ms`.
fn add_run(sums: &mut Sums, dispatches: u64, ms: f64) {
    if dispatches == 0 {
        return;
    }
    let at = match dispatches {
        1 => 0,
        2..=4 => 1,
        5..=16 => 2,
        17..=64 => 3,
        _ => 4,
    };
    sums.runs[at].0 += 1;
    sums.runs[at].1 += ms;
    if ms > sums.longest_run.1 {
        sums.longest_run = (dispatches, ms);
    }
}

static SUMS: Mutex<Option<Sums>> = Mutex::new(None);
/// Frames since the last summary: sampled, plain.
static FRAMES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// A frame was presented: the next one (`crate::gpuprofile::frame_number`)
/// is sampled or not.
pub(crate) fn frame() {
    if on() {
        FRAMES[usize::from(!sampled_frame())].fetch_add(1, Relaxed);
    }
}

/// Ticks a second of host queue `queue` (0 graphics, 1 compute).
fn hz(queue: usize) -> Option<u64> {
    static HZ: [OnceLock<Option<u64>>; 2] = [OnceLock::new(), OnceLock::new()];
    *HZ[queue].get_or_init(|| crate::host::host()?.queue_clock(queue).map(|(_, hz)| hz).filter(|&hz| hz != 0))
}

/// When `list`'s flight has landed: its segments, added up.
pub(crate) fn landed(list: &HostList) {
    if !on() {
        return;
    }
    let compute = list.compute;
    let q = usize::from(compute);
    let Some(hz) = hz(q) else {
        return;
    };
    let to_ms = 1000.0 / hz as f64;
    let who = crate::gpuprofile::who_of(list);
    let mut s = lock(&list.rank.inner);
    let n = std::mem::take(&mut s.closed) as usize;
    if n < 2 {
        return;
    }
    let sampled = s.closed_sampled;
    if sampled && s.segments.len() + 1 < n {
        return;
    }
    let Some(&(_, _, at)) = s.stamps.as_ref() else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied n timestamps into;
    // the run is over.
    let t = unsafe { std::slice::from_raw_parts(at as *const u64, n) };
    let mut sums = lock(&SUMS);
    let sums = sums.get_or_insert_with(Sums::default);
    sums.stamps += n as u64;
    let span = t[n - 1].saturating_sub(t[0]) as f64 * to_ms;
    if !sampled {
        sums.plain_ms[q] += span;
        sums.plain_lists += 1;
    } else {
        sums.sampled_ms[q] += span;
        sums.sampled_lists += 1;
        sums.capped += u64::from(s.capped);
        let submission = (who & !0xFFFF, compute);
        // The open run of dispatches: (dispatches, ms, ms of segments of
        // neither since its last dispatch).
        let mut run = (0u64, 0f64, 0f64);
        for (k, segment) in s.segments[..n - 1].iter().enumerate() {
            let (a, b) = (t[k], t[k + 1]);
            if b < a {
                sums.bad += 1;
                continue;
            }
            let ms = (b - a) as f64 * to_ms;
            sums.kinds.entry(submission).or_default().add(ms, segment);
            sums.all.add(ms, segment);
            match segment.counts() {
                (0, 0) => run.2 += ms,
                (0, dispatches) => {
                    run = (run.0 + dispatches, run.1 + run.2 + ms, 0.0);
                }
                _ => {
                    add_run(sums, run.0, run.1);
                    run = (0, 0.0, 0.0);
                }
            }
            sums.sizes[q].add(ms);
            let list_sum = sums.lists.entry((who, compute)).or_default();
            list_sum.sum.add(ms, segment);
            list_sum.sizes.add(ms);
            let weight: u64 = segment.uses.iter().map(|u| u64::from(u.1) + u64::from(u.2)).sum();
            if weight == 0 {
                sums.none[q].add(ms, segment);
                continue;
            }
            let mut shares = Vec::with_capacity(segment.uses.len());
            for (name, draws, dispatches) in &segment.uses {
                let part = ms * (u64::from(*draws) + u64::from(*dispatches)) as f64 / weight as f64;
                let sum = sums.by.entry((Arc::clone(name), compute)).or_default();
                sum.ms += part;
                sum.draws += u64::from(*draws);
                sum.dispatches += u64::from(*dispatches);
                sum.segments += 1;
                *list_sum.by.entry(Arc::clone(name)).or_default() += part;
                shares.push((Arc::clone(name), part));
            }
            let shortest = sums.longest.iter().map(|l| l.ms).fold(f64::INFINITY, f64::min);
            if sums.longest.len() < TOP_SEGMENTS || ms > shortest {
                shares.sort_by(|a, b| b.1.total_cmp(&a.1));
                shares.truncate(3);
                sums.longest.push(Long {
                    ms,
                    who,
                    compute,
                    draws: segment.uses.iter().map(|u| u64::from(u.1)).sum(),
                    dispatches: segment.uses.iter().map(|u| u64::from(u.2)).sum(),
                    indirect: segment.indirect,
                    barriers: segment.barriers,
                    uses: shares,
                });
                sums.longest.sort_by(|a, b| b.ms.total_cmp(&a.ms));
                sums.longest.truncate(TOP_SEGMENTS);
            }
        }
        add_run(sums, run.0, run.1);
    }
    drop(s);
    let now = std::time::Instant::now();
    let since = *sums.since.get_or_insert(now);
    if now.duration_since(since) >= REPORT_EVERY {
        let taken = std::mem::take(sums);
        sums.since = Some(now);
        report(taken, now.duration_since(since).as_secs_f64());
    }
}

fn queue_name(compute: bool) -> &'static str {
    if compute { "compute-queue" } else { "graphics-queue" }
}

fn sizes_text(sizes: &Sizes, per: impl Fn(f64) -> f64) -> String {
    let [a, b, c] = &sizes.0;
    format!(
        "<20us {:.1} ({:.2} ms) 20-100us {:.1} ({:.2} ms) >100us {:.1} ({:.2} ms)",
        per(a.0 as f64),
        per(a.1),
        per(b.0 as f64),
        per(b.1),
        per(c.0 as f64),
        per(c.1)
    )
}

/// The `gpu rank:` block.
fn report(sums: Sums, secs: f64) {
    let sampled_frames = FRAMES[0].swap(0, Relaxed).max(1) as f64;
    let plain_frames = FRAMES[1].swap(0, Relaxed).max(1) as f64;
    let per = |x: f64| x / sampled_frames;
    let total: f64 = sums.by.values().map(|s| s.ms).sum::<f64>() + sums.none.iter().map(|s| s.ms).sum::<f64>();
    let share = |ms: f64| if total > 0.0 { 100.0 * ms / total } else { 0.0 };
    let mut ranked: Vec<(&(Arc<str>, bool), &Sum)> = sums.by.iter().collect();
    ranked.sort_by(|a, b| b.1.ms.total_cmp(&a.1.ms));
    let segments: f64 = sums.sizes.iter().flat_map(|s| s.0.iter()).map(|b| b.0 as f64).sum();
    let mut text = format!(
        "gpu rank (VODKA_GPU_RANK, 1 frame in {}): secs={secs:.1} frames sampled={sampled_frames:.0} (lists {}) \
         plain={plain_frames:.0} (lists {}); title lists' time a frame (first to last timestamp, the queues added): plain \
         frames graphics {:.2} ms compute {:.2} ms, sampled frames graphics {:.2} ms compute {:.2} ms (the \
         difference is the segment timestamps' cost); per sampled frame: segments {:.1}, timed {:.2} ms; \
         timestamps a frame (all frames) {:.1}, lists capped at {MOST_STAMPS} {:.2}, bad segments {}; segment sizes graphics: {}; \
         compute: {}; no draw or dispatch: graphics {:.2} ms ({:.1}%, {:.1} segments) compute {:.2} ms ({:.1}%); \
         {} pipelines, top {TOP} (ms per sampled frame, share of the timed, draws, dispatches per frame, queue, \
         pipeline):",
        crate::perf_flags::gpu_rank(),
        sums.sampled_lists,
        sums.plain_lists,
        sums.plain_ms[0] / plain_frames,
        sums.plain_ms[1] / plain_frames,
        per(sums.sampled_ms[0]),
        per(sums.sampled_ms[1]),
        per(segments),
        per(total),
        sums.stamps as f64 / (sampled_frames + plain_frames),
        per(sums.capped as f64),
        sums.bad,
        sizes_text(&sums.sizes[0], per),
        sizes_text(&sums.sizes[1], per),
        per(sums.none[0].ms),
        share(sums.none[0].ms),
        per(sums.none[0].segments as f64),
        per(sums.none[1].ms),
        share(sums.none[1].ms),
        ranked.len(),
    );
    for (i, ((name, compute), s)) in ranked.iter().take(TOP).enumerate() {
        text.push_str(&format!(
            "\n  {:>2}. {:.2} ms {:.1}% draws {:.1} dispatches {:.1} {} {name}",
            i + 1,
            per(s.ms),
            share(s.ms),
            per(s.draws as f64),
            per(s.dispatches as f64),
            queue_name(*compute),
        ));
    }
    let top: f64 = ranked.iter().take(TOP).map(|(_, s)| s.ms).sum();
    text.push_str(&format!("\n  top {TOP} together: {:.2} ms {:.1}%", per(top), share(top)));
    // The title lists, by their place in the frame.
    let mut lists: Vec<(&(u64, bool), &ListSum)> = sums.lists.iter().collect();
    lists.sort_by(|a, b| b.1.sum.ms.total_cmp(&a.1.sum.ms));
    text.push_str(&format!(
        "\n  title lists by time ({} places; per sampled frame: ms, share, segments, draws, dispatches, indirect, \
         barrier batches, sizes, heaviest pipeline):",
        lists.len()
    ));
    for ((who, compute), l) in lists.iter().take(TOP_LISTS) {
        let heaviest = l.by.iter().max_by(|a, b| a.1.total_cmp(b.1));
        text.push_str(&format!(
            "\n    {} ({}): {:.2} ms {:.1}% segments {:.1} draws {:.1} dispatches {:.1} indirect {:.1} barriers {:.1}; \
             {}; heaviest {}",
            if *who == 0 { "untagged".to_owned() } else { crate::gpuprofile::who_name_of(*who) },
            queue_name(*compute),
            per(l.sum.ms),
            share(l.sum.ms),
            per(l.sum.segments as f64),
            per(l.sum.draws as f64),
            per(l.sum.dispatches as f64),
            per(l.sum.indirect as f64),
            per(l.sum.barriers as f64),
            sizes_text(&l.sizes, per),
            heaviest.map_or_else(|| "none".to_owned(), |(name, ms)| format!("{:.2} ms {name}", per(*ms))),
        ));
    }
    text.push_str(&format!(
        "\n  longest segments (ms, list, draws, dispatches, indirect, barrier batches, pipelines by share):"
    ));
    for l in &sums.longest {
        let uses: Vec<String> = l.uses.iter().map(|(name, ms)| format!("{ms:.3} ms {name}")).collect();
        text.push_str(&format!(
            "\n    {:.3} ms {} ({}) draws {} dispatches {} indirect {} barriers {}: {}",
            l.ms,
            if l.who == 0 { "untagged".to_owned() } else { crate::gpuprofile::who_name_of(l.who) },
            queue_name(l.compute),
            l.draws,
            l.dispatches,
            l.indirect,
            l.barriers,
            uses.join("; "),
        ));
    }
    // b37: segments by kind over all lists, by title submission and in all,
    // the runs of dispatches, and the dispatch pipelines.
    text.push_str(&format!("\n  all lists by segment kind (per sampled frame): {}", sums.all.text(per)));
    let run_ms: f64 = sums.runs.iter().map(|r| r.1).sum();
    let [r1, r2, r3, r4, r5] = &sums.runs;
    text.push_str(&format!(
        "\n  dispatch runs (no draw between, in a list; per sampled frame): {:.2} ms in {:.1} runs; by dispatches: 1: {:.1} ({:.2} ms) 2-4: {:.1} ({:.2} ms) 5-16: {:.1} ({:.2} ms) 17-64: {:.1} ({:.2} ms) 65+: {:.1} ({:.2} ms); longest {} dispatches {:.3} ms",
        per(run_ms),
        per(sums.runs.iter().map(|r| r.0 as f64).sum()),
        per(r1.0 as f64),
        per(r1.1),
        per(r2.0 as f64),
        per(r2.1),
        per(r3.0 as f64),
        per(r3.1),
        per(r4.0 as f64),
        per(r4.1),
        per(r5.0 as f64),
        per(r5.1),
        sums.longest_run.0,
        sums.longest_run.1,
    ));
    let mut subs: Vec<(&(u64, bool), &Kinds)> = sums.kinds.iter().collect();
    subs.sort_by_key(|(k, _)| (k.1, (k.0 >> 40) & 0xFF, (k.0 >> 16) & 0xFFFF));
    text.push_str(&format!("\n  title submissions by segment kind ({}; per sampled frame):", subs.len()));
    for ((sub, compute), k) in subs {
        let name = if *sub == 0 {
            "untagged".to_owned()
        } else {
            let name = crate::gpuprofile::who_name_of(*sub);
            name.strip_suffix(" list 0").map_or(name.clone(), str::to_owned)
        };
        text.push_str(&format!("\n    {name} ({}): {}", queue_name(*compute), k.text(per)));
    }
    let mut dispatching: Vec<(&(Arc<str>, bool), &Sum)> =
        sums.by.iter().filter(|(_, s)| s.dispatches > 0 && s.draws == 0).collect();
    dispatching.sort_by(|a, b| b.1.ms.total_cmp(&a.1.ms));
    let all_dispatching: f64 = dispatching.iter().map(|(_, s)| s.ms).sum();
    text.push_str(&format!(
        "\n  dispatch pipelines: {} pipelines {:.2} ms per sampled frame; top {TOP_DISPATCH} (ms, dispatches per frame, queue, pipeline):",
        dispatching.len(),
        per(all_dispatching),
    ));
    for (i, ((name, compute), s)) in dispatching.iter().take(TOP_DISPATCH).enumerate() {
        text.push_str(&format!(
            "\n    {:>2}. {:.2} ms dispatches {:.1} {} {name}",
            i + 1,
            per(s.ms),
            per(s.dispatches as f64),
            queue_name(*compute),
        ));
    }
    tracing::info!("{text}");
}
