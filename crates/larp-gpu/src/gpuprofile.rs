//! `VODKA_GPU_PROFILE=1` (`crate::perf_flags::gpu_profile`, default off):
//! where the card's time goes, list by list, on every queue the layer sends
//! work to, as a `gpu profile:` block in the log every ~10 s ([`report`]).
//!
//! What is timed. Every `ExecuteCommandLists` of the layer's goes through
//! `crate::residency::execute` (or `execute_buffers_only`), which comes here
//! ([`execute`]). There, a list of our own that holds one timestamp goes
//! ahead of the first list, between every two lists and behind the last,
//! in the same call: `[S0, L1, S1, L2, ..., Ln, Sn]`. A timestamp is written
//! when the work ahead of it on the queue has finished, so list `Li` took
//! `S(i) - S(i-1)` and the queue stood idle from the `Sn` of one call to the
//! `S0` of the next. That covers the title's lists, the layer's preludes,
//! copies back, uploads, the present's copy, frame generation's lists and
//! the copy queue's lists alike (the copy queue's timestamps are of a heap
//! of their own kind, only where the device says it supports them and not
//! under Wine, where vkd3d-proton stopped the card with them; see
//! `crate::cardzones`).
//!
//! The timestamp lists are recorded once, one per place of a ring of
//! [`SLOTS`] places per queue, and run again on every lap. Behind every
//! [`CHUNK`] places a list of our own copies those timestamps into a
//! read-back buffer that stays mapped, and the queue signals a fence of
//! ours behind it. A thread of ours ([`reader`]) reads what the card has
//! finished every few milliseconds: nothing waits for the card, on the CPU
//! or on the card. A call that finds the ring full (the card or the reader
//! far behind) is sent as it is and counted as not timed.
//!
//! What a list is called ([`Label`]):
//! - a title list: by its title queue (graphics, or compute and its number),
//!   the number of the title's submission to that queue in the frame, and
//!   its place among the host lists of the submission, tagged when the
//!   title submits (`crate::queue`, [`tag`]); with the draws, dispatches and
//!   indirect executions recorded into it ([`count`]), and the number of
//!   pipelines it binds and the first, as a hint of what it draws. The
//!   layer sees no markers of the title's: the console's PIX events are not
//!   methods of its lists here (`crate::list`'s table logs a call to one);
//! - a list of the layer's own: by the name `crate::cardzones` gives it
//!   when it is recorded ([`name_list`]), or by the place in the layer's
//!   code that sent it (`file:line`).
//!
//! Inside the title's lists, the layer's own work the title's calls record
//! there (ray-tracing structure builds, DLSS, XeSS, FSR, sharpening) has a
//! pair of timestamps of its own ([`section`]), read when the list's flight
//! lands, and is listed apart. Its time is also in its list's.
//!
//! The time between lists of one call is the card going from one list to
//! the next, with nothing of ours between them but a timestamp list, which
//! is in the later list's time. The idle time before a call is split by
//! when the call was made on the CPU (the queue's clock read against ours
//! every second): before it, the queue had nothing to run ("not yet sent");
//! after, it had the lists and did not start them ("sent, not started"),
//! by the waits the layer put on the queue ahead of them (`crate::host`:
//! for the copy queue, the other host queue, the relay's fetch;
//! `crate::cardzones::behind`).
//!
//! Costs: one timestamp list more for every list sent, which the card runs
//! in a few microseconds, and a resolve and a fence signal every [`CHUNK`]
//! of them. Run without it to measure frame rate.

use std::collections::{HashMap, VecDeque};
use std::panic::Location;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_FEATURE_D3D12_OPTIONS3, D3D12_FEATURE_DATA_D3D12_OPTIONS3, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE,
    D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use crate::host::HostList;

/// Whether the card's time is profiled in this run.
#[inline(always)]
pub(crate) fn on() -> bool {
    crate::perf_flags::gpu_profile()
}

/// Timestamp places of a queue's ring.
const SLOTS: u64 = 4096;
/// Places read back together: a resolve and a fence signal each.
const CHUNK: u64 = 64;
const _: () = assert!(SLOTS % CHUNK == 0);
/// The most lists one call may hold and be timed: a call takes one place
/// more than it has lists.
const MOST_IN_CALL: usize = (SLOTS / 4) as usize;
/// How often the reader looks at the rings.
const READ_EVERY: std::time::Duration = std::time::Duration::from_millis(5);
/// How often the summary is logged.
const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(10);
/// Consumers listed in the summary.
const TOP: usize = 20;
/// An idle stretch longer than this (a load, a pause) is counted apart.
const LONG_IDLE_MS: u64 = 250;

// ---------------------------------------------------------------------
// Title lists: who they are and what was recorded into them.

/// What a host list holds for the profile (`HostList::prof`).
#[derive(Default)]
pub(crate) struct OnList {
    draws: AtomicU32,
    dispatches: AtomicU32,
    indirect: AtomicU32,
    /// The title's queue, submission and place ([`who`]); 0: not tagged.
    who: AtomicU64,
    sections: Mutex<Sections>,
}

impl OnList {
    /// For a list opened again.
    pub(crate) fn reset(&self) {
        if !tagging() {
            return;
        }
        self.draws.store(0, Relaxed);
        self.dispatches.store(0, Relaxed);
        self.indirect.store(0, Relaxed);
        self.who.store(0, Relaxed);
        let mut s = lock(&self.sections);
        s.names.clear();
        s.closed = 0;
    }
}

/// A title call recorded into a host list ([`count`]).
pub(crate) const DRAW: u8 = 0;
pub(crate) const DISPATCH: u8 = 1;
pub(crate) const INDIRECT: u8 = 2;

/// A draw, dispatch or indirect execution of the title's recorded into
/// `list`.
#[inline(always)]
pub(crate) fn count(list: &HostList, what: u8) {
    if what == INDIRECT {
        crate::gpurank::indirect(list);
    }
    if !on() {
        return;
    }
    let at = match what {
        DRAW => &list.prof.draws,
        DISPATCH => &list.prof.dispatches,
        _ => &list.prof.indirect,
    };
    at.fetch_add(1, Relaxed);
}

/// A title queue's number among those of its kind, and its submissions in
/// the current frame.
struct TitleQueue {
    at: usize,
    kind: u32,
    number: u32,
    frame: u64,
    submissions: u32,
}

static TITLE_QUEUES: Mutex<Vec<TitleQueue>> = Mutex::new(Vec::new());
/// Frames presented since the start ([`frame`]).
static FRAME: AtomicU64 = AtomicU64::new(0);
/// Frames presented since the last summary.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// At each frame presented.
#[inline(always)]
pub(crate) fn frame() {
    if tagging() {
        FRAME.fetch_add(1, Relaxed);
    }
    if on() {
        FRAMES.fetch_add(1, Relaxed);
    }
}

/// Whether title lists are tagged with their place in the frame: with
/// the profile or with `VODKA_GPU_RANK` (`crate::gpurank`).
#[inline(always)]
pub(crate) fn tagging() -> bool {
    on() || crate::gpurank::on()
}

/// The number of the frame being recorded ([`frame`]; with [`tagging`]).
pub(crate) fn frame_number() -> u64 {
    FRAME.load(Relaxed)
}

/// `who` of a host list: its title queue, submission and place, tagged
/// when last submitted (0: none).
pub(crate) fn who_of(list: &HostList) -> u64 {
    list.prof.who.load(Relaxed)
}

/// [`who_name`] for `crate::gpurank`.
pub(crate) fn who_name_of(who: u64) -> String {
    who_name(who)
}

/// A title submission: the queue's place in [`TITLE_QUEUES`] and the
/// submission's number in the frame on that queue.
#[derive(Clone, Copy)]
pub(crate) struct Submission {
    queue: u8,
    number: u16,
}

/// The title submits to its queue at `queue` of kind `kind`
/// (`D3D12_COMMAND_LIST_TYPE`): its number in the frame.
pub(crate) fn title_submission(queue: usize, kind: u32) -> Submission {
    let frame = FRAME.load(Relaxed);
    let mut queues = lock(&TITLE_QUEUES);
    let at = match queues.iter().position(|q| q.at == queue) {
        Some(at) => at,
        None => {
            let number = queues.iter().filter(|q| q.kind == kind).count() as u32;
            queues.push(TitleQueue { at: queue, kind, number, frame, submissions: 0 });
            queues.len() - 1
        }
    };
    let q = &mut queues[at];
    if q.frame != frame {
        (q.frame, q.submissions) = (frame, 0);
    }
    let number = q.submissions.min(u32::from(u16::MAX)) as u16;
    q.submissions += 1;
    Submission { queue: at.min(255) as u8, number }
}

/// `who` of a title list: valid bit, queue, submission, place.
fn who(sub: Submission, place: u32) -> u64 {
    1 << 63 | u64::from(sub.queue) << 40 | u64::from(sub.number) << 16 | u64::from(place.min(0xFFFF))
}

/// The title queue's name of `who`.
fn who_name(who: u64) -> String {
    let queue = ((who >> 40) & 0xFF) as usize;
    let (submission, place) = ((who >> 16) & 0xFFFF, who & 0xFFFF);
    let queues = lock(&TITLE_QUEUES);
    let q = queues.get(queue).map_or_else(
        || format!("queue {queue}"),
        |q| match q.kind {
            0 => "graphics".to_owned(),
            2 => format!("compute {}", q.number),
            3 => format!("copy {}", q.number),
            k => format!("kind {k} #{}", q.number),
        },
    );
    format!("title {q} submission {submission} list {place}")
}

/// The host lists of a title submission `sub`, detached: in the order the
/// queue runs them (`order`, places in `taken`), from `place` on, which
/// moves past them.
pub(crate) fn tag(sub: Submission, place: &mut u32, taken: &[crate::list::Detached], order: &[usize]) {
    if !tagging() {
        return;
    }
    for &i in order {
        if let Some(d) = taken.get(i) {
            d.host().prof.who.store(who(sub, *place), Relaxed);
        }
        *place += 1;
    }
}

// ---------------------------------------------------------------------
// Labels of native lists, given before they are sent.

/// What a list sent is called.
#[derive(Clone)]
enum Label {
    Title { who: u64, queue: u8, draws: u32, dispatches: u32, indirect: u32, pipelines: u32, first: Option<Arc<str>> },
    Layer(&'static str),
    Site(&'static Location<'static>),
}

/// Labels by native list, taken when the list is sent.
static LABELS: Mutex<Option<HashMap<usize, Label>>> = Mutex::new(None);

fn labels() -> MutexGuard<'static, Option<HashMap<usize, Label>>> {
    lock(&LABELS)
}

/// A list of the layer's own, `list` (a command list by any of its
/// interfaces: the same object), is recorded under `name`
/// (`crate::cardzones::layer`), or sent under it.
pub(crate) fn name_list(list: &impl Interface, name: &'static str) {
    if !on() {
        return;
    }
    labels().get_or_insert_with(HashMap::default).insert(list.as_raw() as usize, Label::Layer(name));
}

/// The title list `list` goes into a submission to host queue `queue`
/// (`crate::host::Host::submit`): its label, from what it holds now.
pub(crate) fn title_list(list: &HostList, queue: usize) {
    if !on() {
        return;
    }
    let p = &list.prof;
    let who = p.who.load(Relaxed);
    let (pipelines, first) = list.pipelines_hint();
    let label = Label::Title {
        who,
        queue: queue as u8,
        draws: p.draws.load(Relaxed),
        dispatches: p.dispatches.load(Relaxed),
        indirect: p.indirect.load(Relaxed),
        pipelines: pipelines as u32,
        first,
    };
    let at = list.list.as_raw() as usize;
    let mut labels = labels();
    let labels = labels.get_or_insert_with(HashMap::default);
    // A list of the layer's own sent as a title list (the present's copy)
    // keeps its name.
    if who == 0 && matches!(labels.get(&at), Some(Label::Layer(_))) {
        return;
    }
    labels.insert(at, label);
}

// ---------------------------------------------------------------------
// Waits put on the host queues ahead of what is sent next.

/// The waits put on each host queue since its last call (`crate::cardzones`
/// `WAIT_` bits).
static BEHIND: [AtomicU8; 2] = [const { AtomicU8::new(0) }; 2];

/// Host queue `queue` was told to make the wait `what` (a
/// `crate::cardzones::WAIT_`).
pub(crate) fn behind(queue: usize, what: u8) {
    if on()
        && let Some(b) = BEHIND.get(queue)
    {
        b.fetch_or(what, Relaxed);
    }
}

// ---------------------------------------------------------------------
// The rings.

/// One call timed: its first place, its lists' labels, when it was made
/// (our clock), the waits put on its queue ahead of it.
struct Call {
    first: u64,
    labels: Vec<Label>,
    made: i64,
    behind: u8,
}

/// A call read back: its timestamps besides.
struct Done {
    call: Call,
    stamps: Vec<u64>,
}

/// A queue's timestamps.
struct Ring {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    name: &'static str,
    /// The host queue it is (`crate::queues`), for [`BEHIND`].
    host_queue: Option<usize>,
    kind: D3D12_COMMAND_LIST_TYPE,
    heap: ID3D12QueryHeap,
    _back: ID3D12Resource,
    /// `_back`, mapped for as long as it lives.
    at: *const u64,
    allocator: ID3D12CommandAllocator,
    /// A list per place, made when first needed.
    stamps: Vec<ID3D12CommandList>,
    /// A list per chunk, made when first needed.
    resolves: Vec<Option<ID3D12CommandList>>,
    fence: ID3D12Fence,
    signalled: u64,
    /// Places taken since the start, and read: those below are free.
    next: u64,
    read: u64,
    /// Places resolved below this, once the fence reaches that value.
    resolved: VecDeque<(u64, u64)>,
    calls: VecDeque<Call>,
    hz: u64,
    /// The queue's clock against ours ([`calibrate`]).
    clock: (u64, i64),
    /// Calls and their lists sent untimed since the last summary.
    untimed: [u64; 2],
}

// SAFETY: the pointer is into a mapped buffer the ring owns; COM objects
// of D3D12 may be used from any thread.
unsafe impl Send for Ring {}

static RINGS: Mutex<Vec<(usize, Option<Arc<Mutex<Ring>>>)>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn qpc() -> i64 {
    let mut now = 0i64;
    // SAFETY: a plain query into a local.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now) };
    now
}

fn qpc_hz() -> i64 {
    static HZ: OnceLock<i64> = OnceLock::new();
    *HZ.get_or_init(|| {
        let mut hz = 0i64;
        // SAFETY: a plain query into a local.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut hz) };
        hz.max(1)
    })
}

/// The ring of `queue`, made at its first call (`None`: it cannot be
/// timed).
fn ring_of(queue: &ID3D12CommandQueue) -> Option<Arc<Mutex<Ring>>> {
    let at = queue.as_raw() as usize;
    let mut rings = lock(&RINGS);
    if let Some((_, ring)) = rings.iter().find(|(q, _)| *q == at) {
        return ring.clone();
    }
    let ring = make_ring(queue).map(|r| Arc::new(Mutex::new(r)));
    match &ring {
        Some(r) => {
            let r = lock(r);
            tracing::info!(
                queue = r.name,
                hz = r.hz,
                "gpu profile (VODKA_GPU_PROFILE): timing every list sent to this queue"
            );
        }
        None => tracing::warn!(
            queue = format_args!("{at:#x}"),
            "gpu profile (VODKA_GPU_PROFILE): this queue's lists are not timed (no timestamps for it)"
        ),
    }
    rings.push((at, ring.clone()));
    start_reader();
    ring
}

fn make_ring(queue: &ID3D12CommandQueue) -> Option<Ring> {
    let host = crate::host::host()?;
    let device: &ID3D12Device = &host.device;
    // SAFETY: plain queries of a live queue.
    let (desc, hz) = unsafe { (queue.GetDesc(), queue.GetTimestampFrequency().ok()?) };
    let kind = desc.Type;
    let raw = queue.as_raw() as usize;
    let host_queue = host.host_queue_of(raw);
    let name = match (host_queue, kind) {
        (Some(crate::queues::GRAPHICS), _) => "graphics",
        (Some(_), _) => "compute",
        _ if host.is_copy_queue(raw) => "copy",
        (_, D3D12_COMMAND_LIST_TYPE_COPY) => "another copy queue",
        (_, D3D12_COMMAND_LIST_TYPE_COMPUTE) => "another compute queue",
        _ => "another direct queue",
    };
    let heap_type: D3D12_QUERY_HEAP_TYPE = if kind == D3D12_COMMAND_LIST_TYPE_COPY {
        if crate::host::on_wine() {
            return None;
        }
        let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        // SAFETY: a plain query into a local of the feature's struct.
        let ok = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, (&raw mut o3).cast(), size_of_val(&o3) as u32)
        }
        .is_ok();
        if !ok || !o3.CopyQueueTimestampQueriesSupported.as_bool() {
            return None;
        }
        D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP
    } else if kind == D3D12_COMMAND_LIST_TYPE_DIRECT || kind == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        D3D12_QUERY_HEAP_TYPE_TIMESTAMP
    } else {
        return None;
    };
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let rdesc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOTS * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; a read-back buffer may stay mapped.
    let (allocator, fence) = unsafe {
        device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: heap_type, Count: SLOTS as u32, NodeMask: 0 }, &mut heap)
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &rdesc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).ok()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        (allocator, fence)
    };
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    let mut ring = Ring {
        device: device.clone(),
        queue: queue.clone(),
        name,
        host_queue,
        kind,
        heap: heap?,
        _back: back?,
        at: at.cast(),
        allocator,
        stamps: Vec::new(),
        resolves: vec![None; (SLOTS / CHUNK) as usize],
        fence,
        signalled: 0,
        next: 0,
        read: 0,
        resolved: VecDeque::new(),
        calls: VecDeque::new(),
        hz,
        clock: (0, 0),
        untimed: [0; 2],
    };
    calibrate(&mut ring.clock, queue);
    Some(ring)
}

/// The queue's clock and ours, read at once.
fn calibrate(clock: &mut (u64, i64), queue: &ID3D12CommandQueue) {
    let (mut card, mut ours) = (0u64, 0u64);
    // SAFETY: a plain query of a live queue.
    if unsafe { queue.GetClockCalibration(&mut card, &mut ours) }.is_ok() {
        *clock = (card, ours as i64);
    }
}

/// A closed list of type `kind` from `allocator` (which records one list
/// at a time: the ring's lock is held) that records `record`.
fn small_list(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    allocator: &ID3D12CommandAllocator,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Option<ID3D12CommandList> {
    // SAFETY: a new list of the allocator's type, recorded and closed
    // here; the allocator records nothing else meanwhile.
    unsafe {
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, allocator, None).ok()?;
        record(&list);
        list.Close().ok()?;
        list.cast().ok()
    }
}

impl Ring {
    /// The timestamp list of place `slot`.
    fn stamp(&mut self, slot: usize) -> Option<ID3D12CommandList> {
        let device = self.device.clone();
        while self.stamps.len() <= slot {
            let at = self.stamps.len() as u32;
            let heap = self.heap.clone();
            // SAFETY: an open list and the ring's heap, at a place of it.
            let list = small_list(&device, self.kind, &self.allocator, |l| unsafe {
                l.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at)
            })?;
            self.stamps.push(list);
        }
        Some(self.stamps[slot].clone())
    }

    /// The resolve of chunk `chunk`.
    fn resolve(&mut self, chunk: usize) -> Option<ID3D12CommandList> {
        if self.resolves[chunk].is_none() {
            let device = self.device.clone();
            let (heap, back) = (self.heap.clone(), self._back.clone());
            let first = chunk as u64 * CHUNK;
            // SAFETY: an open list, the ring's heap and read-back buffer,
            // which holds every place.
            let list = small_list(&device, self.kind, &self.allocator, |l| unsafe {
                l.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, first as u32, CHUNK as u32, &back, first * 8)
            })?;
            self.resolves[chunk] = Some(list);
        }
        self.resolves[chunk].clone()
    }
}

/// `ExecuteCommandLists` of `lists` on `queue`, timed if the switch is on.
///
/// # Safety
/// As `ID3D12CommandQueue::ExecuteCommandLists`.
#[track_caller]
pub(crate) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    if !on() || lists.is_empty() || lists.len() > MOST_IN_CALL || lists.iter().any(Option::is_none) {
        // SAFETY: the caller's.
        unsafe { queue.ExecuteCommandLists(lists) };
        return;
    }
    let site = Location::caller();
    let Some(ring) = ring_of(queue) else {
        // SAFETY: the caller's.
        unsafe { queue.ExecuteCommandLists(lists) };
        return;
    };
    // The lists' labels, taken (a list sent again without being named
    // again goes by where it was sent from).
    let named: Vec<Label> = {
        let mut labels = labels();
        let labels = labels.get_or_insert_with(HashMap::default);
        let mut taken: Vec<(usize, Label)> = Vec::new();
        lists
            .iter()
            .map(|l| {
                let at = l.as_ref().map_or(0, |l| l.as_raw() as usize);
                if let Some((_, label)) = taken.iter().find(|(a, _)| *a == at) {
                    return label.clone();
                }
                let label = labels.remove(&at).unwrap_or(Label::Site(site));
                taken.push((at, label.clone()));
                label
            })
            .collect()
    };
    let mut r = lock(&ring);
    let need = lists.len() as u64 + 1;
    let behind = r.host_queue.and_then(|q| BEHIND.get(q)).map_or(0, |b| b.swap(0, Relaxed));
    let mut sent = Vec::with_capacity(lists.len() * 2 + 4);
    let mut resolved = Vec::new();
    let first = r.next;
    let fits = r.next + need - r.read <= SLOTS;
    let mut ok = fits;
    if fits {
        for k in 0..need {
            let place = first + k;
            let Some(stamp) = r.stamp((place % SLOTS) as usize) else {
                ok = false;
                break;
            };
            sent.push(Some(stamp));
            if (place + 1) % CHUNK == 0 {
                let Some(resolve) = r.resolve(((place % SLOTS) / CHUNK) as usize) else {
                    ok = false;
                    break;
                };
                sent.push(Some(resolve));
                resolved.push(place + 1);
            }
            if let Some(list) = lists.get(k as usize) {
                sent.push(list.clone());
            }
        }
    }
    if !ok {
        r.untimed[0] += 1;
        r.untimed[1] += lists.len() as u64;
        drop(r);
        // SAFETY: the caller's.
        unsafe { queue.ExecuteCommandLists(lists) };
        return;
    }
    let made = qpc();
    // SAFETY: the caller's lists, and closed lists of ours of the queue's
    // type that no queue runs now (their places were read back).
    unsafe { queue.ExecuteCommandLists(&sent) };
    if !resolved.is_empty() {
        r.signalled += 1;
        let value = r.signalled;
        // SAFETY: our queue and our fence.
        if unsafe { queue.Signal(&r.fence, value) }.is_ok() {
            r.resolved.extend(resolved.into_iter().map(|upto| (upto, value)));
        }
    }
    r.next += need;
    r.calls.push_back(Call { first, labels: named, made, behind });
}

// ---------------------------------------------------------------------
// The layer's work inside the title's lists.

/// Section pairs a list keeps.
const SECTION_PAIRS: u32 = 32;

#[derive(Default)]
struct Sections {
    stamps: Option<(ID3D12QueryHeap, ID3D12Resource, usize)>,
    failed: bool,
    names: Vec<&'static str>,
    /// Pairs its close copied out.
    closed: usize,
}

// SAFETY: the address is of a mapped buffer the struct owns.
unsafe impl Send for Sections {}

/// A section of a list's ([`section`]) until it goes.
pub(crate) struct Section<'a> {
    list: &'a HostList,
    at: Option<u32>,
}

/// Before the layer records work named `name` into `list`, a title list:
/// its first timestamp; the second when what comes back goes.
pub(crate) fn section<'a>(list: &'a HostList, name: &'static str) -> Section<'a> {
    if !on() {
        return Section { list, at: None };
    }
    list.flush_pending_barriers();
    let mut s = lock(&list.prof.sections);
    let n = s.names.len() as u32;
    if n >= SECTION_PAIRS || s.failed {
        return Section { list, at: None };
    }
    if s.stamps.is_none() {
        s.stamps = section_stamps();
        if s.stamps.is_none() {
            s.failed = true;
            return Section { list, at: None };
        }
    }
    let Some((heap, ..)) = &s.stamps else {
        return Section { list, at: None };
    };
    // SAFETY: an open list and its own heap, at a place of it.
    unsafe { list.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * n) };
    s.names.push(name);
    Section { list, at: Some(n) }
}

impl Drop for Section<'_> {
    fn drop(&mut self) {
        let Some(n) = self.at else {
            return;
        };
        let s = lock(&self.list.prof.sections);
        if let Some((heap, ..)) = &s.stamps {
            // SAFETY: an open list and its own heap, at a place of it.
            unsafe { self.list.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * n + 1) };
        }
    }
}

fn section_stamps() -> Option<(ID3D12QueryHeap, ID3D12Resource, usize)> {
    let device = &crate::host::host()?.device;
    let count = 2 * SECTION_PAIRS;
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
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap)
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some((heap?, back?, at as usize))
}

/// At the close of `list`, behind everything recorded into it: its
/// sections' timestamps into its read-back buffer.
pub(crate) fn close(list: &HostList) {
    if !on() {
        return;
    }
    let mut s = lock(&list.prof.sections);
    let n = s.names.len();
    let Some((heap, back, _)) = s.stamps.as_ref().filter(|_| n != 0) else {
        return;
    };
    // SAFETY: an open list, its own heap (every place up to 2n written in
    // this recording) and read-back buffer, which holds them all.
    unsafe { list.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * n as u32, back, 0) };
    s.closed = n;
}

/// Sums of the sections by name since the last summary: count, ticks
/// (graphics queue clock), longest.
static SECTION_SUMS: Mutex<Option<HashMap<&'static str, [u64; 3]>>> = Mutex::new(None);

/// When `list`'s flight has landed: its sections, added up.
pub(crate) fn landed(list: &HostList) {
    if !on() {
        return;
    }
    let mut s = lock(&list.prof.sections);
    let n = std::mem::take(&mut s.closed);
    if n == 0 || n > s.names.len() {
        return;
    }
    let Some(&(_, _, at)) = s.stamps.as_ref() else {
        return;
    };
    // SAFETY: the mapped buffer the list's run copied 2n timestamps into;
    // the run is over.
    let t = unsafe { std::slice::from_raw_parts(at as *const u64, 2 * n) };
    let mut sums = lock(&SECTION_SUMS);
    let sums = sums.get_or_insert_with(HashMap::default);
    for (k, &name) in s.names[..n].iter().enumerate() {
        let (a, b) = (t[2 * k], t[2 * k + 1]);
        if b < a {
            continue;
        }
        let sum = sums.entry(name).or_default();
        sum[0] += 1;
        sum[1] += b - a;
        sum[2] = sum[2].max(b - a);
    }
}

// ---------------------------------------------------------------------
// The reader and the summary.

fn start_reader() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let spawned = std::thread::Builder::new().name("vodka-gpu-profile".into()).spawn(reader);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "gpu profile (VODKA_GPU_PROFILE): no reader thread; nothing is read back");
        }
    });
}

/// What a ring's calls take from the card, read back.
fn take_done(ring: &Mutex<Ring>) -> Vec<Done> {
    let mut r = lock(ring);
    // SAFETY: a plain query (u64::MAX once the device is removed).
    let completed = unsafe { r.fence.GetCompletedValue() };
    let mut readable = 0;
    while let Some(&(upto, value)) = r.resolved.front() {
        if value > completed {
            break;
        }
        readable = upto;
        r.resolved.pop_front();
    }
    let mut done = Vec::new();
    while let Some(call) = r.calls.front() {
        let end = call.first + call.labels.len() as u64 + 1;
        if end > readable {
            break;
        }
        let call = r.calls.pop_front().expect("a call in front");
        let stamps = (call.first..end)
            // SAFETY: places of the mapped buffer the ring's resolves wrote,
            // read before the place is taken again ([`Ring::read`]).
            .map(|p| unsafe { r.at.add((p % SLOTS) as usize).read_volatile() })
            .collect();
        done.push(Done { call, stamps });
    }
    let floor = r.calls.front().map_or(readable.max(r.read), |c| c.first.min(readable.max(r.read)));
    r.read = r.read.max(floor).min(r.next);
    done
}

/// A sum of stretches: how many, their ticks, the longest.
#[derive(Default, Clone, Copy)]
struct Sum {
    n: u64,
    ticks: u64,
    longest: u64,
}

impl Sum {
    fn add(&mut self, ticks: u64) {
        self.n += 1;
        self.ticks += ticks;
        self.longest = self.longest.max(ticks);
    }
}

/// A consumer's sums: its name, a hint of what it is, its runs.
#[derive(Default)]
struct Consumer {
    /// The queue it ran on (a ring's name).
    queue: &'static str,
    name: String,
    hint: String,
    time: Sum,
    draws: u64,
    dispatches: u64,
    indirect: u64,
    /// Idle of its queue right before it (the first list of a call):
    /// not yet sent, sent and not started.
    idle_before: [u64; 2],
}

/// What a consumer is keyed by: what it is (0 a title list, 1 one not
/// tagged, 2 a named list of the layer's, 3 a place in its code), two
/// numbers for which, and the queue (its name's address).
#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct Key(u8, u64, u32, usize);

/// A queue's sums since the last summary.
#[derive(Default)]
struct QueueSums {
    busy: Sum,
    lists: u64,
    stamps: u64,
    idle: Sum,
    unsent: u64,
    /// Sent and not started, by the waits put on the queue ahead (bits).
    sent: [u64; 8],
    long_idle: Sum,
    bad: u64,
    /// Where its calls ran, our clock: for the overlap of the host queues.
    spans: Vec<(i64, i64)>,
    first: Option<i64>,
    last: i64,
}

/// The reader's state.
struct Reader {
    queues: HashMap<&'static str, QueueSums>,
    /// Per ring, the end of its last call read (its ticks).
    ends: HashMap<usize, u64>,
    consumers: HashMap<Key, Consumer>,
}

fn reader() {
    // Below normal (-1): the reader never competes with the title's threads.
    crate::threadprio::set(-1);
    let mut state = Reader { queues: HashMap::default(), ends: HashMap::default(), consumers: HashMap::default() };
    let mut calibrated = std::time::Instant::now();
    let mut reported = std::time::Instant::now();
    // Under `VODKA_AB`: a report as each five-second window ends, tagged
    // with that window's phase.
    let mut window = 0u64;
    FRAMES.store(0, Relaxed);
    loop {
        std::thread::sleep(READ_EVERY);
        let rings: Vec<(usize, Arc<Mutex<Ring>>)> =
            lock(&RINGS).iter().filter_map(|(at, r)| r.clone().map(|r| (*at, r))).collect();
        if calibrated.elapsed().as_secs() >= 1 {
            calibrated = std::time::Instant::now();
            for (_, ring) in &rings {
                let queue = lock(ring).queue.clone();
                let mut clock = (0, 0);
                calibrate(&mut clock, &queue);
                if clock != (0, 0) {
                    lock(ring).clock = clock;
                }
            }
        }
        for (at, ring) in &rings {
            let done = take_done(ring);
            if done.is_empty() {
                continue;
            }
            let (name, hz, clock) = {
                let r = lock(ring);
                (r.name, r.hz, r.clock)
            };
            state.add(*at, name, hz, clock, done);
        }
        let ab = if crate::abflip::active() {
            match crate::abflip::ended() {
                Some((n, tag)) if n != window => {
                    window = n;
                    Some(tag)
                }
                _ => None,
            }
        } else {
            None
        };
        if ab.is_some() || (!crate::abflip::active() && reported.elapsed() >= REPORT_EVERY) {
            let secs = reported.elapsed().as_secs_f64();
            reported = std::time::Instant::now();
            let untimed: Vec<(&'static str, [u64; 2])> =
                rings.iter().map(|(_, r)| {
                    let mut r = lock(r);
                    (r.name, std::mem::take(&mut r.untimed))
                }).collect();
            let hz: HashMap<&'static str, u64> = rings.iter().map(|(_, r)| {
                let r = lock(r);
                (r.name, r.hz)
            }).collect();
            let frames = FRAMES.swap(0, Relaxed);
            let mut text = state.report(secs, frames, &untimed, &hz);
            if let Some(tag) = ab {
                text = text.replacen("(VODKA_GPU_PROFILE):", &format!("(VODKA_GPU_PROFILE){tag}:"), 1);
                text = text.replace("\n  queue graphics: busy", &format!("\n  queue graphics{tag}: busy"));
                text.push_str(tag);
            }
            tracing::info!("{text}");
        }
    }
}

/// Our clock at a queue's `ticks`, by its calibration `clock`.
fn ours(ticks: u64, hz: u64, clock: (u64, i64)) -> i64 {
    let d = ticks as i128 - clock.0 as i128;
    (clock.1 as i128 + d * qpc_hz() as i128 / hz.max(1) as i128) as i64
}

/// The queue's ticks at our clock's `at`.
fn ticks_at(at: i64, hz: u64, clock: (u64, i64)) -> i128 {
    clock.0 as i128 + (at as i128 - clock.1 as i128) * hz as i128 / qpc_hz() as i128
}

impl Reader {
    fn add(&mut self, ring: usize, name: &'static str, hz: u64, clock: (u64, i64), done: Vec<Done>) {
        let long = hz * LONG_IDLE_MS / 1000;
        for Done { call, stamps } in done {
            let q = self.queues.entry(name).or_default();
            q.stamps += stamps.len() as u64;
            let (start, end) = (stamps[0], stamps[stamps.len() - 1]);
            // A call whose timestamps the card did not write as asked (or a
            // clock that went back): not counted.
            if stamps.windows(2).any(|w| w[1] < w[0]) || (hz != 0 && end - start > hz) {
                q.bad += 1;
                continue;
            }
            q.busy.add(end - start);
            q.lists += call.labels.len() as u64;
            let (a, b) = (ours(start, hz, clock), ours(end, hz, clock));
            q.spans.push((a, b));
            q.first.get_or_insert(a);
            q.last = q.last.max(b);
            // The idle before it, on this queue.
            let mut before = [0u64; 2];
            if let Some(&prev) = self.ends.get(&ring)
                && start > prev
            {
                let gap = start - prev;
                if gap > long {
                    q.long_idle.add(gap);
                } else {
                    q.idle.add(gap);
                    let made = ticks_at(call.made, hz, clock).clamp(prev as i128, start as i128) as u64;
                    before = [made - prev, start - made];
                    q.unsent += before[0];
                    q.sent[usize::from(call.behind & 7)] += before[1];
                }
            }
            self.ends.insert(ring, end.max(self.ends.get(&ring).copied().unwrap_or(0)));
            for (i, label) in call.labels.iter().enumerate() {
                let ticks = stamps[i + 1] - stamps[i];
                let c = consumer(&mut self.consumers, label, name);
                c.time.add(ticks);
                if i == 0 {
                    c.idle_before[0] += before[0];
                    c.idle_before[1] += before[1];
                }
                if let Label::Title { draws, dispatches, indirect, pipelines, first, .. } = label {
                    c.draws += u64::from(*draws);
                    c.dispatches += u64::from(*dispatches);
                    c.indirect += u64::from(*indirect);
                    if c.hint.is_empty() || first.is_some() {
                        c.hint = match first {
                            Some(first) => format!("{pipelines} pipelines, first {}", short(first, 90)),
                            None => format!("{pipelines} pipelines"),
                        };
                    }
                }
            }
        }
    }

    fn report(
        &mut self,
        secs: f64,
        frames: u64,
        untimed: &[(&'static str, [u64; 2])],
        hz: &HashMap<&'static str, u64>,
    ) -> String {
        use std::fmt::Write;
        let f = frames.max(1) as f64;
        let ms = |ticks: u64, name: &str| -> f64 {
            let hz = hz.get(name).copied().unwrap_or(0);
            if hz == 0 { 0.0 } else { ticks as f64 * 1e3 / hz as f64 }
        };
        let mut out = String::new();
        let _ = write!(
            out,
            "gpu profile (VODKA_GPU_PROFILE): {secs:.1} s, {frames} frames ({:.2} ms a frame); per frame:",
            secs * 1e3 / f
        );
        let order = ["graphics", "compute", "copy", "another direct queue", "another compute queue", "another copy queue"];
        let mut names: Vec<&'static str> = self.queues.keys().copied().collect();
        names.sort_by_key(|n| order.iter().position(|o| o == n).unwrap_or(9));
        for name in &names {
            let q = &self.queues[name];
            let m = |t: u64| ms(t, name);
            let behind = |bits: usize| m(q.sent[bits]);
            let un = untimed.iter().find(|(n, _)| n == name).map_or([0, 0], |(_, u)| *u);
            let window = if let Some(first) = q.first { (q.last - first) as f64 * 1e3 / qpc_hz() as f64 / f } else { 0.0 };
            let _ = write!(
                out,
                "\n  queue {name}: busy {:.2} ms in {:.1} calls, {:.1} lists | idle {:.2} ms in {:.1} gaps (longest {:.2}): \
                 not yet sent {:.2}, sent and not started {:.2} (no wait put on the queue {:.2}, behind the copy queue {:.2}, \
                 behind the other queue {:.2}, behind the relay's fetch {:.2}, several {:.2}) | idle over {LONG_IDLE_MS} ms: {:.1} \
                 stretches, {:.1} ms | the calls spanned {window:.2} ms | timestamps {:.1}, calls not timed {:.2} ({:.1} lists), bad calls {:.2}",
                m(q.busy.ticks) / f,
                q.busy.n as f64 / f,
                q.lists as f64 / f,
                m(q.idle.ticks) / f,
                q.idle.n as f64 / f,
                m(q.idle.longest),
                m(q.unsent) / f,
                m(q.sent.iter().sum()) / f,
                behind(0) / f,
                behind(usize::from(crate::cardzones::WAIT_COPY)) / f,
                behind(usize::from(crate::cardzones::WAIT_OTHER)) / f,
                behind(usize::from(crate::cardzones::WAIT_FETCH)) / f,
                [3usize, 5, 6, 7].iter().map(|&b| behind(b)).sum::<f64>() / f,
                q.long_idle.n as f64 / f,
                m(q.long_idle.ticks) / f,
                q.stamps as f64 / f,
                un[0] as f64 / f,
                un[1] as f64 / f,
                q.bad as f64 / f,
            );
        }
        // The two host queues together (the copy queue is an engine of its
        // own): busy as either, and both at once.
        if let (Some(g), Some(c)) = (self.queues.get("graphics"), self.queues.get("compute"))
            && !c.spans.is_empty()
        {
            let (either, both) = union_and_overlap(&g.spans, &c.spans);
            let _ = write!(
                out,
                "\n  graphics and compute queues: busy as either {:.2} ms, both at once {:.2} ms",
                either as f64 * 1e3 / qpc_hz() as f64 / f,
                both as f64 * 1e3 / qpc_hz() as f64 / f
            );
        }
        // The heaviest consumers, then the idle before them.
        let mut all: Vec<&Consumer> = self.consumers.values().collect();
        let queue_of = |c: &Consumer| c.queue;
        all.sort_by(|a, b| ms(b.time.ticks, queue_of(b)).total_cmp(&ms(a.time.ticks, queue_of(a))));
        let total: usize = all.len();
        let _ = write!(
            out,
            "\n  the heaviest {} of {total} lists by ms a frame (runs a frame, longest ms; draws, dispatches, indirect a frame):",
            TOP.min(total)
        );
        for (i, c) in all.iter().take(TOP).enumerate() {
            let name = queue_of(c);
            let _ = write!(
                out,
                "\n   {:>2}. {:>7.3} ms ({:.1}, {:.3}; {:.0} draws, {:.0} dispatches, {:.0} indirect) {}{}",
                i + 1,
                ms(c.time.ticks, name) / f,
                c.time.n as f64 / f,
                ms(c.time.longest, name),
                c.draws as f64 / f,
                c.dispatches as f64 / f,
                c.indirect as f64 / f,
                c.name,
                if c.hint.is_empty() { String::new() } else { format!(" ({})", c.hint) },
            );
        }
        let mut idle: Vec<&Consumer> = self.consumers.values().filter(|c| c.idle_before.iter().sum::<u64>() > 0).collect();
        idle.sort_by(|a, b| {
            ms(b.idle_before.iter().sum(), queue_of(b)).total_cmp(&ms(a.idle_before.iter().sum(), queue_of(a)))
        });
        let _ = write!(out, "\n  where the queues stood idle, by the list that started after (ms a frame: not yet sent, sent and not started):");
        for c in idle.iter().take(10) {
            let name = queue_of(c);
            let _ = write!(
                out,
                "\n      {:>7.3} {:>7.3}  {}",
                ms(c.idle_before[0], name) / f,
                ms(c.idle_before[1], name) / f,
                c.name
            );
        }
        // The layer's work inside the title's lists.
        if let Some(sections) = lock(&SECTION_SUMS).take() {
            let mut sections: Vec<(&'static str, [u64; 3])> = sections.into_iter().collect();
            sections.sort_by_key(|(_, s)| std::cmp::Reverse(s[1]));
            let _ = write!(out, "\n  the layer's work inside the title's lists (ms a frame, runs a frame, longest ms; also in the lists above):");
            for (name, s) in sections {
                let _ = write!(
                    out,
                    "\n      {:>7.3} ms ({:.1}, {:.3}) {name}",
                    ms(s[1], "graphics") / f,
                    s[0] as f64 / f,
                    ms(s[2], "graphics")
                );
            }
        }
        self.queues.clear();
        self.consumers.clear();
        out
    }
}

/// The consumer of `label` on the queue named `queue`, made when first
/// seen. Its ticks are of that queue's clock.
fn consumer<'a>(consumers: &'a mut HashMap<Key, Consumer>, label: &Label, queue: &'static str) -> &'a mut Consumer {
    let q = queue.as_ptr() as usize;
    let key = match label {
        Label::Title { who, .. } if *who != 0 => Key(0, *who, 0, q),
        Label::Title { queue: host, .. } => Key(1, u64::from(*host), 0, q),
        Label::Layer(name) => Key(2, name.as_ptr() as u64, name.len() as u32, q),
        Label::Site(at) => Key(3, at.file().as_ptr() as u64, at.line(), q),
    };
    consumers.entry(key).or_insert_with(|| Consumer {
        queue,
        name: match label {
            Label::Title { who, .. } if *who != 0 => format!("{} [{queue}]", who_name(*who)),
            Label::Title { .. } => format!("title list not tagged (sent at once) [{queue}]"),
            Label::Layer(name) => format!("{name} [{queue}]"),
            Label::Site(at) => format!("list sent at {}:{} [{queue}]", short_file(at.file()), at.line()),
        },
        ..Default::default()
    })
}

fn short_file(file: &str) -> &str {
    file.rsplit(['/', '\\']).next().unwrap_or(file)
}

fn short(text: &str, most: usize) -> String {
    if text.len() <= most {
        return text.to_owned();
    }
    let mut end = most;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &text[..end])
}

/// Of two sets of spans (our clock), the time covered by either and by
/// both.
fn union_and_overlap(a: &[(i64, i64)], b: &[(i64, i64)]) -> (i64, i64) {
    let merge = |spans: &[(i64, i64)]| -> Vec<(i64, i64)> {
        let mut s: Vec<(i64, i64)> = spans.iter().copied().filter(|(x, y)| y > x).collect();
        s.sort_unstable();
        let mut out: Vec<(i64, i64)> = Vec::with_capacity(s.len());
        for (x, y) in s {
            match out.last_mut() {
                Some(last) if x <= last.1 => last.1 = last.1.max(y),
                _ => out.push((x, y)),
            }
        }
        out
    };
    let (a, b) = (merge(a), merge(b));
    let len = |s: &[(i64, i64)]| s.iter().map(|(x, y)| y - x).sum::<i64>();
    let (mut i, mut j, mut both) = (0, 0, 0i64);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if y > x {
            both += y - x;
        }
        if a[i].1 < b[j].1 { i += 1 } else { j += 1 }
    }
    (len(&a) + len(&b) - both, both)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn who_packs_queue_submission_and_place() {
        let w = who(Submission { queue: 3, number: 17 }, 5);
        assert_eq!(w >> 63, 1);
        assert_eq!((w >> 40) & 0xFF, 3);
        assert_eq!((w >> 16) & 0xFFFF, 17);
        assert_eq!(w & 0xFFFF, 5);
        assert_ne!(who(Submission { queue: 0, number: 0 }, 0), 0, "a tagged list is never 0");
    }

    #[test]
    fn union_and_overlap_of_spans() {
        let a = [(0, 10), (20, 30), (5, 12)];
        let b = [(8, 22), (40, 50)];
        // a: [0,12] [20,30] = 22; b: [8,22] [40,50] = 24; both: [8,12] + [20,22] = 6.
        assert_eq!(union_and_overlap(&a, &b), (22 + 24 - 6, 6));
        assert_eq!(union_and_overlap(&a, &[]), (22, 0));
    }

    #[test]
    fn short_cuts_at_a_character() {
        assert_eq!(short("abc", 5), "abc");
        assert_eq!(short("abcdef", 3), "abc...");
        assert_eq!(short("aéb", 2), "a...");
    }

    #[test]
    fn our_clock_and_the_queues_agree() {
        let clock = (1_000_000u64, 5_000_000i64);
        let hz = qpc_hz() as u64;
        // Same rate: a tick is a tick.
        assert_eq!(ours(1_000_100, hz, clock), 5_000_100);
        assert_eq!(ticks_at(5_000_100, hz, clock), 1_000_100);
    }
}
