//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_UPLOAD_ARENA_SHARED=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// Texture events' upload arenas (`crate::texevents`): one thread makes the
/// next arena while the others wait for it, arenas made and not needed are
/// kept as spares, and the next is made in the background while the current
/// one is in use (`LARP_UPLOAD_ARENA_SHARED`, default on). Off: every
/// thread short of room makes an arena of its own and all but one are let go.
#[inline]
pub(crate) fn upload_arena_shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_ARENA_SHARED", "shared texture upload arenas")
}

/// Heaps of placed buffers (`crate::heaps`): one thread at a time makes a
/// heap of a kind and the others short of room wait for it; upload heaps are
/// made ahead in the background when their room runs low
/// (`LARP_HEAP_GROW_ONE`, default on).
#[inline]
pub(crate) fn heap_grow_one() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_HEAP_GROW_ONE",
        "one heap creation per kind at a time, upload heaps ahead",
    )
}

/// Read-only title textures committed not resident and made resident by the
/// paging queue, the host queues waiting for it (`crate::residency`,
/// `LARP_ASYNC_RESIDENT`, default on).
#[inline]
pub(crate) fn async_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_ASYNC_RESIDENT", "asynchronous residency of new read-only textures")
}

/// Refill spares in the background once a quarter of the arena is used.
#[inline]
pub(crate) fn upload_arena_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_ARENA_AHEAD", "background texture upload arena refill")
}

/// Retain bounded upload capacity across bursts, subject to memory pressure.
#[inline]
pub(crate) fn upload_heap_retain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_HEAP_RETAIN", "bounded upload heap reserve")
}

/// The `VODKA_*` submit-thread switches below. `VODKA_*` (not `LARP_*`)
/// keeps them out of the pipeline warm manifest's identity
/// (`crate::pipeline::manifest`): none changes a pipeline.
#[cfg(test)]
pub(crate) const VODKA_SWITCHES: &[&str] = &[
    PARK_CLOSE,
    FOLD_BARRIERS,
    COPY_GATE,
    FILL_NOW,
    SINGLES_AT_ONCE,
    PRIORITY_CACHE,
    HEAP_PASS_NOWAIT,
    LPT_FIXED_PRIORITY,
    NO_CONST_POOL,
    RT_REFIT,
    COPY_RUNS,
    COPIES_ON_GRAPHICS,
    GPU_TIMING,
    GPU_PROFILE,
    SERIAL_FRAMES,
    PRESENT_GATE_WAIT,
    RT_FULL_BARRIERS,
    PROMOTED_RECHECK,
    AHEAD_SPLIT,
    EARLY_PRELUDE,
    EARLY_MIPS,
    PRESENT_AHEAD,
    BARRIER_CENSUS,
    BARRIER_DROP,
    BARRIER_JOIN,
    GPU_RANK,
    KNOCK,
    INDIRECT_CENSUS,
    MESH_EPOCH,
    MESH_EPOCH_CHECK,
    DRAW_STATS,
    HEAP_PREPASS,
    SUBMIT_STATS,
    HEAP_PASS_LEAN,
    RECORD_RESTORE_LATE,
    THIN_OWNER_BOOST,
    GEOM_TILE_HEAPS,
];

const HEAP_PASS_LEAN: &str = "VODKA_HEAP_PASS_LEAN";

/// `VODKA_HEAP_PASS_LEAN=1` or `=holds` (default off): the once-a-frame heap
/// buffer-view pass (`crate::draw`'s `heap_buffers`) holds its lock for
/// less, and is not left off the CPU holding it. Its list's holds of the
/// copies that are only held (some 4,000 `Arc` clones and map inserts) are
/// made after the lock, not under it; the refreshes it queues and the frame
/// stamp stay under it, in the same order. The pass's thread runs at
/// `THREAD_PRIORITY_HIGHEST` while it holds the lock and is put back after
/// (`PassBoost`), as is the pre-pass's (`VODKA_HEAP_PREPASS`); `=holds`
/// moves the holds only and changes no priority ([`heap_pass_boost`]).
/// Off: as before. Read once.
#[inline]
pub(crate) fn heap_pass_lean() -> bool {
    heap_pass_lean_mode().0
}

/// [`heap_pass_lean`] with the lock holder raised (`=1`, not `=holds`).
#[inline]
pub(crate) fn heap_pass_boost() -> bool {
    heap_pass_lean_mode().1
}

fn heap_pass_lean_mode() -> (bool, bool) {
    static MODE: OnceLock<(bool, bool)> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(HEAP_PASS_LEAN).ok();
        let mode = heap_pass_lean_of(value.as_deref());
        tracing::info!(
            on = mode.0,
            boost = mode.1,
            value = value.as_deref().unwrap_or(""),
            "perf: heap buffer-view pass: holds after its lock; with boost, its thread raised while it holds it ({HEAP_PASS_LEAN})"
        );
        mode
    })
}

/// [`heap_pass_lean_mode`] of a value: `1`/`on`/`true`/`yes` both,
/// `holds` the holds only, anything else neither.
fn heap_pass_lean_of(value: Option<&str>) -> (bool, bool) {
    if opt_in(value) {
        return (true, true);
    }
    let holds = value.map(str::trim).is_some_and(|v| v.eq_ignore_ascii_case("holds"));
    (holds, false)
}

const SUBMIT_STATS: &str = "VODKA_SUBMIT_STATS";

/// `VODKA_SUBMIT_STATS=1`, a measurement (default off; nothing sent
/// changes): a `submit stats:` line with the frame line says where the
/// submitting threads' time goes, per frame: each stage of
/// `crate::host::Host::submit` and the places around it (the same stages
/// the profiler's submit zones mark, `crate::submitzones`), the per-list
/// loop's parts (the steps, the preludes and folded barriers, the
/// maintenance lists recorded and closed, the parked title lists' native
/// `Close`), and the steps by kind (count and microseconds). Each step is
/// timed, so the loop runs a little slower with it on. Read once.
#[inline]
pub(crate) fn submit_stats() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(SUBMIT_STATS).ok().as_deref());
        tracing::info!(on, "perf: where the submitting threads' time goes, a line with the frame line ({SUBMIT_STATS})");
        on
    })
}

const COPY_RUNS: &str = "VODKA_COPY_RUNS";

/// `VODKA_COPY_RUNS=1`, a test of GPU time (default off): copies on the
/// card that follow one another in a title list with nothing between them
/// (the title's buffer copies of memory the GPU owns, `crate::list`
/// `copy_owned`; a list's constants copied on the card,
/// `crate::host::HostList::card_constants_at` / `card_srv_padded`) share
/// one wait before the first and one behind the last, where each had its
/// own two (`crate::barriers::runs`). A copy whose ranges meet an earlier
/// copy's of the run (one of them writing) ends the run first. The wait
/// before a constants copy no longer names the list's constants buffer: the
/// copy writes bytes of it no command has read since it was handed out.
/// Off: every copy waits as before. Read once.
#[inline]
pub(crate) fn copy_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(COPY_RUNS).ok().as_deref());
        tracing::info!(on, "perf: back-to-back copies on the card share their waits ({COPY_RUNS})");
        on
    })
}

const PROMOTED_RECHECK: &str = "VODKA_PROMOTED_RECHECK";

/// `VODKA_PROMOTED_RECHECK=1`, a measurement for flicker (default off;
/// nothing drawn changes): a promoted root view (`LARP_PROMOTE_BINDINGS`,
/// since 0.7.2) is the address its view record names when the bind is
/// translated, where a table's view is read by the card when it runs. Each
/// promoted constant or buffer bind reads its record again at its list's
/// submission (`crate::draw::promoted_recheck`, through the kernel-safe
/// title read), and a `promoted records:` line says how many the title had
/// written again since the bind and how many of those now name other
/// constants. Binds a `LARP_PROMOTED_STAGE_CACHE` hit makes are not read
/// at all, so run it with `LARP_PROMOTED_STAGE_CACHE=0` to see every one.
/// Costs a small allocation and a 32-byte read per promoted bind. Read once.
#[inline]
pub(crate) fn promoted_recheck() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(PROMOTED_RECHECK).ok().as_deref());
        tracing::info!(on, "perf: promoted binds' view records read again at submission ({PROMOTED_RECHECK})");
        on
    })
}

const COPIES_ON_GRAPHICS: &str = "VODKA_COPIES_ON_GRAPHICS";

/// `VODKA_COPIES_ON_GRAPHICS=1`, a test of GPU idle (default off): the
/// uploads that went to the copy queue (`crate::host::Host::copy_send`: the
/// fed heap's bytes, taken buffers and buffer objects, pieces) go to the
/// graphics queue instead, in an `ExecuteCommandLists` of their own ahead of
/// the submission, which the queue runs in order. The graphics queue then
/// has no wait for the copy queue to make (`Host::behind_copies`), whose
/// round trip through the system's scheduler left it idle. A compute queue
/// submission goes behind them as behind the layer's other sends to the
/// graphics queue (`Host::sends_signal`); the graphics queue does not wait
/// for compute work in the air for them, as the copy queue did not. Read
/// once.
#[inline]
pub(crate) fn copies_on_graphics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(COPIES_ON_GRAPHICS).ok().as_deref());
        tracing::info!(on, "perf: copy-queue uploads sent on the graphics queue ({COPIES_ON_GRAPHICS})");
        on
    })
}

const GPU_TIMING: &str = "VODKA_GPU_TIMING";

/// `VODKA_GPU_TIMING=1`, a measurement (default off): a timestamp of the
/// card's ahead of and behind each `Barrier` call of the layer's into a
/// title list on the graphics queue, read when the list's flight lands
/// (nothing waits for them), and a `gpu barriers:` line every ~10 s with
/// the barriers line (`crate::barriers::gputime`). Read once.
#[inline]
pub(crate) fn gpu_timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(GPU_TIMING).ok().as_deref());
        tracing::info!(on, "perf: card timestamps around barrier calls ({GPU_TIMING})");
        on
    })
}

const GPU_PROFILE: &str = "VODKA_GPU_PROFILE";

/// `VODKA_GPU_PROFILE=1`, a measurement (default off): a timestamp of the
/// card's between every two lists of every `ExecuteCommandLists` the layer
/// makes, on every queue (graphics, compute, copy), and around the layer's
/// work inside the title's lists (ray-tracing builds, upscalers,
/// sharpening); read by a thread of its own a few frames later (nothing
/// waits for them), and a `gpu profile:` block every ~10 s: each queue's
/// busy and idle time a frame, the heaviest lists by title submission or
/// by the layer's name for them with their draws and dispatches, and where
/// the queues stood idle (`crate::gpuprofile`). Costs one small list more
/// on the card per list sent. Read once.
#[inline]
pub(crate) fn gpu_profile() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(GPU_PROFILE).ok().as_deref());
        tracing::info!(on, "perf: card timestamps between every list sent, on every queue ({GPU_PROFILE})");
        on
    })
}

const SERIAL_FRAMES: &str = "VODKA_SERIAL_FRAMES";

/// [`serial_frames`]: after each present the title goes on only once the
/// card has run everything sent to it.
pub(crate) const SERIAL_PRESENT: u8 = 1;
/// [`serial_frames`]: as [`SERIAL_PRESENT`], and after each of the title's
/// `ExecuteCommandLists` too.
pub(crate) const SERIAL_SUBMIT: u8 = 2;

/// `VODKA_SERIAL_FRAMES`, a test of flicker (default off): frames do not
/// overlap on the card. `1`/`on`/`true`/`yes`: after each present, the
/// presenting title thread waits until every submission sent to the card so
/// far has run (`crate::host::settle_serial`) before it goes on, so the
/// title cannot write the next frame's bytes while the card still runs this
/// one. `submit` (or `all`, `2`): the same after every title submission as
/// well. What a queue holds at a fence or memory-value wait is not waited
/// for (it is not on the card), so this cannot wait for the title itself.
/// Costs the overlap of CPU and card: expect much lower frame rates,
/// lowest with `submit`. Read once.
#[inline]
pub(crate) fn serial_frames() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(SERIAL_FRAMES).ok();
        let mode = serial_frames_of(value.as_deref());
        tracing::info!(
            mode,
            value = value.as_deref().unwrap_or(""),
            "perf: frames serialised on the card, 0 off, 1 at each present, 2 at each submission too ({SERIAL_FRAMES})"
        );
        mode
    })
}

fn serial_frames_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some(v) if v == "2" || v.eq_ignore_ascii_case("submit") || v.eq_ignore_ascii_case("all") => SERIAL_SUBMIT,
        v if opt_in(v) => SERIAL_PRESENT,
        _ => 0,
    }
}

const PRESENT_GATE_WAIT: &str = "VODKA_PRESENT_GATE_WAIT";

/// [`present_gate_wait`] for `1`/`on`/`true`/`yes`, in milliseconds.
const PRESENT_GATE_WAIT_MS: u64 = 25;
/// The longest [`present_gate_wait`] taken, in milliseconds.
const PRESENT_GATE_WAIT_MOST_MS: u64 = 1000;

/// `VODKA_PRESENT_GATE_WAIT`, a test of flicker (default off): at the
/// title's present, before what the queues still hold is run with its waits
/// passed unmet (`crate::queue::present`: the title's CPU gate word, stored
/// by a job nothing on its CPU waits for, and fence waits), the queues are
/// looked at again until they hold nothing or this long has passed; then
/// the present goes on as before. `1`/`on`/`true`/`yes`: 25 ms; a number
/// of milliseconds from 2 to 1000: that long. On the console the present
/// waits behind those waits on the card; here the lists behind an unmet
/// gate read title memory as it is at the present. Costs at most that long
/// a frame, only while something is held. Read once.
#[inline]
pub(crate) fn present_gate_wait() -> Option<std::time::Duration> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    MS.get_or_init(|| {
        let value = std::env::var(PRESENT_GATE_WAIT).ok();
        let ms = present_gate_wait_of(value.as_deref());
        tracing::info!(
            ms = ms.unwrap_or(0),
            value = value.as_deref().unwrap_or(""),
            "perf: the present waits for what the queues hold, ms, 0 off ({PRESENT_GATE_WAIT})"
        );
        ms
    })
    .map(std::time::Duration::from_millis)
}

fn present_gate_wait_of(value: Option<&str>) -> Option<u64> {
    let v = value?.trim();
    if opt_in(Some(v)) {
        return Some(PRESENT_GATE_WAIT_MS);
    }
    v.parse::<u64>().ok().filter(|ms| (2..=PRESENT_GATE_WAIT_MOST_MS).contains(ms))
}

const RT_FULL_BARRIERS: &str = "VODKA_RT_FULL_BARRIERS";

/// `VODKA_RT_FULL_BARRIERS=1`, a test of flicker (default off): a full
/// barrier (a global UAV barrier and an enhanced `SYNC_ALL`/`ACCESS_COMMON`
/// global one) before and after every batch of ray-tracing structure builds
/// and every structure copy, between every two builds, before every instance
/// pass, and at every bind of a program that traces a structure
/// (`crate::rt`). Off: the scoped barriers as before. Costs card time where
/// the structures are built and traced. Read once.
#[inline]
pub(crate) fn rt_full_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(RT_FULL_BARRIERS).ok().as_deref());
        tracing::info!(on, "perf: full barriers around ray-tracing builds and before traces ({RT_FULL_BARRIERS})");
        on
    })
}

const RT_REFIT: &str = "VODKA_RT_REFIT";

/// `VODKA_RT_REFIT=1`, a test of GPU time (default off): a bottom level the
/// title builds in full again at the same address, with the same layout, is
/// updated in place from the structure standing there instead
/// (`PERFORM_UPDATE`, `crate::rt`), and every bottom level the title builds
/// without compaction is built (and sized at its prebuild) with
/// `ALLOW_UPDATE` so it can be. One in every few of such rebuilds is still
/// made in full. Off: every build is made as the title asks. Read once.
#[inline]
pub(crate) fn rt_refit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(RT_REFIT).ok().as_deref());
        tracing::info!(on, "perf: same-layout BLAS rebuilds made as in-place updates ({RT_REFIT})");
        on
    })
}

const NO_CONST_POOL: &str = "VODKA_NO_CONST_POOL";

/// `VODKA_NO_CONST_POOL=1`, a test of flicker (default off): each title
/// list keeps one device-local buffer of 1 MiB of its own for its copies of
/// constants on the card (`HostList::card_constants`), made at its first
/// copy, reused from its start at every reset and let go only with the list,
/// as before 0.7.2; past 1 MiB a list's copies fall back as they did then.
/// Off: the slabs are taken from and returned to the shared spare pool
/// (`CardConstPool`) at each reset. Read once.
#[inline]
pub(crate) fn no_const_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(NO_CONST_POOL).ok().as_deref());
        tracing::info!(on, "perf: a constants buffer of its own per list, no shared slabs ({NO_CONST_POOL})");
        on
    })
}

const HEAP_PASS_NOWAIT: &str = "VODKA_HEAP_PASS_NOWAIT";

/// `VODKA_HEAP_PASS_NOWAIT=1`, a test of frame rate against stale data: a
/// list that finds the heap's buffer-view pass running on another thread
/// (`crate::draw::State::heap_buffers`) does not wait for it and goes on as
/// a list after the pass does, with the views and bytes as they are
/// (possibly last frame's). Default off (`1`/`on`/`true`/`yes` turn it on;
/// unset or anything else: every such list waits, as before). Read once.
#[inline]
pub(crate) fn heap_pass_nowait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var(HEAP_PASS_NOWAIT).ok();
        let on = opt_in(value.as_deref());
        tracing::info!(
            on,
            value = value.as_deref().unwrap_or(""),
            "perf: lists go on without waiting for a running heap buffer-view pass ({HEAP_PASS_NOWAIT})"
        );
        on
    })
}

/// Whether a default-off switch's value turns it on: `1`, `on`, `true` or
/// `yes` (any case, trimmed).
fn opt_in(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| {
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
    })
}

const AHEAD_SPLIT: &str = "VODKA_AHEAD_SPLIT";

/// `VODKA_AHEAD_SPLIT=1` (default off): with `LARP_SUBMIT_AHEAD=1`, a large
/// title submission is split as `LARP_SEND_AS_PREPARED` splits it on the
/// path without submit-ahead (`crate::host::sendprep::execute_detached`):
/// each group goes to the queue once prepared, so the GPU runs the first
/// while `larp-submit-ahead` prepares the rest. The cuts are planned on
/// `larp-submit-ahead` under the submission lock, over the lists the title
/// thread detached, with the same checks; any doubt sends the submission
/// whole. Needs `LARP_SEND_AS_PREPARED` live (its default). Read once.
#[inline]
pub(crate) fn ahead_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(AHEAD_SPLIT).ok().as_deref());
        tracing::info!(on, "perf: submit-ahead submissions sent group by group as prepared ({AHEAD_SPLIT})");
        on
    })
}

const EARLY_PRELUDE: &str = "VODKA_EARLY_PRELUDE";

/// `VODKA_EARLY_PRELUDE=1` (default off): the layer's lists a submission
/// sends ahead of its title lists (uploads into texture objects, the fed
/// heap's first drain, taken buffers' bytes), which `LARP_COALESCE_SENDS`
/// holds for the submission's one `ExecuteCommandLists`, go to the graphics
/// queue before the title lists' preparation starts, as they already do
/// when that preparation has to wait for flights (`Host::flush_prelude_sends`).
/// What is made later in the preparation is still held as before. Read once.
#[inline]
pub(crate) fn early_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(EARLY_PRELUDE).ok().as_deref());
        tracing::info!(on, "perf: layer lists ahead of a submission sent before its preparation ({EARLY_PRELUDE})");
        on
    })
}

const EARLY_MIPS: &str = "VODKA_EARLY_MIPS";

/// `VODKA_EARLY_MIPS=1` (default off): the mip handles' copies queued so far
/// (`crate::mips`) are recorded and sent before the title lists'
/// preparation, behind the alias pool's tile mappings, instead of after it
/// at the texture send; what is queued during the preparation goes at the
/// texture send as before. Implies `VODKA_EARLY_PRELUDE`'s send. Read once.
#[inline]
pub(crate) fn early_mips() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(EARLY_MIPS).ok().as_deref());
        tracing::info!(on, "perf: mip handles' copies sent before a submission's preparation ({EARLY_MIPS})");
        on
    })
}

const PRESENT_AHEAD: &str = "VODKA_PRESENT_AHEAD";

/// `VODKA_PRESENT_AHEAD=1` (default off; needs `LARP_SUBMIT_AHEAD`): the
/// title's present no longer waits for `larp-submit-ahead` to have run
/// every submission queued before it. The host's part of the present (what
/// the queues still hold run, the copy to the swap chain and its Present)
/// is queued on `larp-submit-ahead` as one more call, in the title's call
/// order, so the card gets the same lists in the same order; the title
/// goes on with its next frame meanwhile. At most one present is queued:
/// the next present waits for the one before it to have run. A present
/// with frame generation, Frame Warp, frame captures, `VODKA_SERIAL_FRAMES`
/// or `VODKA_PRESENT_GATE_WAIT` runs as before (`crate::queue::present`).
/// Read once.
#[inline]
pub(crate) fn present_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(PRESENT_AHEAD).ok().as_deref());
        tracing::info!(on, "perf: the title's present queued on larp-submit-ahead, not waited for ({PRESENT_AHEAD})");
        on
    })
}

const BARRIER_DROP: &str = "VODKA_BARRIER_DROP";

/// `VODKA_BARRIER_DROP=title-buffer|title-all`, a DIAGNOSTIC (default off;
/// the picture is expected to be wrong with it): an upper bound of what the
/// title's barriers cost the card. 1, `title-buffer`: the title's buffer
/// barrier entries (each a global barrier on the host) are not recorded,
/// except those ordering indirect arguments or counts after them
/// (`Global::orders_indirect`, SyncAfter ALL included), those with copy or
/// resolve sync or access, and those with ray-tracing sync or access.
/// 2, `title-all`: also the title's texture entries that change no layout
/// (same layout before and after, no discard, not a depth twin's), and
/// the unordered-access barriers of its legacy `ResourceBarrier` calls.
/// Layout transitions, aliasing barriers, pipeline syncs and every barrier
/// of the layer's own (copies, uploads, residency, upscalers, ray-tracing
/// builds, present) stay. Counts on the `barriers:` line. Read once.
#[inline]
pub(crate) fn barrier_drop() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let value = std::env::var(BARRIER_DROP).ok();
        let level = barrier_drop_of(value.as_deref());
        let what = match level {
            0 => "nothing",
            1 => "title buffer barriers (global on the host) except indirect-ordering, copy/resolve and ray-tracing ones",
            _ => "title buffer barriers (as title-buffer), title texture barriers without a layout change, title legacy UAV barriers",
        };
        tracing::info!(
            level,
            value = value.as_deref().unwrap_or(""),
            "perf: DIAGNOSTIC barrier drop, wrong rendering expected: drops {what}; layout transitions, aliasing, \
             pipeline syncs and the layer's own barriers stay ({BARRIER_DROP})"
        );
        level
    })
}

/// [`barrier_drop`]'s level for a value.
fn barrier_drop_of(value: Option<&str>) -> u8 {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "buffer" | "title-buffer") => 1,
        Some("2" | "all" | "title-all") => 2,
        _ => 0,
    }
}

const GPU_RANK: &str = "VODKA_GPU_RANK";

/// `VODKA_GPU_RANK` (default off): which pipelines and title lists take
/// the card's time, sampled one frame in N (`crate::gpurank`): `1`, `on`:
/// N = 16; a number from 2: N; `all`: every frame. 0: off. Read once.
#[inline]
pub(crate) fn gpu_rank() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let value = std::env::var(GPU_RANK).ok();
        let every = gpu_rank_of(value.as_deref());
        tracing::info!(
            every,
            "perf: GPU time by pipeline and title list, sampled one frame in `every` (0: off) ({GPU_RANK})"
        );
        every
    })
}

/// [`gpu_rank`]'s one frame in N for a value (0: off).
fn gpu_rank_of(value: Option<&str>) -> u32 {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("" | "0" | "off" | "false") => 0,
        Some("1" | "on" | "true" | "yes") => 16,
        Some("all" | "every") => 1,
        Some(n) => n.parse::<u32>().map_or(16, |n| n.max(1)),
    }
}

const INDIRECT_CENSUS: &str = "VODKA_INDIRECT_CENSUS";

/// `VODKA_INDIRECT_CENSUS=1` (default off): the b35/b36 census of the
/// title's indirect executions (`crate::draw` `indirect_census`,
/// `mesh_census`) and its `indirect:` / `indirect mesh:` lines. Off, the
/// draw path does none of its work. Read once.
#[inline]
pub(crate) fn indirect_census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(INDIRECT_CENSUS).ok().as_deref());
        tracing::info!(on, "perf: census of the title's indirect executions ({INDIRECT_CENSUS})");
        on
    })
}

const MESH_EPOCH: &str = "VODKA_MESH_EPOCH";
const MESH_EPOCH_CHECK: &str = "VODKA_MESH_EPOCH_CHECK";

/// `VODKA_MESH_EPOCH=1` (default off): an indirect mesh execution advances
/// its list's indirect epoch only if a stage of its pipeline can store to
/// memory (`crate::draw`), as draws do; the caches the epoch scopes (the
/// promoted-stage cache, the SRV pad caches, the constant raw-SRV cache)
/// last across non-storing mesh draws. `VODKA_MESH_EPOCH_CHECK=1`
/// (diagnostic) implies it and checks it ([`mesh_epoch_check`]). Read once.
#[inline]
pub(crate) fn mesh_epoch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(MESH_EPOCH).ok().as_deref()) || mesh_epoch_check();
        tracing::info!(on, "perf: mesh draws advance the indirect epoch only when they store ({MESH_EPOCH})");
        on
    })
}

/// `VODKA_MESH_EPOCH_CHECK=1` (diagnostic): the caches keep the old rule's
/// lifetime (every mesh execution ends it), and each result made anew
/// where the new rule would have reused one is compared with it
/// (`crate::draw`, the `mesh epoch:` line). Read once.
#[inline]
pub(crate) fn mesh_epoch_check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(MESH_EPOCH_CHECK).ok().as_deref());
        tracing::info!(on, "perf: DIAGNOSTIC check of the mesh epoch rule ({MESH_EPOCH_CHECK})");
        on
    })
}

const RECORD_RESTORE_LATE: &str = "VODKA_RECORD_RESTORE_LATE";

/// `VODKA_RECORD_RESTORE_LATE=1` (default off): a render phase's priority
/// raise is lowered as the thread next blocks in a title wait, or taken over
/// by its next phase, not as the phase returns (`crate::lateprio`). Read once.
#[inline]
pub(crate) fn record_restore_late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(RECORD_RESTORE_LATE).ok().as_deref());
        tracing::info!(on, "perf: recording priority restored at the next block ({RECORD_RESTORE_LATE})");
        on
    })
}

const THIN_OWNER_BOOST: &str = "VODKA_THIN_OWNER_BOOST";

/// `VODKA_THIN_OWNER_BOOST=1` (default off): while the submitting thread
/// waits in `crate::list::thin::submitted`, the translators of the waited
/// batch are raised to `THREAD_PRIORITY_HIGHEST`, not `ABOVE_NORMAL`
/// (Demand priority mode only). Read once.
#[inline]
pub(crate) fn thin_owner_boost() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(THIN_OWNER_BOOST).ok().as_deref());
        tracing::info!(on, "perf: thin-wait owners raised to HIGHEST ({THIN_OWNER_BOOST})");
        on
    })
}

const GEOM_TILE_HEAPS: &str = "VODKA_GEOM_TILE_HEAPS";

/// `VODKA_GEOM_TILE_HEAPS=1` (default off): the geometry's sparse tiles
/// (`crate::sparse`, `Class::Geometry`) come from the small fixed heaps the
/// ray tracing tiles use (`crate::heaps::Kind::CardTilesFixed`), not the
/// card's buffer heaps, so those can empty and go back. Read once.
#[inline]
pub(crate) fn geom_tile_heaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(GEOM_TILE_HEAPS).ok().as_deref());
        tracing::info!(on, "perf: geometry sparse tiles in small fixed heaps ({GEOM_TILE_HEAPS})");
        on
    })
}

const DRAW_STATS: &str = "VODKA_DRAW_STATS";

/// `VODKA_DRAW_STATS=1` (default off): the costlier counters of the
/// `per-draw:` line (`crate::drawstats`). Read once.
#[inline]
pub(crate) fn draw_stats() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(DRAW_STATS).ok().as_deref());
        tracing::info!(on, "perf: per-draw bookkeeping counters ({DRAW_STATS})");
        on
    })
}

const KNOCK: &str = "VODKA_KNOCK";

/// Knockouts of [`knock`].
pub(crate) const KNOCK_INDIRECT_MESH: u8 = 1;
pub(crate) const KNOCK_MESH_PS: u8 = 2;
pub(crate) const KNOCK_MESH_CULL: u8 = 3;
pub(crate) const KNOCK_MESH_NULL: u8 = 4;

/// `VODKA_KNOCK` (default off), a DIAGNOSTIC: the picture is wrong on
/// purpose. `indirect_mesh`: the title's indirect mesh dispatches are not
/// recorded (what they cost in all). `mesh_ps`: mesh pipelines are made
/// without their pixel shader (what shading costs). `mesh_cull`: indirect
/// mesh dispatches run with empty scissor rectangles (mesh shaders run,
/// nothing is rasterized or shaded). `mesh_null`: indirect mesh
/// dispatches run with the title's arguments on a twin pipeline whose mesh
/// shader emits nothing (`crate::knock`). Nothing else changes: no fence, count
/// buffer or barrier is skipped. Read once.
#[inline]
pub(crate) fn knock() -> u8 {
    static WHICH: OnceLock<u8> = OnceLock::new();
    *WHICH.get_or_init(|| {
        let which = knock_of(std::env::var(KNOCK).ok().as_deref());
        if which != 0 {
            tracing::warn!(which, "perf: DIAGNOSTIC knockout, the picture is wrong on purpose ({KNOCK})");
        }
        which
    })
}

/// [`knock`]'s knockout for a value.
fn knock_of(value: Option<&str>) -> u8 {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("indirect_mesh" | "indirect-mesh") => KNOCK_INDIRECT_MESH,
        Some("mesh_ps" | "mesh-ps") => KNOCK_MESH_PS,
        Some("mesh_cull" | "mesh-cull" | "mesh_scissor") => KNOCK_MESH_CULL,
        Some("mesh_null" | "mesh-null") => KNOCK_MESH_NULL,
        _ => 0,
    }
}

const BARRIER_JOIN: &str = "VODKA_BARRIER_JOIN";

/// `VODKA_BARRIER_JOIN=1` (default off): a wait of the layer's own
/// (`crate::barriers::wait`, the scoped copy waits) recorded while title
/// barriers are queued on the list goes into the same `Barrier` call as
/// them instead of a second call, and title calls the queue would split
/// (textures queued, global entries next) join too. What the two calls
/// ordered one after the other is kept: wherever the first's sync after
/// meets the second's sync before, a global barrier from the first's
/// before to the second's after is added and texture syncs are widened
/// (`crate::barriers::join`). Counts on the `barriers:` line. Read once.
#[inline]
pub(crate) fn barrier_join() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(BARRIER_JOIN).ok().as_deref());
        tracing::info!(on, "perf: the layer's waits and split title calls join the queued title barriers ({BARRIER_JOIN})");
        on
    })
}

const BARRIER_CENSUS: &str = "VODKA_BARRIER_CENSUS";

/// `VODKA_BARRIER_CENSUS=1`, a measurement (default off; nothing recorded
/// changes): each host list's draws, dispatches and indirect executions are
/// given the title memory they read and write, and the title's barrier
/// calls of global barriers only are followed as if held back until a
/// command meets the work before them; a `barrier hazards:` line every
/// ~10 s with the barriers line says, per frame, how many order no data
/// hazard (would merge), how many order a real one, and how many the host
/// cannot tell (`crate::barriers::census`). Costs CPU time on the
/// recording threads and one idle background thread that analyses each
/// shader once. Read once.
#[inline]
pub(crate) fn barrier_census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(BARRIER_CENSUS).ok().as_deref());
        tracing::info!(on, "perf: census of the data hazards the title's barriers order ({BARRIER_CENSUS})");
        on
    })
}

const HEAP_PREPASS: &str = "VODKA_HEAP_PREPASS";

/// The pre-pass's period when `VODKA_HEAP_PREPASS` is on but names none.
const HEAP_PREPASS_DEFAULT_MS: u32 = 4;

/// `VODKA_HEAP_PREPASS=1` or `=<ms>` (default off): a thread of its own
/// (`larp-heap-prepass`) looks every `<ms>` milliseconds (`1..=50`; `1`/`on`
/// take 4) at the view heap's buffer-view slots something named since the
/// last look, as the once-a-frame heap buffer-view pass does
/// (`crate::draw`'s `prepass`), so that pass, on a translating thread with
/// the lists that meet it waiting, has fewer to look at. The pass still
/// queues every copy's refresh on its list and publishes the frame as
/// before. A look tries the pass's lock and does nothing if a pass runs.
/// Off: the frame pass alone, as before. Read once.
#[inline]
pub(crate) fn heap_prepass_ms() -> Option<u32> {
    static MS: OnceLock<Option<u32>> = OnceLock::new();
    *MS.get_or_init(|| {
        let value = std::env::var(HEAP_PREPASS).ok();
        let ms = heap_prepass_of(value.as_deref());
        tracing::info!(
            on = ms.is_some(),
            period_ms = ms.unwrap_or(0),
            value = value.as_deref().unwrap_or(""),
            "perf: heap buffer-view pre-pass between frame passes ({HEAP_PREPASS})"
        );
        ms
    })
}

/// [`heap_prepass_ms`] of a value: `1`/`on`/`true`/`yes` the default
/// period, `2..=50` that many milliseconds, anything else off.
fn heap_prepass_of(value: Option<&str>) -> Option<u32> {
    if opt_in(value) {
        return Some(HEAP_PREPASS_DEFAULT_MS);
    }
    value.map(str::trim).and_then(|v| v.parse::<u32>().ok()).filter(|ms| (2..=50).contains(ms))
}

const PARK_CLOSE: &str = "VODKA_PARK_CLOSE";
const FOLD_BARRIERS: &str = "VODKA_FOLD_BARRIERS";
const COPY_GATE: &str = "VODKA_COPY_GATE";
const FILL_NOW: &str = "VODKA_FILL_NOW";
const SINGLES_AT_ONCE: &str = "VODKA_SINGLES_AT_ONCE";

/// The most `VODKA_SINGLES_AT_ONCE` takes: a list holds what it took until
/// its submission has run, the rest of a run unused.
const SINGLES_AT_ONCE_MOST: u32 = 256;

/// `VODKA_SINGLES_AT_ONCE=<n>`: the single dynamic view slots a list takes
/// from its heap at a time (`crate::draw::State::single`, one take of the
/// heap's lock each), `1..=256`; unset or anything else: `default`. The
/// heap still takes fewer when its free slots run low
/// (`crate::descriptor::host::HostHeap::dynamic_batch`). Read once.
#[inline]
pub(crate) fn singles_at_once(default: u32) -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        let value = std::env::var(SINGLES_AT_ONCE).ok();
        let n = singles_at_once_of(value.as_deref(), default);
        if value.is_some() {
            tracing::info!(n, value = value.as_deref().unwrap_or(""), "perf: single view slots a list takes at a time ({SINGLES_AT_ONCE})");
        }
        n
    })
}

fn singles_at_once_of(value: Option<&str>, default: u32) -> u32 {
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|n| (1..=SINGLES_AT_ONCE_MOST).contains(n))
        .unwrap_or(default)
}

/// `crate::threadprio`: a thread's priority kept between the render
/// phases' priority wrappers (default on; `0`/`off` asks the system each time).
pub(crate) const PRIORITY_CACHE: &str = "VODKA_PRIORITY_CACHE";

/// `VODKA_LPT_FIXED_PRIORITY=1` (default off): the subrender workers are
/// held at the recording priority from their first task on, and their
/// phases' priority wrappers neither raise nor restore (`crate::threadprio`).
const LPT_FIXED_PRIORITY: &str = "VODKA_LPT_FIXED_PRIORITY";

/// [`LPT_FIXED_PRIORITY`], read once.
#[inline]
pub(crate) fn lpt_fixed_priority() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opt_in(std::env::var(LPT_FIXED_PRIORITY).ok().as_deref());
        tracing::info!(on, "perf: subrender workers held at the recording priority ({LPT_FIXED_PRIORITY})");
        on
    })
}

/// [`fill_now`] kinds, a bit each.
pub(crate) const FILL_NOW_TABLE: u8 = 1;
pub(crate) const FILL_NOW_ROOT: u8 = 2;
pub(crate) const FILL_NOW_UPLOAD: u8 = 4;
pub(crate) const FILL_NOW_FOOTPRINT: u8 = 8;

/// `VODKA_FILL_NOW`, a test of flicker: the kinds of fill of the list's
/// upload memory from title memory (`HostList::defer_fill`) made when they
/// are recorded instead of when the list is submitted, as `crate::hairtables`
/// does for the hair colour tables (the title can hold the next frame's
/// bytes there by the submission). A comma list of `table`, `root`, `upload`,
/// `footprint`, or `all`; unset or anything else: none (as before).
#[inline]
pub(crate) fn fill_now() -> u8 {
    static KINDS: OnceLock<u8> = OnceLock::new();
    *KINDS.get_or_init(|| {
        let value = std::env::var(FILL_NOW).ok();
        let kinds = fill_now_kinds(value.as_deref());
        if value.is_some() {
            tracing::info!(kinds, value = value.as_deref().unwrap_or(""), "perf: fills read when recorded ({FILL_NOW})");
        }
        kinds
    })
}

fn fill_now_kinds(value: Option<&str>) -> u8 {
    value.map_or(0, |v| {
        v.split(',')
            .map(|k| match k.trim().to_ascii_lowercase().as_str() {
                "table" => FILL_NOW_TABLE,
                "root" => FILL_NOW_ROOT,
                "upload" => FILL_NOW_UPLOAD,
                "footprint" => FILL_NOW_FOOTPRINT,
                "all" => FILL_NOW_TABLE | FILL_NOW_ROOT | FILL_NOW_UPLOAD | FILL_NOW_FOOTPRINT,
                _ => 0,
            })
            .fold(0, |a, b| a | b)
    })
}

/// A title list's native `Close` parked for the submitter, which may append
/// the submission's maintenance to it (`HostList::close_title`,
/// `VODKA_PARK_CLOSE`, default on). Off: the thread that closes the title's
/// list closes the native list too, and that maintenance goes into a small
/// list of its own at the same place in the same submission (the path taken
/// already when `MOST_PENDING_CLOSES` lists are parked or with DRED).
#[inline]
pub(crate) fn park_close() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, PARK_CLOSE, "title list closes parked for the submitter")
}

/// A title list that holds only barriers is not sent: the submitter records
/// its barriers again into the submission's maintenance at its place
/// (`HostList::fold_barriers`, `VODKA_FOLD_BARRIERS`, default on). Off: its
/// native list, closed on the title's thread with those barriers, is sent
/// at that place instead, as with DRED.
#[inline]
pub(crate) fn fold_barrier_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, FOLD_BARRIERS, "barrier-only title lists folded into the submitter's prelude")
}

/// The copy queue's lists (`Host::copy_send`) wait for pending texture
/// paging like every host submission (`crate::residency::execute`,
/// `VODKA_COPY_GATE`, default on). Off: they skip that wait; they copy
/// buffers only, and only textures are paged asynchronously.
#[inline]
pub(crate) fn copy_gate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, COPY_GATE, "copy queue waits for texture paging")
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(!flag_on(Some(OsStr::new(v))), "{v:?} should turn the flag off");
        }
    }

    #[test]
    fn fill_now_kinds_parse_a_comma_list() {
        use super::*;
        assert_eq!(fill_now_kinds(None), 0);
        assert_eq!(fill_now_kinds(Some("")), 0);
        assert_eq!(fill_now_kinds(Some("0")), 0);
        assert_eq!(fill_now_kinds(Some("footprint")), FILL_NOW_FOOTPRINT);
        assert_eq!(fill_now_kinds(Some(" Table , root")), FILL_NOW_TABLE | FILL_NOW_ROOT);
        assert_eq!(fill_now_kinds(Some("all")), 15);
        assert_eq!(fill_now_kinds(Some("upload,bogus")), FILL_NOW_UPLOAD);
    }

    #[test]
    fn singles_at_once_takes_a_count_in_range_else_the_default() {
        use super::singles_at_once_of as of;
        assert_eq!(of(None, 16), 16);
        assert_eq!(of(Some(""), 16), 16);
        assert_eq!(of(Some("64"), 16), 64);
        assert_eq!(of(Some(" 32
"), 16), 32);
        assert_eq!(of(Some("1"), 16), 1);
        assert_eq!(of(Some("256"), 16), 256);
        assert_eq!(of(Some("0"), 16), 16);
        assert_eq!(of(Some("257"), 16), 16);
        assert_eq!(of(Some("-4"), 16), 16);
        assert_eq!(of(Some("lots"), 16), 16);
    }

    #[test]
    fn opt_in_switches_are_off_unless_asked() {
        use super::opt_in;
        assert!(!opt_in(None));
        for v in ["", "0", "off", "no", "false", "2", "nowait"] {
            assert!(!opt_in(Some(v)), "{v:?} should leave it off");
        }
        for v in ["1", " 1\r\n", "on", "ON", "true", "Yes"] {
            assert!(opt_in(Some(v)), "{v:?} should turn it on");
        }
    }

    #[test]
    fn heap_pass_lean_takes_holds_or_both() {
        use super::heap_pass_lean_of;
        assert_eq!(heap_pass_lean_of(None), (false, false));
        assert_eq!(heap_pass_lean_of(Some("0")), (false, false));
        assert_eq!(heap_pass_lean_of(Some("1")), (true, true));
        assert_eq!(heap_pass_lean_of(Some(" holds ")), (true, false));
        assert_eq!(heap_pass_lean_of(Some("HOLDS")), (true, false));
    }

    #[test]
    fn heap_prepass_takes_a_period_or_stays_off() {
        use super::heap_prepass_of;
        for v in [None, Some(""), Some("0"), Some("off"), Some("51"), Some("-4"), Some("4ms")] {
            assert_eq!(heap_prepass_of(v), None, "{v:?} should leave it off");
        }
        for (v, ms) in [("1", 4), ("on", 4), (" yes ", 4), ("2", 2), ("8", 8), ("50", 50)] {
            assert_eq!(heap_prepass_of(Some(v)), Some(ms), "{v:?}");
        }
    }

    #[test]
    fn serial_frames_take_a_word_or_stay_off() {
        use super::{SERIAL_PRESENT, SERIAL_SUBMIT, serial_frames_of as of};
        assert_eq!(of(None), 0);
        for v in ["", "0", "off", "no", "3", "present"] {
            assert_eq!(of(Some(v)), 0, "{v:?}");
        }
        for v in ["1", " on\r\n", "TRUE", "yes"] {
            assert_eq!(of(Some(v)), SERIAL_PRESENT, "{v:?}");
        }
        for v in ["2", "submit", " SUBMIT ", "all"] {
            assert_eq!(of(Some(v)), SERIAL_SUBMIT, "{v:?}");
        }
    }

    #[test]
    fn present_gate_wait_takes_on_or_milliseconds_in_range() {
        use super::present_gate_wait_of as of;
        assert_eq!(of(None), None);
        for v in ["", "0", "off", "no", "1001", "-5", "lots"] {
            assert_eq!(of(Some(v)), None, "{v:?}");
        }
        for v in ["1", "on", "Yes", " true "] {
            assert_eq!(of(Some(v)), Some(25), "{v:?}");
        }
        assert_eq!(of(Some("2")), Some(2));
        assert_eq!(of(Some(" 50\r\n")), Some(50));
        assert_eq!(of(Some("1000")), Some(1000));
    }

    #[test]
    fn vodka_switches_are_named_vodka() {
        for var in super::VODKA_SWITCHES {
            assert!(var.starts_with("VODKA_"), "{var}");
        }
    }
}
