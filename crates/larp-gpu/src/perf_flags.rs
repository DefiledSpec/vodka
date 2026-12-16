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
    DIAG_MESH,
    DIAG_INDIRECT,
];

const DIAG_INDIRECT: &str = "VODKA_DIAG_INDIRECT";

/// [`diag_indirect`]: indirect executions that need a host helper pass
/// (rectangle expansion, a dispatch in parts, the RT guard) are not sent,
/// nor their helper.
pub(crate) const DIAG_INDIRECT_HELPED: u8 = 1;
/// [`diag_indirect`]: indirect draws and mesh dispatches are not sent.
pub(crate) const DIAG_INDIRECT_GRAPHICS: u8 = 2;
/// [`diag_indirect`]: no indirect execution is sent (compute too).
pub(crate) const DIAG_INDIRECT_ALL: u8 = 3;

/// `VODKA_DIAG_INDIRECT`, a measurement of where the card's time goes that
/// CHANGES WHAT IS DRAWN (default off; for a short A/B with
/// `VODKA_GPU_PROFILE=1` only, never to play with). It covers the title's
/// ExecuteIndirect calls (`crate::draw::State::execute_indirect`), which
/// `VODKA_DIAG_MESH` does not:
/// - `helped` (or `1`): the executions the host records a helper pass for
///   (a clamp dispatch and a buffer barrier: indirect rectangles expanded,
///   a dispatch in parts, `LARP_GUARD_RT_DISPATCH`) are not sent, nor is
///   their helper. Their saving bounds what the helpers cost from above.
/// - `graphics` (or `2`): every indirect draw and mesh dispatch is bound
///   as usual and not sent (nor any helper of it).
/// - `all` (or `3`): as `graphics`, and indirect compute dispatches too.
///
/// The `indirect:` line beside the `barriers:` line counts what was sent
/// and skipped. Nothing waits on the GPU for what a skipped execution would
/// have written: the picture goes wrong, the card is not held. Read once.
#[inline]
pub(crate) fn diag_indirect() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(DIAG_INDIRECT).ok();
        let mode = diag_indirect_of(value.as_deref());
        tracing::info!(
            mode,
            value = value.as_deref().unwrap_or(""),
            "perf: indirect executions for a GPU time measurement, 0 as sent, 1 not those with a host helper, 2 no \
             draws or mesh, 3 none ({DIAG_INDIRECT})"
        );
        if mode != 0 {
            tracing::warn!("{DIAG_INDIRECT} is on: indirect executions are not run as the title asks (a measurement only)");
        }
        mode
    })
}

fn diag_indirect_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("helped") => DIAG_INDIRECT_HELPED,
        Some(v) if v == "2" || v.eq_ignore_ascii_case("graphics") => DIAG_INDIRECT_GRAPHICS,
        Some(v) if v == "3" || v.eq_ignore_ascii_case("all") => DIAG_INDIRECT_ALL,
        _ => 0,
    }
}

const DIAG_MESH: &str = "VODKA_DIAG_MESH";

/// [`diag_mesh`]: mesh draws run with empty scissor rectangles.
pub(crate) const DIAG_MESH_SCISSOR: u8 = 1;
/// [`diag_mesh`]: mesh draws are not sent to the card.
pub(crate) const DIAG_MESH_SKIP: u8 = 2;

/// `VODKA_DIAG_MESH`, a measurement of where the card's time goes that
/// CHANGES WHAT IS DRAWN (default off; for a short A/B with
/// `VODKA_GPU_PROFILE=1` only, never to play with). Nearly every title draw
/// is a mesh dispatch (`crate::draw::State::dispatch_mesh`), so:
/// - `scissor` (or `1`/`on`/`true`/`yes`): each mesh dispatch runs with
///   empty scissor rectangles, the title's put back right after it. The
///   mesh programs run in full and every primitive they make is discarded
///   before rasterisation: no pixel program, no depth or colour writes.
/// - `skip` (or `2`): mesh dispatches are not sent at all.
///
/// With A the card's busy time as it is, B with `scissor` and C with
/// `skip`: A - B is rasterisation and pixel work of the mesh draws, B - C
/// the mesh programs themselves (the geometry stage), C everything else
/// (compute, ray tracing, copies, the few vertex draws). The scene goes
/// black or wrong, and what the title derives from its own depth (occlusion
/// queries, depth pyramids) may change how much it draws: read the draw
/// counts alongside. Read once.
#[inline]
pub(crate) fn diag_mesh() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(DIAG_MESH).ok();
        let mode = diag_mesh_of(value.as_deref());
        tracing::info!(
            mode,
            value = value.as_deref().unwrap_or(""),
            "perf: mesh draws for a GPU time measurement, 0 as drawn, 1 empty scissor, 2 not sent ({DIAG_MESH})"
        );
        if mode != 0 {
            tracing::warn!("{DIAG_MESH} is on: mesh draws are not drawn as the title asks (a measurement only)");
        }
        mode
    })
}

fn diag_mesh_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some(v) if v == "2" || v.eq_ignore_ascii_case("skip") => DIAG_MESH_SKIP,
        Some(v) if v.eq_ignore_ascii_case("scissor") => DIAG_MESH_SCISSOR,
        v if opt_in(v) => DIAG_MESH_SCISSOR,
        _ => 0,
    }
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
    fn diag_mesh_takes_a_word_or_stays_off() {
        use super::{DIAG_MESH_SCISSOR, DIAG_MESH_SKIP, diag_mesh_of as of};
        assert_eq!(of(None), 0);
        for v in ["", "0", "off", "no", "3", "cull"] {
            assert_eq!(of(Some(v)), 0, "{v:?}");
        }
        for v in ["1", " on
", "TRUE", "yes", "scissor", " Scissor "] {
            assert_eq!(of(Some(v)), DIAG_MESH_SCISSOR, "{v:?}");
        }
        for v in ["2", "skip", " SKIP "] {
            assert_eq!(of(Some(v)), DIAG_MESH_SKIP, "{v:?}");
        }
    }

    #[test]
    fn diag_indirect_takes_a_word_or_stays_off() {
        use super::{DIAG_INDIRECT_ALL, DIAG_INDIRECT_GRAPHICS, DIAG_INDIRECT_HELPED, diag_indirect_of as of};
        assert_eq!(of(None), 0);
        for v in ["", "0", "off", "no", "on", "true", "4", "skip"] {
            assert_eq!(of(Some(v)), 0, "{v:?}");
        }
        for v in ["1", "helped", " HELPED "] {
            assert_eq!(of(Some(v)), DIAG_INDIRECT_HELPED, "{v:?}");
        }
        for v in ["2", "graphics", " Graphics\r\n"] {
            assert_eq!(of(Some(v)), DIAG_INDIRECT_GRAPHICS, "{v:?}");
        }
        for v in ["3", "all", " ALL "] {
            assert_eq!(of(Some(v)), DIAG_INDIRECT_ALL, "{v:?}");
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
