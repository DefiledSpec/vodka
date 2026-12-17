//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::RefCell;
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    /// With `VODKA_SUBMIT_STATS` ([`stats`]): the place timed before this
    /// one, timed again when the guard goes.
    timed: Option<Option<Place>>,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let timed = stats::enter(place);
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, timed }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let timed = stats::enter(Place::Lock);
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, timed }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if let Some(outer) = self.timed.take() {
            stats::leave(outer);
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    stats::to(place);
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

/// `VODKA_SUBMIT_STATS` (`crate::perf_flags::submit_stats`): where the
/// submitting threads' time goes, by the places and stages above, the
/// per-list loop's parts ([`stats::Part`]) and the steps by kind
/// ([`stats::Step`]). A `submit stats:` line with the frame line
/// ([`stats::line`]).
pub(crate) mod stats {
    use super::Place;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    const PLACES: usize = Place::FrameWait as usize + 1;

    const PLACE_NAMES: [&str; PLACES] = [
        "lock",
        "plan",
        "blocked",
        "sweep",
        "begin",
        "ask_once",
        "steps",
        "preludes",
        "flush",
        "snapshots",
        "pieces_send",
        "texture_send",
        "small_send",
        "card_before",
        "execute",
        "after",
        "sync",
        "queue",
        "join",
        "most",
        "land",
        "release",
        "present",
        "signal",
        "wait",
        "frame_wait",
    ];

    /// Per place: nanoseconds, entries.
    static PLACE_NS: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
    static PLACE_N: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];

    /// A step of a list's submission (`crate::host`'s `Step`), by kind and
    /// by where it was done.
    #[derive(Clone, Copy)]
    pub(crate) enum Step {
        /// A title buffer copy on the CPU.
        Copy,
        /// A title buffer copy planned for the card.
        CopyCard,
        /// A fill of upload memory on the CPU.
        Fill,
        /// A fill planned for the card.
        FillCard,
        /// A plain refresh gathered.
        Refresh,
        /// An exact refresh gathered.
        Exact,
        /// Work that may write title memory (with the flush before it).
        Run,
        /// Host work.
        Host,
        /// Host work reading title memory.
        HostRead,
        /// Shader writes declared.
        GpuWrite,
        /// Shader writes declared after the copy's pending refresh was
        /// done (`flush_one`).
        GpuWriteFlush,
    }

    const STEPS: usize = Step::GpuWriteFlush as usize + 1;
    const STEP_NAMES: [&str; STEPS] = [
        "copy",
        "copy_card",
        "fill",
        "fill_card",
        "refresh",
        "exact",
        "run",
        "host",
        "host_read",
        "gpu_write",
        "gpu_write_flush",
    ];
    static STEP_NS: [AtomicU64; STEPS] = [const { AtomicU64::new(0) }; STEPS];
    static STEP_N: [AtomicU64; STEPS] = [const { AtomicU64::new(0) }; STEPS];

    /// A part of the per-list loop of `Host::submit`.
    #[derive(Clone, Copy)]
    pub(crate) enum Part {
        /// A list's `run_deferred`, whole.
        Deferred,
        /// Of it, before the steps (fills held for the close, clears).
        BeforeSteps,
        /// The list's planned fills' wait.
        FillWait,
        /// After the steps until the maintenance is recorded: prelude
        /// fills, folded barriers.
        Prelude,
        /// `flush_prelude`: maintenance recorded on the title's list or a
        /// small list of its own (opened, recorded, closed).
        FlushPrelude,
        /// A parked title list's native `Close` (`finish_pending_close`),
        /// wherever it runs.
        Close,
        /// The rest of a list's turn (zones, the profile's marks, the
        /// list's place in the send, a close that was not parked).
        Rest,
        /// `Batch::flush`: the refreshes gathered, done (all of a
        /// submission's, or before a step that writes title memory).
        Flush,
        // The submission's sends around its lists (the "small_send" stage
        // and its first drain), one by one:
        /// `Host::heap_send`: the fed heap's writes recorded.
        HeapSend,
        /// `Host::pieces_send`.
        PiecesSend,
        /// `Host::small_send`: taken buffers' and objects' bytes recorded.
        SmallSend,
        /// `CopyBatch::flush`: the copy list closed and sent.
        CopyFlush,
        /// `Host::signal_copies`.
        SignalCopies,
        /// `VODKA_EARLY_PRELUDE` / `VODKA_EARLY_MIPS`: the copy queue
        /// waited for and the held layer lists sent early.
        EarlySend,
        /// `crate::sparse::send` and `crate::poolheap::send`.
        TileSends,
        /// Every `ExecuteCommandLists` through `crate::residency`, on any
        /// thread and queue (also inside the parts above).
        Ecl,
    }

    const PARTS: usize = Part::Ecl as usize + 1;
    const PART_NAMES: [&str; PARTS] = [
        "deferred",
        "before_steps",
        "fill_wait",
        "prelude",
        "flush_prelude",
        "close",
        "rest",
        "batch_flush",
        "heap_send",
        "pieces_send",
        "small_send",
        "copy_flush",
        "signal_copies",
        "early_send",
        "tile_sends",
        "ecl",
    ];

    /// The frame number at the last line ([`line`]): the counts are of the
    /// whole interval between lines.
    static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
    static PART_NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
    static PART_N: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

    thread_local! {
        /// The place or stage this thread is timing, since when.
        static TIMING: Cell<Option<(Place, Instant)>> = const { Cell::new(None) };
    }

    #[inline]
    pub(crate) fn on() -> bool {
        crate::perf_flags::submit_stats()
    }

    fn charge(place: Place, ns: u64) {
        PLACE_NS[place as usize].fetch_add(ns, Ordering::Relaxed);
        FRAME_PLACE_NS[place as usize].fetch_add(ns, Ordering::Relaxed);
    }

    /// The same nanoseconds since the present before, for the hitch line
    /// ([`frame_take`]).
    static FRAME_PLACE_NS: [AtomicU64; PLACES] = [const { AtomicU64::new(0) }; PLACES];
    static FRAME_PART_NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

    /// The places' and parts' nanoseconds since the last call (each
    /// present); `None` when off.
    pub(crate) fn frame_take() -> Option<([u64; PLACES], [u64; PARTS])> {
        if !on() {
            return None;
        }
        Some((
            std::array::from_fn(|i| FRAME_PLACE_NS[i].swap(0, Ordering::Relaxed)),
            std::array::from_fn(|i| FRAME_PART_NS[i].swap(0, Ordering::Relaxed)),
        ))
    }

    /// ` | prep split ms: steps=… heap_send=…`: each place and part of at
    /// least 0.05 ms.
    pub(crate) fn split_text(split: &([u64; PLACES], [u64; PARTS])) -> String {
        use std::fmt::Write;
        let mut out = String::from(" | prep split ms:");
        for (names, ns) in [(&PLACE_NAMES[..], &split.0[..]), (&PART_NAMES[..], &split.1[..])] {
            for (name, &t) in names.iter().zip(ns) {
                if t >= 50_000 {
                    let _ = write!(out, " {name}={:.1}", t as f64 / 1e6);
                }
            }
            out.push_str(" |");
        }
        out.pop();
        out
    }

    fn ns(from: Instant, to: Instant) -> u64 {
        to.saturating_duration_since(from).as_nanos() as u64
    }

    /// `place` entered: the place this thread was timing stops, `place`
    /// starts. The place it stopped, for [`leave`].
    pub(super) fn enter(place: Place) -> Option<Option<Place>> {
        if !on() {
            return None;
        }
        let now = Instant::now();
        PLACE_N[place as usize].fetch_add(1, Ordering::Relaxed);
        let outer = TIMING.with(|t| t.replace(Some((place, now))));
        Some(outer.map(|(p, since)| {
            charge(p, ns(since, now));
            p
        }))
    }

    /// The place entered last is left: `outer` goes on.
    pub(super) fn leave(outer: Option<Place>) {
        let now = Instant::now();
        TIMING.with(|t| {
            if let Some((p, since)) = t.get() {
                charge(p, ns(since, now));
            }
            t.set(outer.map(|p| (p, now)));
        });
    }

    /// The next stage, inside a place this thread is timing.
    pub(super) fn to(place: Place) {
        if !on() {
            return;
        }
        TIMING.with(|t| {
            if let Some((p, since)) = t.get() {
                let now = Instant::now();
                charge(p, ns(since, now));
                PLACE_N[place as usize].fetch_add(1, Ordering::Relaxed);
                t.set(Some((place, now)));
            }
        });
    }

    /// A clock read when on.
    #[inline]
    pub(crate) fn start() -> Option<Instant> {
        if on() { Some(Instant::now()) } else { None }
    }

    /// A step done since `started` ([`start`]).
    #[inline]
    pub(crate) fn step(kind: Step, started: Option<Instant>) {
        if let Some(at) = started {
            STEP_NS[kind as usize].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
            STEP_N[kind as usize].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A step's time, counted by its kind when the guard goes (the kind
    /// may change on the way: a copy found planned for the card).
    pub(crate) struct StepTimer {
        at: Option<Instant>,
        pub(crate) kind: Step,
    }

    impl StepTimer {
        #[inline]
        pub(crate) fn new(kind: Step) -> Self {
            Self { at: start(), kind }
        }
    }

    impl Drop for StepTimer {
        #[inline]
        fn drop(&mut self) {
            step(self.kind, self.at);
        }
    }

    /// A part of the loop done since `started` ([`start`]).
    #[inline]
    pub(crate) fn part(part: Part, started: Option<Instant>) {
        if let Some(at) = started {
            let ns = at.elapsed().as_nanos() as u64;
            PART_NS[part as usize].fetch_add(ns, Ordering::Relaxed);
            PART_N[part as usize].fetch_add(1, Ordering::Relaxed);
            FRAME_PART_NS[part as usize].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// The line, with the frame line: per frame, the ms and count of each
    /// place or stage, part and step kind that had any.
    pub(crate) fn line(frames: f64) {
        if !on() || frames <= 0.0 {
            return;
        }
        // The caller's `frames` are the meter's last second; the counts are
        // of the whole interval since the last line.
        let now = crate::frame::current();
        let last = LAST_FRAME.swap(now, Ordering::Relaxed);
        let frames = if last != 0 && now > last { (now - last) as f64 } else { frames };
        let take = |ns: &[AtomicU64], n: &[AtomicU64], names: &[&str]| {
            use std::fmt::Write;
            let mut out = String::new();
            for (i, name) in names.iter().enumerate() {
                let (t, c) = (ns[i].swap(0, Ordering::Relaxed), n[i].swap(0, Ordering::Relaxed));
                if t == 0 && c == 0 {
                    continue;
                }
                let _ = write!(out, " {name}={:.3}ms/{:.1}", t as f64 / 1e6 / frames, c as f64 / frames);
            }
            out
        };
        let places = take(&PLACE_NS, &PLACE_N, &PLACE_NAMES);
        let parts = take(&PART_NS, &PART_N, &PART_NAMES);
        let steps = take(&STEP_NS, &STEP_N, &STEP_NAMES);
        tracing::info!(
            "submit stats (VODKA_SUBMIT_STATS), a frame over {frames:.0} frames (ms/count): places and stages:{places} | per-list loop:{parts} | steps:{steps}"
        );
    }
}
