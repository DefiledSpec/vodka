//! `VODKA_COPY_RUNS` (`crate::perf_flags::copy_runs`, default off): copies
//! on the card that follow one another in a title list share the layer's
//! waits around them.
//!
//! Without it, each copy the layer records on the card has a wait of its own
//! before it and another behind it: a title buffer copy of memory the GPU
//! owns (`crate::list` `copy_owned`: [`super::Wait::CopyBefore`], ALL to
//! COPY, and [`super::Wait::CopyAfter`], COPY to ALL), and a list's
//! constants copied into its constants buffer on the card
//! (`crate::host::HostList::card_constants_at` / `card_srv_padded`: buffer
//! barriers, [`super::card_copy_before`] / [`super::card_copy_after`]).
//! Each wait is a point where the card lets everything ahead of it finish
//! before anything behind it starts; three copies in a row are six.
//!
//! A run is the copies of a list with nothing recorded between them but
//! other copies of a run. Its first copy's wait before opens it ([`before`]),
//! later copies record none, and one wait behind the last copy ends it
//! ([`end`]), when the list records anything else: any other command or
//! barrier of the list goes through `HostList::flush_pending_barriers` or
//! `HostList::queue_barriers` first, which end the run (the same places
//! where queued title barriers are recorded before what follows them).
//!
//! Why each copy is still ordered as its own two waits ordered it:
//! - Before. The opening wait's SyncAfter is COPY: it holds back every copy
//!   behind it, not only the first, until the work its SyncBefore names has
//!   finished, its writes visible to the copies' reads. Every copy of the run
//!   is behind it, and between it and each copy there is only other copies of
//!   the run. A run opened by a constants copy waits for buffer writers
//!   (shaders, clears, copies), as that copy's wait did; a title copy joining
//!   it records the wider wait it had (ALL to COPY) where it joins.
//! - Between copies. Copies with no barrier between them may run at once and
//!   in any order: a copy joins a run only if none of its byte ranges meets a
//!   range of an earlier copy of the run where either of the two writes. If
//!   one does, the run ends and the copy opens a new one.
//! - Behind. The closing wait's SyncBefore is COPY: it waits for every copy
//!   of the run, and holds back what follows as the widest of their waits
//!   behind did (ALL with a title copy in the run, else the constants copies'
//!   readers and writers).
//! - The constants buffer's wait for its earlier readers is not made: a copy
//!   into it writes bytes no command has read since the buffer was handed to
//!   the list (`CardConstants::alloc` hands out each byte once until the
//!   list is reset, after its last submission finished).
//!
//! The waits a run records are global barriers: they order every resource,
//! more than the buffer barriers they stand for. Not on compute lists: their
//! waits are as before.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::{
    ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE,
    ACCESS_UNORDERED_ACCESS, Global, SYNC_ALL, SYNC_ALL_SHADING, SYNC_CLEAR_UAV, SYNC_COPY, SYNC_DRAW, totals,
};
use crate::host::HostList;

/// What a copy of a run is: a title copy, or a list's constants copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Title,
    Card,
}

/// A byte range of a buffer a copy reads or writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Range {
    resource: usize,
    start: u64,
    end: u64,
    written: bool,
}

impl Range {
    /// `len` bytes from `at` of `buffer`, read.
    pub(crate) fn read(buffer: &ID3D12Resource, at: u64, len: u64) -> Self {
        Self::of(buffer.as_raw() as usize, at, len, false)
    }

    /// `len` bytes from `at` of `buffer`, written.
    pub(crate) fn written(buffer: &ID3D12Resource, at: u64, len: u64) -> Self {
        Self::of(buffer.as_raw() as usize, at, len, true)
    }

    fn of(resource: usize, at: u64, len: u64, written: bool) -> Self {
        Self { resource, start: at, end: at.saturating_add(len), written }
    }

    /// Whether `self` and `other` touch a byte in common and one of them
    /// writes it.
    fn meets(&self, other: &Range) -> bool {
        self.resource == other.resource
            && (self.written || other.written)
            && self.start < other.end
            && other.start < self.end
    }
}

/// What a run's opening waits cover: nothing yet (a constants copy that
/// reads nothing the card writes), buffer writers, or everything.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
enum Covers {
    #[default]
    Nothing,
    Writers,
    All,
}

/// A list's run of copies (`HostList::copy_run`).
#[derive(Default)]
pub(crate) struct Run {
    open: bool,
    covers: Covers,
    title_in: bool,
    ranges: Vec<Range>,
}

impl Run {
    /// Whether one of `ranges` meets a range of the run's.
    fn meets(&self, ranges: &[Range]) -> bool {
        ranges.iter().any(|r| self.ranges.iter().any(|q| q.meets(r)))
    }

    /// For a list taken into use again: no run (nothing is recorded).
    pub(crate) fn clear(&mut self) {
        self.open = false;
        self.covers = Covers::Nothing;
        self.title_in = false;
        self.ranges.clear();
        if self.ranges.capacity() > MOST_RANGES {
            self.ranges = Vec::new();
        }
    }
}

/// The most ranges a run keeps; a copy past them opens a new run.
const MOST_RANGES: usize = 128;

/// A title copy's wait before ([`super::Wait::CopyBefore`]'s barrier).
const OPEN_ALL: Global = Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] };
/// A constants copy's wait for the writers of what it reads
/// ([`super::card_copy_before`]'s source barrier), for every buffer.
const OPEN_WRITERS: Global = Global {
    sync: [SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY, SYNC_COPY],
    access: [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE],
};
/// A title copy's wait behind ([`super::Wait::CopyAfter`]'s barrier).
const CLOSE_ALL: Global =
    Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] };
/// The constants copies' waits behind ([`super::card_copy_after`]'s two
/// barriers), as one for every buffer: the constants' readers, and the
/// writers of what was read.
const CLOSE_CARD: Global = Global {
    sync: [SYNC_COPY, SYNC_DRAW | SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY],
    access: [
        ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
        ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
    ],
};

/// Whether runs are made on `list`.
#[inline]
pub(crate) fn on(list: &HostList) -> bool {
    !list.compute && crate::perf_flags::copy_runs()
}

/// What the opening wait of a copy of `kind` must cover; `reads`: whether it
/// reads a buffer the card may have written.
fn needs(kind: Kind, reads: bool) -> Covers {
    match kind {
        Kind::Title => Covers::All,
        Kind::Card if reads => Covers::Writers,
        Kind::Card => Covers::Nothing,
    }
}

/// The wait that opens a run to cover `covers`.
fn opening(covers: Covers) -> Option<Global> {
    match covers {
        Covers::Nothing => None,
        Covers::Writers => Some(OPEN_WRITERS),
        Covers::All => Some(OPEN_ALL),
    }
}

/// The wait that ends a run, with a title copy in it or not.
fn closing(title_in: bool) -> Global {
    if title_in { CLOSE_ALL } else { CLOSE_CARD }
}

/// What [`before`] does with a copy, given the run as it stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Step {
    /// The run ends first (its closing wait is recorded): a range met.
    end_met: bool,
    /// The run ends first: it holds too many ranges.
    end_full: bool,
    /// The opening wait recorded for this copy, if any.
    open: Option<Global>,
}

/// What a copy of `kind` reading `reads` with `ranges` does to `run`
/// ([`before`]), and the run after it.
fn step(run: &mut Run, kind: Kind, reads: bool, ranges: &[Range]) -> Step {
    let end_met = run.open && run.meets(ranges);
    let end_full = run.open && !end_met && run.ranges.len() + ranges.len() > MOST_RANGES;
    if end_met || end_full {
        run.clear();
    }
    let need = needs(kind, reads);
    let open = if need > run.covers { opening(need) } else { None };
    run.open = true;
    run.covers = run.covers.max(need);
    run.title_in |= kind == Kind::Title;
    run.ranges.extend_from_slice(ranges);
    Step { end_met, end_full, open }
}

/// Before a copy of `kind` on `list` (runs on, [`on`]), whose byte ranges
/// are `ranges`: the run it joins, or ends and opens. `reads`: whether it
/// reads a buffer the card may have written (a constants copy of zeros does
/// not). `had`: whether the copy's own wait before records anything
/// without runs (counted as not made when it is not).
pub(crate) fn before(list: &HostList, kind: Kind, reads: bool, ranges: &[Range], had: bool) {
    // Title barriers queued since the run's last copy have ended it
    // (`HostList::queue_barriers`): they go ahead of this copy.
    list.flush_queued_title_barriers();
    let mut run = list.copy_run();
    let closed = run.open.then(|| closing(run.title_in));
    let s = step(&mut run, kind, reads, ranges);
    if s.end_met || s.end_full {
        if let Some(close) = closed {
            record(list, close);
        }
        totals::add([(totals::RUN_ENDED, 1), (totals::RUN_ENDED_MET, u64::from(s.end_met))]);
    }
    match s.open {
        Some(open) => record(list, open),
        None => totals::add([(totals::RUN_SKIPPED, u64::from(had))]),
    }
    list.set_copy_run_open(true);
}

/// Behind a copy of a run on `list`: nothing yet, the run's end waits
/// ([`end`]). `had`: whether the copy's own wait behind records anything
/// without runs.
pub(crate) fn after(list: &HostList, had: bool) {
    let open = list.copy_run().open;
    if open {
        totals::add([(totals::RUN_SKIPPED, u64::from(had))]);
    } else {
        // Not behind a copy of a run (no caller does this): the widest wait.
        record(list, CLOSE_ALL);
    }
}

/// Ends `list`'s run, if one is open: its closing wait. Called before the
/// list records anything but a copy of the run.
pub(crate) fn end(list: &HostList) {
    let mut run = list.copy_run();
    if !run.open {
        return;
    }
    let close = closing(run.title_in);
    run.clear();
    list.set_copy_run_open(false);
    drop(run);
    record(list, close);
    totals::add([(totals::RUN_ENDED, 1)]);
}

/// One wait of a run's into `list`: a `Barrier` call of the global barrier
/// `global`, counted as one of the layer's waits. Not through
/// [`super::record_on`], which ends the run (and [`before`] holds it).
fn record(list: &HostList, global: Global) {
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("wait (ours, a run of copies on the card): global {}", global.text()));
    totals::add([(totals::HOST_WAITS, 1)]);
    super::record_timed(list, &[global], &[]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(resource: usize, at: u64, len: u64, written: bool) -> Range {
        Range::of(resource, at, len, written)
    }

    #[test]
    fn the_waits_are_ones_d3d12_takes_in_a_global_barrier() {
        for g in [OPEN_ALL, OPEN_WRITERS, CLOSE_ALL, CLOSE_CARD] {
            assert!(g.global_takes(), "{g:?}");
        }
        assert_eq!(OPEN_ALL, super::super::Wait::CopyBefore.global());
        assert_eq!(CLOSE_ALL, super::super::Wait::CopyAfter.global());
    }

    #[test]
    fn ranges_meet_only_on_a_shared_byte_one_of_them_writes() {
        let w = range(1, 0, 16, true);
        assert!(w.meets(&range(1, 15, 4, false)));
        assert!(!w.meets(&range(1, 16, 4, true)), "adjacent");
        assert!(!w.meets(&range(2, 0, 16, true)), "another buffer");
        assert!(!range(1, 0, 16, false).meets(&range(1, 0, 16, false)), "two reads");
        assert!(range(1, 0, 16, false).meets(&range(1, 8, 1, true)));
    }

    #[test]
    fn a_run_opens_once_and_takes_the_wider_wait_where_a_title_copy_joins() {
        let mut run = Run::default();
        let card = |slab_at: u64| [range(10, slab_at, 256, true), range(20, slab_at, 64, false)];
        let s = step(&mut run, Kind::Card, true, &card(0));
        assert_eq!(s.open, Some(OPEN_WRITERS));
        let s = step(&mut run, Kind::Card, true, &card(256));
        assert_eq!(s.open, None);
        let s = step(&mut run, Kind::Card, false, &[range(10, 512, 256, true)]);
        assert_eq!(s.open, None);
        let title = [range(30, 0, 64, false), range(40, 0, 64, true)];
        let s = step(&mut run, Kind::Title, true, &title);
        assert_eq!(s.open, Some(OPEN_ALL));
        assert!(run.title_in);
        assert_eq!(closing(run.title_in), CLOSE_ALL);
        let s = step(&mut run, Kind::Card, true, &card(768));
        assert_eq!(s, Step { end_met: false, end_full: false, open: None });
    }

    #[test]
    fn a_zeros_only_constants_copy_opens_with_no_wait_and_a_reader_adds_one() {
        let mut run = Run::default();
        let s = step(&mut run, Kind::Card, false, &[range(10, 0, 256, true)]);
        assert_eq!(s.open, None);
        assert!(run.open);
        assert_eq!(closing(run.title_in), CLOSE_CARD);
        let s = step(&mut run, Kind::Card, true, &[range(10, 256, 256, true), range(20, 0, 4, false)]);
        assert_eq!(s.open, Some(OPEN_WRITERS));
    }

    #[test]
    fn a_copy_that_meets_the_run_ends_it_and_opens_another() {
        let mut run = Run::default();
        step(&mut run, Kind::Title, true, &[range(1, 0, 64, false), range(2, 0, 64, true)]);
        // Reads what the first wrote.
        let s = step(&mut run, Kind::Card, true, &[range(10, 0, 256, true), range(2, 32, 8, false)]);
        assert!(s.end_met);
        assert_eq!(s.open, Some(OPEN_WRITERS));
        assert!(!run.title_in, "the new run holds the constants copy alone");
        // Writes what the first read: no longer in the run.
        let s = step(&mut run, Kind::Title, true, &[range(3, 0, 8, false), range(1, 0, 8, true)]);
        assert!(!s.end_met);
        assert_eq!(s.open, Some(OPEN_ALL));
    }

    #[test]
    fn a_full_run_ends() {
        let mut run = Run::default();
        for i in 0..(MOST_RANGES as u64 / 2) {
            let s = step(&mut run, Kind::Card, true, &[range(10, i * 256, 256, true), range(20, 0, 4, false)]);
            assert!(!s.end_full);
        }
        let s = step(&mut run, Kind::Card, true, &[range(10, 1 << 30, 256, true), range(20, 0, 4, false)]);
        assert!(s.end_full);
        assert_eq!(s.open, Some(OPEN_WRITERS));
        assert_eq!(run.ranges.len(), 2);
    }
}
