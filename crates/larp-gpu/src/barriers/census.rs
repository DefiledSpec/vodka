//! `VODKA_BARRIER_CENSUS=1` (default off; measurement only, nothing recorded
//! changes): which of the title's global barriers order work that touches
//! the same memory, as far as the host can name what each command touches,
//! and how many would go if those that order nothing were held back.
//!
//! # What a command touches
//!
//! For each draw, dispatch and indirect execution of the title's (the five
//! places `crate::draw` records one), the memory it reads and writes, as
//! ranges of title memory ([`Access`]): every view of the console
//! compiler's used-resource list of each stage (table entries and root
//! views: buffers by the range the view gives, textures by the memory the
//! texture takes, so that resources sharing pages meet), the render targets
//! and depth (written), index and vertex buffers, and an indirect
//! execution's records and count (read). A view of unordered access is
//! written if the stage's code can store. A command is unknown (it meets
//! everything) when the host cannot name all of it:
//! - a stage whose code is a replacement's, or whose program picks a
//!   descriptor at a place its code does not fix (an index into a table, a
//!   heap slot read as a number, a per-lane descriptor), reads memory by an
//!   address no root parameter gives, or walks a ray-tracing structure
//!   ([`analyse`]; until that analysis has run, in the background, too);
//! - a used entry whose view the host cannot place in memory (no view
//!   record there, a texture without memory, a root view without a buffer).
//!
//! # The simulation
//!
//! Per host list, in recording order, what would happen if the title's
//! barrier calls of global barriers only ([`Sim::title`]: no texture
//! entries, no depth twins, no `FULL`, split or `NO_ACCESS` entries) were
//! held until a command touches memory that work since the last barrier
//! recorded touched, one of the two writing ([`Sim::work`]). A held call
//! is recorded at once, with every call held before it, ahead of:
//! - a command that meets the work since the last recorded barrier
//!   (`hazard`: a real data hazard, or `unknown`: a command or earlier work
//!   the host cannot name);
//! - any other GPU work of the host's or a command of the title's that is
//!   not one of the five (`host`: copies, clears, the layer's waits and
//!   helper passes, legacy barriers);
//! - a title call that is not held (`hard`: texture entries etc.), a held
//!   call whose entries the last recorded barrier does not cover in sync
//!   and access both (`uncovered`), or the first in the list (`first`):
//!   work before the last recorded barrier is ordered against work after a
//!   held call only by that barrier;
//! - the list's end (`end`): what the next list does is not known here.
//!
//! Each record point of the title's (a held call with work behind the call
//! before it: a `Barrier` call of its own on the host now) gets one outcome:
//! `skip` when it is recorded together with a later point (one call fewer),
//! else the reason it was recorded. Every other title call is counted as
//! `hard`. The `barrier hazards:` line every ~10 s gives them per frame.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use super::{ACCESS_NO_ACCESS, FULL, Global, access_covers, has_split, sync_covers};

/// Whether the census runs (`crate::perf_flags::barrier_census`).
#[inline(always)]
pub(crate) fn on() -> bool {
    crate::perf_flags::barrier_census()
}

// Counters, per frame on the line.
/// Title calls held (global barriers only), and the other title calls.
const CANDIDATES: usize = 0;
const HARD_CALLS: usize = 1;
/// Record points of held calls (each a `Barrier` call of its own now).
const POINTS: usize = 2;
/// Outcomes of the points.
const SKIP: usize = 3;
const HAZARD: usize = 4;
const UNKNOWN: usize = 5;
const FIRST: usize = 6;
const UNCOVERED: usize = 7;
const HOST: usize = 8;
const HARD: usize = 9;
const END: usize = 10;
/// Commands seen, and those unknown, by why.
const WORK: usize = 11;
const WORK_UNKNOWN: usize = 12;
pub(crate) const U_REPLACED: usize = 13;
pub(crate) const U_DYNAMIC: usize = 14;
pub(crate) const U_PENDING: usize = 15;
pub(crate) const U_VIEW: usize = 16;
pub(crate) const U_ROOT: usize = 17;
pub(crate) const U_TARGET: usize = 18;
pub(crate) const U_PIPELINE: usize = 19;
/// Work sets past [`MOST_RANGES`] (then unknown).
const OVERFLOWS: usize = 20;
/// Held calls whose hold went past at least one command and their
/// commands so held (how far barriers would move).
const HELD_PAST: usize = 21;
/// Hazards by what met: a write after a read, a read or write after a
/// write.
const HAZARD_WAR: usize = 22;
const HAZARD_AFTER_WRITE: usize = 23;
const COUNTERS: usize = 24;

static TOTAL: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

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
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTERS], events: Cell::new(0) } };
    /// A command of the five is about to note its GPU work: the flush that
    /// notes it is not the host's ([`take_in_work`]).
    static IN_WORK: Cell<bool> = const { Cell::new(false) };
}

fn add(c: usize, n: u64) {
    if n == 0 {
        return;
    }
    let _ = LOCAL.try_with(|local| {
        let cell = &local.counts[c];
        cell.set(cell.get().wrapping_add(n));
        let events = local.events.get() + 1;
        if events >= 64 {
            local.flush();
        } else {
            local.events.set(events);
        }
    });
}

/// Whether the GPU work being noted on this thread is a command of the
/// five, told to the list just before ([`Sim::work`]); cleared.
#[inline]
pub(crate) fn take_in_work() -> bool {
    IN_WORK.with(|w| w.replace(false))
}

/// The memory a command touches ([`Access::unknown`]: not all of it known,
/// and why, a `U_*` counter).
#[derive(Default)]
pub(crate) struct Access {
    pub(crate) reads: Vec<(u64, u64)>,
    pub(crate) writes: Vec<(u64, u64)>,
    pub(crate) unknown: Option<usize>,
}

impl Access {
    pub(crate) fn clear(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.unknown = None;
    }

    /// `[start, end)` read, or written; an empty or wrapping range is
    /// unknown (`why`).
    pub(crate) fn touch(&mut self, range: Option<(u64, u64)>, write: bool, why: usize) {
        match range {
            Some((s, e)) if s < e => {
                if write {
                    self.writes.push((s, e));
                } else {
                    self.reads.push((s, e));
                }
            }
            _ => self.unknown(why),
        }
    }

    pub(crate) fn unknown(&mut self, why: usize) {
        if self.unknown.is_none() {
            self.unknown = Some(why);
        }
    }
}

/// The most disjoint ranges a work set keeps of each kind; past them it is
/// unknown.
const MOST_RANGES: usize = 4096;

/// Disjoint, sorted ranges `[start, end)`.
#[derive(Default)]
struct Ranges(Vec<(u64, u64)>);

impl Ranges {
    /// Whether any range meets `[s, e)`.
    fn meets(&self, s: u64, e: u64) -> bool {
        // The first range ending past `s`.
        let i = self.0.partition_point(|r| r.1 <= s);
        self.0.get(i).is_some_and(|r| r.0 < e)
    }

    fn insert(&mut self, mut s: u64, mut e: u64) {
        let i = self.0.partition_point(|r| r.1 < s);
        let mut j = i;
        while j < self.0.len() && self.0[j].0 <= e {
            s = s.min(self.0[j].0);
            e = e.max(self.0[j].1);
            j += 1;
        }
        self.0.splice(i..j, std::iter::once((s, e)));
    }
}

/// What work since some point touched.
#[derive(Default)]
struct Set {
    reads: Ranges,
    writes: Ranges,
    /// Some of it unknown (or past [`MOST_RANGES`]).
    unknown: bool,
}

impl Set {
    fn clear(&mut self) {
        self.reads.0.clear();
        self.writes.0.clear();
        self.unknown = false;
    }

    fn add(&mut self, a: &Access) {
        if a.unknown.is_some() {
            self.unknown = true;
        }
        if self.unknown {
            // Meets everything already: the ranges no longer matter.
            self.reads.0.clear();
            self.writes.0.clear();
            return;
        }
        for &(s, e) in &a.reads {
            self.reads.insert(s, e);
        }
        for &(s, e) in &a.writes {
            self.writes.insert(s, e);
        }
        if self.reads.0.len() > MOST_RANGES || self.writes.0.len() > MOST_RANGES {
            add(OVERFLOWS, 1);
            self.unknown = true;
            self.reads.0.clear();
            self.writes.0.clear();
        }
    }

    fn absorb(&mut self, other: &mut Set) {
        if other.unknown {
            self.unknown = true;
        }
        if self.unknown {
            self.reads.0.clear();
            self.writes.0.clear();
        } else {
            for &(s, e) in &other.reads.0 {
                self.reads.insert(s, e);
            }
            for &(s, e) in &other.writes.0 {
                self.writes.insert(s, e);
            }
        }
        other.clear();
    }

    /// What of known `a` meets this work: a write after a read (`Some(true)`),
    /// a read or write after a write (`Some(false)`), nothing.
    fn hazard(&self, a: &Access) -> Option<bool> {
        if a.reads.iter().chain(&a.writes).any(|&(s, e)| self.writes.meets(s, e)) {
            return Some(false);
        }
        if a.writes.iter().any(|&(s, e)| self.reads.meets(s, e)) {
            return Some(true);
        }
        None
    }
}

/// Whether `a` orders at least what `b` does: sync and access on both
/// sides (as `super::dedup_globals` tests).
fn covers(a: Global, b: Global) -> bool {
    !has_split(a)
        && sync_covers(a.sync[0], b.sync[0])
        && sync_covers(a.sync[1], b.sync[1])
        && access_covers(a.access[0], b.access[0])
        && access_covers(a.access[1], b.access[1])
}

/// Whether a title call of `globals` (and textures, `textures`) would be
/// held: global barriers only, none `FULL`, split or `NO_ACCESS`.
pub(crate) fn holdable(globals: &[Global], textures: bool) -> bool {
    !textures
        && !globals.is_empty()
        && globals.iter().all(|&g| g != FULL && !has_split(g) && !g.access.contains(&ACCESS_NO_ACCESS))
}

/// One host list's simulation (the module's notes).
#[derive(Default)]
pub(crate) struct Sim {
    /// The list numbered so ([`crate::host::HostList::id`]).
    list: u64,
    started: bool,
    /// The global barriers recorded last at one point: what orders work
    /// before them against work after a held call. None: none yet in the
    /// list.
    cover: Option<Vec<Global>>,
    /// The global barriers recorded at the latest point (none: it was of
    /// texture barriers only); a title call with no work since it joins it.
    point: Vec<Global>,
    /// Work since the last recorded barrier point, up to the last held call.
    acc: Set,
    /// Work since the last held call.
    after: Set,
    /// Held: record points and global barriers.
    points: u32,
    held: Vec<Global>,
    /// Commands recorded since the oldest held call.
    held_past: u64,
    /// GPU work since the last title call.
    worked: bool,
}

impl Sim {
    fn begin(&mut self, id: u64) {
        if !self.started || self.list != id {
            self.list = id;
            self.started = true;
            self.cover = None;
            self.point.clear();
            self.acc.clear();
            self.after.clear();
            self.points = 0;
            self.held.clear();
            self.held_past = 0;
            // The list's first call is a point of its own.
            self.worked = true;
        }
    }

    fn holding(&self) -> bool {
        self.points > 0 || !self.held.is_empty()
    }

    /// The held calls recorded at once with `own` (globals of the call that
    /// records them, if any): the last point as `reason`, the rest skipped;
    /// all skipped without a reason (they join a point of their own).
    fn record(&mut self, reason: Option<usize>, own: &[Global]) {
        if self.points > 0 {
            match reason {
                Some(r) => {
                    add(SKIP, u64::from(self.points - 1));
                    add(r, 1);
                }
                None => add(SKIP, u64::from(self.points)),
            }
        }
        if self.held_past > 0 {
            add(HELD_PAST, self.held_past);
        }
        self.held.extend_from_slice(own);
        self.point.clear();
        if self.held.is_empty() {
            // A point of texture barriers only: it orders no memory but its
            // textures', and the work before it stays as it is.
            let mut after = std::mem::take(&mut self.after);
            self.acc.absorb(&mut after);
            self.after = after;
        } else {
            self.point.append(&mut self.held);
            self.recorded();
        }
        self.points = 0;
        self.held_past = 0;
    }

    /// Global barriers were recorded at the latest point ([`Sim::point`]):
    /// they order what came before, and cover what is held after them.
    fn recorded(&mut self) {
        super::dedup_globals_with(&mut self.point, true);
        self.cover = Some(self.point.clone());
        self.acc.clear();
        self.after.clear();
    }

    /// A title barrier call of `globals` (texture entries etc.: `hard`), as
    /// recorded on the host.
    pub(crate) fn title(&mut self, id: u64, globals: &[Global], hard: bool) {
        self.begin(id);
        let point = std::mem::replace(&mut self.worked, false);
        if hard {
            add(HARD_CALLS, 1);
        } else {
            add(CANDIDATES, 1);
            if point {
                add(POINTS, 1);
            }
        }
        if !point && !self.holding() {
            // No work since the call before it, which was recorded: the host
            // records the two as one call (`HostList::queue_barriers`).
            if !globals.is_empty() {
                self.point.extend_from_slice(globals);
                self.recorded();
            }
            return;
        }
        if hard {
            if point {
                self.record(None, globals);
            } else {
                self.record(Some(HARD), globals);
            }
            return;
        }
        let covered = self
            .cover
            .as_ref()
            .is_some_and(|cover| globals.iter().all(|&g| cover.iter().any(|&c| covers(c, g))));
        if covered {
            let mut after = std::mem::take(&mut self.after);
            self.acc.absorb(&mut after);
            self.after = after;
            self.held.extend_from_slice(globals);
            if point {
                self.points += 1;
            }
            return;
        }
        let reason = if self.cover.is_none() { FIRST } else { UNCOVERED };
        if point {
            self.record(None, globals);
            add(reason, 1);
        } else {
            self.record(Some(reason), globals);
        }
    }

    /// A command of the five, touching `a`.
    pub(crate) fn work(&mut self, id: u64, a: &Access) {
        self.begin(id);
        self.worked = true;
        add(WORK, 1);
        if let Some(why) = a.unknown {
            add(WORK_UNKNOWN, 1);
            add(why, 1);
        }
        if self.holding() {
            let met = if a.unknown.is_some() { None } else { self.acc.hazard(a) };
            if let Some(war) = met {
                add(if war { HAZARD_WAR } else { HAZARD_AFTER_WRITE }, 1);
                self.record(Some(HAZARD), &[]);
            } else if a.unknown.is_some() || self.acc.unknown {
                self.record(Some(UNKNOWN), &[]);
            } else {
                self.held_past += 1;
                self.after.add(a);
                return;
            }
        }
        self.acc.add(a);
    }

    /// Other GPU work recorded into the list (the host's, or a title command
    /// not of the five).
    pub(crate) fn host(&mut self, id: u64) {
        self.begin(id);
        self.worked = true;
        if self.holding() {
            self.record(Some(HOST), &[]);
        }
    }

    /// The list ends.
    pub(crate) fn end(&mut self, id: u64) {
        self.begin(id);
        if self.holding() {
            self.record(Some(END), &[]);
        }
        self.worked = true;
    }
}

/// A command of the five is told to its list: the flush of its own GPU
/// work note that follows is not the host's.
pub(crate) fn work(list: &crate::host::HostList, a: &Access) {
    list.census().work(list.id(), a);
    IN_WORK.with(|w| w.set(true));
}

/// Per shader container: whether [`analyse`] holds (0 not asked, 1 asked,
/// 2 yes, 3 no).
#[derive(Default)]
pub(crate) struct Fixed(AtomicU8);

/// Whether every memory `container`'s program can reach is one the host
/// can name before it runs; `None` until a background thread has found out
/// (it is asked now).
pub(crate) fn fixed(shader: &Arc<crate::pipeline::Shader>) -> Option<bool> {
    let cell = &shader.census_fixed().0;
    match cell.load(std::sync::atomic::Ordering::Acquire) {
        2 => Some(true),
        3 => Some(false),
        0 => {
            if cell.compare_exchange(0, 1, Relaxed, Relaxed).is_ok() {
                ask(Arc::clone(shader));
            }
            None
        }
        _ => None,
    }
}

fn ask(shader: Arc<crate::pipeline::Shader>) {
    use std::sync::mpsc::{Sender, channel};
    static QUEUE: std::sync::OnceLock<std::sync::Mutex<Sender<Arc<crate::pipeline::Shader>>>> =
        std::sync::OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (send, take) = channel::<Arc<crate::pipeline::Shader>>();
        let _ = std::thread::Builder::new().name("larp-barrier-census".into()).spawn(move || {
            use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_IDLE};
            // SAFETY: this thread's own priority; a measurement's worker
            // never preempts the title's threads.
            unsafe {
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
            }
            while let Ok(shader) = take.recv() {
                let yes = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| analyse(shader.container())))
                    .unwrap_or(false);
                shader.census_fixed().0.store(if yes { 2 } else { 3 }, std::sync::atomic::Ordering::Release);
            }
        });
        std::sync::Mutex::new(send)
    });
    let _ = queue.lock().unwrap_or_else(|e| e.into_inner()).send(shader);
}

/// Whether every memory `container`'s program can reach is one the host can
/// name before it runs: each resource descriptor it uses is loaded from a
/// place its code fixes in a descriptor table that the console compiler
/// lists among the program's used resources, or is built around a root
/// descriptor's address; no memory is read or written by an address no
/// root parameter gives, and no ray-tracing structure is walked. False for
/// a program that does not build or trace, a descriptor picked at a
/// computed table offset (an index into a table, a heap slot read as a
/// number), a per-lane descriptor, one fixed in the code or loaded from
/// other memory. False whenever in doubt.
pub(crate) fn analyse(container: &[u8]) -> bool {
    use larp_shader::resource::{MEMORY, Role, Source};
    use larp_shader::{Container, FourCC, HwStage, RootType};
    let Ok(c) = Container::parse(container) else { return false };
    let Some(dxil) = c.part(FourCC::DXIL) else { return false };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else { return false };
    // The program the host binds by (`crate::pipeline` `native_half`).
    let Some(native) =
        programs.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))
    else {
        return false;
    };
    let Ok(p) = larp_shader::spill::build(&native) else { return false };
    let st = larp_shader::structure::structure(&p);
    let Ok(res) = larp_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok()) else {
        return false;
    };
    if !res.bvh.is_empty() || res.scalar.iter().any(|(_, a)| a.param == MEMORY) {
        return false;
    }
    let param = |i: usize| native.layout.get(i);
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        for leaf in d.source.leaves() {
            let ok = match leaf {
                Source::Loaded { load, .. } => {
                    let Some((_, a)) = res.scalar.iter().find(|(site, _)| site == load) else {
                        return false;
                    };
                    match param(a.param) {
                        Some(rp) if rp.root == RootType::Table && a.dynamic.is_none() => {
                            // Its place in the table, from the range's.
                            let place = u64::from(rp.table_offset_dwords) * 4 + u64::from(a.offset);
                            place % 4 == 0
                                && native.used.iter().any(|u| {
                                    u.root == RootType::Table
                                        && u.slot == rp.slot
                                        && u64::from(u.table_offset_dwords) * 4 == place
                                })
                        }
                        _ => false,
                    }
                }
                Source::Built { address, .. } => {
                    matches!(param(address.param), Some(rp) if rp.root == RootType::Descriptor)
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}

/// With the `barriers:` line (`super::totals::line`): the `barrier hazards:`
/// line of the counts since the line before, per frame; `host_calls`, the
/// host's `Barrier` calls a frame, for the share a skip would take.
pub(crate) fn line(secs: f64, frames: f64, host_calls: f64) {
    if !on() {
        return;
    }
    let counts: [u64; COUNTERS] = std::array::from_fn(|i| TOTAL[i].swap(0, Relaxed));
    let f = |i: usize| if frames > 0.0 { counts[i] as f64 / frames } else { 0.0 };
    let points = f(POINTS);
    let share = |n: f64, of: f64| if of > 0.0 { 100.0 * n / of } else { 0.0 };
    let unknown_kept = f(UNKNOWN) + f(FIRST) + f(UNCOVERED) + f(HOST) + f(HARD) + f(END);
    tracing::info!(
        "barrier hazards: secs={secs:.1} frames={frames:.0} per frame: title calls held={:.1} other={:.1} | points={points:.1} \
         (a) no_hazard_skip={:.1} ({:.1}%) (b) hazard={:.1} ({:.1}%; war={:.1} after_write={:.1}) (c) unknown={:.1} ({:.1}%) \
         | kept for order: first_in_list={:.1} uncovered_scope={:.1} host_work={:.1} with_texture_call={:.1} list_end={:.1} \
         (all kept but hazard: {:.1}) | skip share of host Barrier calls={:.1}% of {:.1} | commands={:.1} unknown={:.1} \
         (replaced={:.1} dynamic={:.1} not_analysed={:.1} view={:.1} root={:.1} target={:.1} no_pipeline={:.1}) \
         overflows={:.1} held_past_commands={:.1}",
        f(CANDIDATES),
        f(HARD_CALLS),
        f(SKIP),
        share(f(SKIP), points),
        f(HAZARD),
        share(f(HAZARD), points),
        f(HAZARD_WAR),
        f(HAZARD_AFTER_WRITE),
        f(UNKNOWN),
        share(f(UNKNOWN), points),
        f(FIRST),
        f(UNCOVERED),
        f(HOST),
        f(HARD),
        f(END),
        unknown_kept,
        share(f(SKIP), host_calls),
        host_calls,
        f(WORK),
        f(WORK_UNKNOWN),
        f(U_REPLACED),
        f(U_DYNAMIC),
        f(U_PENDING),
        f(U_VIEW),
        f(U_ROOT),
        f(U_TARGET),
        f(U_PIPELINE),
        f(OVERFLOWS),
        f(HELD_PAST),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const UAV: u32 = super::super::ACCESS_UNORDERED_ACCESS;
    const CS: u32 = super::super::SYNC_COMPUTE_SHADING;

    fn g() -> Global {
        Global { sync: [CS, CS], access: [UAV, UAV] }
    }

    fn acc(reads: &[(u64, u64)], writes: &[(u64, u64)]) -> Access {
        Access { reads: reads.to_vec(), writes: writes.to_vec(), unknown: None }
    }

    #[test]
    fn ranges_merge_and_meet() {
        let mut r = Ranges::default();
        r.insert(10, 20);
        r.insert(30, 40);
        r.insert(15, 32);
        assert_eq!(r.0, vec![(10, 40)]);
        assert!(r.meets(39, 50));
        assert!(!r.meets(40, 50));
        assert!(!r.meets(0, 10));
        r.insert(50, 60);
        assert!(r.meets(55, 56));
        assert!(!r.meets(45, 50));
    }

    #[test]
    fn a_barrier_between_disjoint_work_is_skipped_and_a_hazard_records() {
        let mut s = Sim::default();
        // First in list: recorded (gives the cover).
        s.work(1, &acc(&[], &[(0, 10)]));
        s.title(1, &[g()], false);
        s.work(1, &acc(&[(0, 10)], &[(100, 110)]));
        // Covered by the first: held.
        s.title(1, &[g()], false);
        s.work(1, &acc(&[], &[(200, 210)]));
        assert!(s.holding());
        // Reads what the work before the held call wrote: recorded.
        s.work(1, &acc(&[(100, 110)], &[]));
        assert!(!s.holding());
        s.end(1);
    }

    #[test]
    fn unknown_work_and_uncovered_calls_are_recorded() {
        let mut s = Sim::default();
        s.title(1, &[g()], false);
        s.work(1, &acc(&[], &[(0, 10)]));
        s.title(1, &[g()], false);
        assert!(s.holding());
        let mut u = Access::default();
        u.unknown(U_VIEW);
        s.work(1, &u);
        assert!(!s.holding());
        // A wider call than the cover: not held.
        s.work(1, &acc(&[], &[(50, 60)]));
        let wide = Global { sync: [super::super::SYNC_ALL, CS], access: [super::super::ACCESS_COMMON; 2] };
        s.title(1, &[wide], false);
        assert!(!s.holding());
        // Covered by the wider one: held; host work records it.
        s.work(1, &acc(&[], &[(70, 80)]));
        s.title(1, &[g()], false);
        assert!(s.holding());
        s.host(1);
        assert!(!s.holding());
    }

    #[test]
    fn holdable_refuses_full_split_and_textures() {
        assert!(holdable(&[g()], false));
        assert!(!holdable(&[g()], true));
        assert!(!holdable(&[FULL], false));
        assert!(!holdable(&[], false));
    }
}
