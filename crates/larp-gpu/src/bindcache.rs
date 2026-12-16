//! `VODKA_BIND_CACHE`: the resolved promoted bindings of a draw's or dispatch's stage
//! (`crate::draw`'s `State::bind`: promoted root SRVs, promoted table SRVs and their
//! bundle, promoted CBVs), found again by what they were resolved from.
//!
//! The per-list promoted stage cache (`LARP_PROMOTED_STAGE_CACHE`) keys a stage's
//! bindings by the address of each table they read, and forgets every entry at
//! every fill of a transient table (a ring refill may rewrite a table bound
//! elsewhere). The title fills transient tables before nearly every draw, so it
//! seldom finds anything. This cache keys them instead by the view records they
//! were resolved from: the 32 bytes of every table entry the stage reads, read again
//! at the bind and compared word for word. A fill that leaves the records the
//! same (or that writes a table elsewhere in the ring with the same records) leaves
//! the entry usable; a record written since is a miss.
//!
//! Everything else a resolution depends on keeps the promoted stage cache's
//! invalidation: the host list and its refresh epoch, the staging and liveness
//! counts, texture writes, emptied objects and the bound heap end the cache
//! (`Epoch`). The indirect epoch (advanced by barriers, dispatches and writing
//! draws) ends an entry only if it holds a promoted root SRV or CBV: those may
//! name snapshots of title memory taken at the bind. Table views name host slots,
//! whose memory the list keeps up to date itself.
//!
//! A stage is cached only when every argument it resolved was steady, nothing it
//! depends on changed while it was resolved, and its records read after the
//! resolution are those read before it. A stage that reads an entry past its
//! heap's end is not cached.
//!
//! `VODKA_BIND_CACHE=1` uses it; `VODKA_BIND_CACHE=verify` (diagnostics builds)
//! resolves every stage it finds afresh as well and says where the two differ.
//! Off by default.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    /// Diagnostics builds: found entries are compared with a fresh resolution,
    /// which is what is bound.
    Verify,
}

const VAR: &str = "VODKA_BIND_CACHE";

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "yes") => Mode::On,
        Some("verify") => Mode::Verify,
        _ => Mode::Off,
    }
}

/// The switch, read once.
#[inline]
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = parse(std::env::var(VAR).ok().as_deref());
        let mode = if asked == Mode::Verify && !cfg!(feature = "diagnostics") {
            tracing::warn!("{VAR}=verify needs a diagnostics build; the bind cache stays off");
            Mode::Off
        } else {
            asked
        };
        tracing::info!(?mode, "perf: promoted stage bindings found again by their view records ({VAR})");
        mode
    })
}

/// What ends every entry when it changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Epoch {
    pub(crate) list_id: u64,
    pub(crate) refresh_epoch: u64,
    pub(crate) stage_seq: u64,
    pub(crate) stage_moved: u64,
    pub(crate) texture_writes: u64,
    pub(crate) objects_emptied: u64,
    pub(crate) live_serial: u64,
    pub(crate) heap_key: usize,
}

/// A table a stage's promoted bindings read: its root slot and, for a persistent
/// table, which one and its write count. (A transient table is known by its
/// records alone: the guards.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct TableKey {
    pub(crate) slot: u8,
    pub(crate) persistent: bool,
    pub(crate) persistent_idx: u32,
    pub(crate) table_addr: u64,
    pub(crate) version: u64,
}

pub(crate) const MAX_TABLES: usize = 4;
pub(crate) const MAX_ARGS: usize = 24;
/// The most records a stage may read and still be cached.
pub(crate) const MAX_GUARDS: usize = 48;

const SETS: usize = 64;
const WAYS: usize = 4;

/// What a lookup is made with, built at the bind.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) hash: u64,
    pub(crate) stage_ptr: usize,
    pub(crate) pso_raw: usize,
    pub(crate) compute: bool,
    pub(crate) tables: [TableKey; MAX_TABLES],
    pub(crate) table_count: u8,
    /// The record words of each entry read, in the stage's order of resolution.
    pub(crate) guards: Vec<[u64; 4]>,
    pub(crate) indirect_epoch: u64,
}

impl Probe {
    /// The hash of what the probe holds (after `guards` are filled).
    pub(crate) fn seal(&mut self) {
        let mut h = Fx(0);
        h.add(self.stage_ptr as u64);
        h.add(self.pso_raw as u64);
        h.add(u64::from(self.compute));
        for t in &self.tables[..usize::from(self.table_count)] {
            h.add(u64::from(t.slot) | u64::from(t.persistent) << 8 | u64::from(t.persistent_idx) << 16);
            h.add(t.table_addr);
            h.add(t.version);
        }
        for g in &self.guards {
            for &w in g {
                h.add(w);
            }
        }
        self.hash = h.0;
    }
}

struct Fx(u64);

impl Fx {
    #[inline]
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

#[derive(Clone, Default)]
pub(crate) struct Entry<A> {
    generation: u32,
    hash: u64,
    stage_ptr: usize,
    pso_raw: usize,
    compute: bool,
    table_count: u8,
    tables: [TableKey; MAX_TABLES],
    guards: Vec<[u64; 4]>,
    /// The indirect epoch the entry holds for, if an argument depends on it.
    indirect: Option<u64>,
    pub(crate) shifts: u32,
    pub(crate) srv_table_len: u8,
    pub(crate) total_len: u8,
    pub(crate) args: [A; MAX_ARGS],
}

#[derive(Clone, Default)]
struct Set<A> {
    ways: [Entry<A>; WAYS],
    /// The way to replace next.
    next: u8,
}

/// The cache, one per list state (`crate::draw::State`), its sets made at its first
/// insert.
pub(crate) struct Cache<A> {
    epoch: Epoch,
    generation: u32,
    sets: Option<Box<[Set<A>]>>,
    /// The probe of the stage being bound (kept for its vector's room).
    pub(crate) probe: Probe,
    /// Its records read again after the resolution.
    pub(crate) after: Vec<[u64; 4]>,
}

impl<A> Default for Cache<A> {
    fn default() -> Self {
        Self { epoch: Epoch::default(), generation: 1, sets: None, probe: Probe::default(), after: Vec::new() }
    }
}

#[inline]
fn set_of(hash: u64) -> usize {
    const _: () = assert!(SETS.is_power_of_two());
    (hash >> (64 - SETS.trailing_zeros())) as usize
}

impl<A: Copy + Default> Cache<A> {
    /// Every entry ends.
    pub(crate) fn invalidate(&mut self) {
        self.epoch = Epoch::default();
        self.bump();
    }

    fn bump(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
            if let Some(sets) = self.sets.as_mut() {
                for way in sets.iter_mut().flat_map(|s| s.ways.iter_mut()) {
                    way.generation = 0;
                }
            }
        }
    }

    /// Every entry ends if `epoch` is not the cache's.
    #[inline]
    pub(crate) fn sync(&mut self, epoch: Epoch) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.bump();
            add(N::EpochEnds, 1);
        }
    }

    /// The entry made from what `self.probe` holds, if there is one.
    pub(crate) fn lookup(&self) -> Option<&Entry<A>> {
        let p = &self.probe;
        let set = &self.sets.as_ref()?[set_of(p.hash)];
        set.ways.iter().find(|e| {
            e.generation == self.generation
                && e.hash == p.hash
                && e.stage_ptr == p.stage_ptr
                && e.pso_raw == p.pso_raw
                && e.compute == p.compute
                && e.table_count == p.table_count
                && e.tables[..usize::from(e.table_count)] == p.tables[..usize::from(p.table_count)]
                && e.indirect.is_none_or(|i| i == p.indirect_epoch)
                && e.guards == p.guards
        })
    }

    /// Keeps what a stage resolved under `self.probe`.
    pub(crate) fn insert(&mut self, args: &[A], srv_table_len: u8, shifts: u32, indirect_dependent: bool) {
        let generation = self.generation;
        let p = &self.probe;
        let sets = self.sets.get_or_insert_with(|| vec![Set::default(); SETS].into_boxed_slice());
        let set = &mut sets[set_of(p.hash)];
        let same = |e: &Entry<A>| {
            e.generation == generation
                && e.hash == p.hash
                && e.stage_ptr == p.stage_ptr
                && e.pso_raw == p.pso_raw
                && e.compute == p.compute
                && e.guards == p.guards
        };
        let way = set
            .ways
            .iter()
            .position(same)
            .or_else(|| set.ways.iter().position(|e| e.generation != generation))
            .unwrap_or_else(|| {
                let w = usize::from(set.next);
                set.next = ((w + 1) % WAYS) as u8;
                w
            });
        let e = &mut set.ways[way];
        e.generation = generation;
        e.hash = p.hash;
        e.stage_ptr = p.stage_ptr;
        e.pso_raw = p.pso_raw;
        e.compute = p.compute;
        e.table_count = p.table_count;
        e.tables = p.tables;
        e.guards.clear();
        e.guards.extend_from_slice(&p.guards);
        e.indirect = indirect_dependent.then_some(p.indirect_epoch);
        e.shifts = shifts;
        e.srv_table_len = srv_table_len;
        e.total_len = args.len() as u8;
        e.args[..args.len()].copy_from_slice(args);
    }
}

/// The counts of the periodic line.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum N {
    /// Stages that could be cached and were looked up; of them found.
    Lookups,
    Hits,
    /// Eligible stages not looked up: a table not described, an entry past the heap,
    /// more records than kept.
    Uncacheable,
    /// Misses resolved and kept; misses not kept (an argument not steady, or a count
    /// or record changed while resolving).
    Inserts,
    Refused,
    /// Of the refused, those whose records changed while they were resolved.
    RecordsMoved,
    /// Times every entry ended at a change of the epoch.
    EpochEnds,
    /// Records read for lookups.
    Guards,
    /// Timed samples: lookups (with their records' reads) and resolutions of misses,
    /// in ns.
    ProbeSamples,
    ProbeNs,
    ResolveSamples,
    ResolveNs,
    /// Verify: found entries compared with a fresh resolution; of them differing in an
    /// argument or the shifts; fresh resolutions not steady.
    Compared,
    Mismatches,
    Unsteady,
}

const COUNTS: usize = N::Unsteady as usize + 1;
static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

struct Local {
    counts: [Cell<u64>; COUNTS],
    adds: Cell<u32>,
}

thread_local! {
    static LOCAL: Local = const { Local { counts: [const { Cell::new(0) }; COUNTS], adds: Cell::new(0) } };
}

/// A thread's counts go to the total after this many additions.
const TOGETHER: u32 = 512;

#[inline]
pub(crate) fn add(n: N, by: u64) {
    LOCAL.with(|l| {
        let c = &l.counts[n as usize];
        c.set(c.get() + by);
        let adds = l.adds.get() + 1;
        if adds >= TOGETHER {
            l.adds.set(0);
            for (t, c) in TOTAL.iter().zip(&l.counts) {
                let v = c.replace(0);
                if v != 0 {
                    t.fetch_add(v, Relaxed);
                }
            }
        } else {
            l.adds.set(adds);
        }
    });
}

/// One in this many lookups and resolutions is timed.
const SAMPLE: u32 = 64;

/// Whether to time this one.
#[inline]
pub(crate) fn sample() -> bool {
    thread_local! {
        static TICK: Cell<u32> = const { Cell::new(0) };
    }
    TICK.with(|t| {
        let n = t.get().wrapping_add(1);
        t.set(n);
        n % SAMPLE == 0
    })
}

/// The first mismatches said in full.
#[cfg(feature = "diagnostics")]
pub(crate) fn say_mismatch() -> bool {
    static SAID: AtomicU64 = AtomicU64::new(0);
    SAID.fetch_add(1, Relaxed) < 24
}

/// The `bind cache:` line, about every ten seconds, with the switch on.
pub(crate) fn line() {
    if mode() == Mode::Off {
        return;
    }
    static SINCE: std::sync::Mutex<Option<(std::time::Instant, u64)>> = std::sync::Mutex::new(None);
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let frame = crate::queue::presented();
    let Some((then, then_frame)) = *since else {
        *since = Some((now, frame));
        TOTAL.iter().for_each(|c| c.store(0, Relaxed));
        return;
    };
    let secs = now.duration_since(then).as_secs_f64();
    if secs < 9.5 {
        return;
    }
    *since = Some((now, frame));
    drop(since);
    let c: [u64; COUNTS] = std::array::from_fn(|i| TOTAL[i].swap(0, Relaxed));
    let frames = frame.saturating_sub(then_frame).max(1) as f64;
    let f = |n: N| c[n as usize] as f64 / frames;
    let avg = |ns: N, samples: N| {
        let s = c[samples as usize];
        if s == 0 { 0.0 } else { c[ns as usize] as f64 / s as f64 }
    };
    let probe_ns = avg(N::ProbeNs, N::ProbeSamples);
    let resolve_ns = avg(N::ResolveNs, N::ResolveSamples);
    let lookups = f(N::Lookups);
    let hits = f(N::Hits);
    let misses = lookups - hits;
    // A hit saves a resolution; every lookup pays its records' reads, and a miss kept
    // reads them once more.
    let saved_ms = (hits * resolve_ns - lookups * probe_ns - f(N::Inserts) * probe_ns) / 1e6;
    tracing::info!(
        "bind cache ({VAR}={:?}): per frame over {frames:.0} frames: lookups={lookups:.0} hits={hits:.0} ({:.1}%) \
         misses={misses:.0} uncacheable={:.0} inserts={:.0} refused={:.0} (records_moved={:.1}) epoch_ends={:.0} \
         records_read={:.0}; lookup {probe_ns:.0} ns, resolution {resolve_ns:.0} ns; est. saved {saved_ms:.2} ms/frame \
         (CPU, summed over translators); verify: compared={:.0} mismatches={} unsteady={}",
        mode(),
        if lookups > 0.0 { hits * 100.0 / lookups } else { 0.0 },
        f(N::Uncacheable),
        f(N::Inserts),
        f(N::Refused),
        f(N::RecordsMoved),
        f(N::EpochEnds),
        f(N::Guards),
        f(N::Compared),
        c[N::Mismatches as usize],
        c[N::Unsteady as usize],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        assert_eq!(parse(None), Mode::Off);
        for v in ["", "0", "off", "2", "no"] {
            assert_eq!(parse(Some(v)), Mode::Off, "{v:?}");
        }
        for v in ["1", " 1\r\n", "on", "TRUE"] {
            assert_eq!(parse(Some(v)), Mode::On, "{v:?}");
        }
        assert_eq!(parse(Some("Verify")), Mode::Verify);
    }

    fn probe(cache: &mut Cache<u64>, stage: usize, guards: &[[u64; 4]], indirect: u64) {
        let p = &mut cache.probe;
        p.stage_ptr = stage;
        p.pso_raw = 7;
        p.compute = false;
        p.table_count = 1;
        p.tables[0] = TableKey { slot: 3, ..Default::default() };
        p.guards.clear();
        p.guards.extend_from_slice(guards);
        p.indirect_epoch = indirect;
        p.seal();
    }

    #[test]
    fn found_by_records_and_not_after_a_record_changed() {
        let mut cache = Cache::<u64>::default();
        cache.sync(Epoch { list_id: 1, ..Default::default() });
        probe(&mut cache, 0x100, &[[1, 2, 3, 4]], 0);
        assert!(cache.lookup().is_none());
        cache.insert(&[42], 1, 5, false);
        // The same records, another indirect epoch: found (no argument depends on it).
        probe(&mut cache, 0x100, &[[1, 2, 3, 4]], 9);
        let e = cache.lookup().expect("found");
        assert_eq!((e.args[0], e.shifts, e.total_len), (42, 5, 1));
        // A record written since: not found.
        probe(&mut cache, 0x100, &[[1, 2, 3, 5]], 9);
        assert!(cache.lookup().is_none());
        // Another stage with the same records: not found.
        probe(&mut cache, 0x200, &[[1, 2, 3, 4]], 9);
        assert!(cache.lookup().is_none());
    }

    #[test]
    fn indirect_dependent_entries_end_with_the_indirect_epoch() {
        let mut cache = Cache::<u64>::default();
        cache.sync(Epoch { list_id: 1, ..Default::default() });
        probe(&mut cache, 0x100, &[[1, 2, 3, 4]], 4);
        cache.insert(&[42], 0, 0, true);
        assert!(cache.lookup().is_some());
        probe(&mut cache, 0x100, &[[1, 2, 3, 4]], 5);
        assert!(cache.lookup().is_none());
    }

    #[test]
    fn epoch_change_and_invalidate_end_everything() {
        let mut cache = Cache::<u64>::default();
        cache.sync(Epoch { list_id: 1, ..Default::default() });
        probe(&mut cache, 0x100, &[[1, 2, 3, 4]], 0);
        cache.insert(&[42], 0, 0, false);
        cache.sync(Epoch { list_id: 1, texture_writes: 1, ..Default::default() });
        assert!(cache.lookup().is_none());
        cache.insert(&[43], 0, 0, false);
        assert!(cache.lookup().is_some());
        cache.invalidate();
        assert!(cache.lookup().is_none());
    }

    #[test]
    fn a_set_keeps_several_variants_of_a_stage() {
        let mut cache = Cache::<u64>::default();
        cache.sync(Epoch { list_id: 1, ..Default::default() });
        for k in 0..WAYS as u64 {
            probe(&mut cache, 0x100, &[[k, 0, 0, 0]], 0);
            cache.insert(&[k], 0, 0, false);
        }
        for k in 0..WAYS as u64 {
            probe(&mut cache, 0x100, &[[k, 0, 0, 0]], 0);
            assert_eq!(cache.lookup().map(|e| e.args[0]), Some(k));
        }
    }
}
