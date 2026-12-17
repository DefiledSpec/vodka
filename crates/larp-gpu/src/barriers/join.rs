//! `VODKA_BARRIER_JOIN` (`crate::perf_flags::barrier_join`): two barrier
//! calls recorded one right behind the other, with no command between
//! them, as one call. On the card each `Barrier` call drains; the
//! entries of one call are not ordered among themselves, so what the
//! two calls ordered through each other is added explicitly.
//!
//! Two calls `A` then `B` order (i) what each entry orders, and (ii) the
//! chain through both: work in an entry `a`'s sync before against work in
//! an entry `b`'s sync after, wherever `a`'s sync after meets `b`'s sync
//! before; a texture `a`'s layout change done before `b`'s after; a
//! texture `b`'s layout change done after `a`'s before. One call of all
//! the entries keeps (i); for (ii) each such pair adds the global barrier
//! `a` before to `b` after (the access pair D3D12 takes in a global
//! barrier, else any access, as [`super::Read`]'s `host_access`), widens
//! a texture `a`'s sync after by `b`'s and a texture `b`'s sync before by
//! `a`'s. Stages are compared by class (copy and resolve; everything
//! else; video), so pairs meet more often than they do on the card: an
//! extra bridge orders more, never less.
//!
//! Not joined: either side with a split, discard, undefined layout or
//! no-access entry ([`super::ordering_boundary`]), or the same texture
//! range on both sides.
//!
//! b33b: texture entries on either side are never joined. b33 widened
//! texture syncs for the chain, and a host list then failed to close
//! (E_INVALIDARG) during loading; a joined call now holds only global
//! barriers (the queued title ones, the wait's, the bridges, each pair of
//! sync and access taken whole from an entry of the two calls, or any
//! access) and the wait's buffer barriers, and is checked for D3D12's
//! basic rules before it is recorded ([`valid`]). The last joined call of
//! a list is kept and said if the list does not close ([`said_on_fail`]).

use super::*;

/// The class bits of a sync mask: what it may meet.
fn classes(sync: u32) -> u32 {
    const COPY: u32 = SYNC_COPY | SYNC_RESOLVE;
    const VIDEO: u32 = 0x10_0000 | 0x20_0000 | 0x40_0000;
    let sync = sync & !SYNC_SPLIT;
    if sync == SYNC_NONE {
        return 0;
    }
    if sync & SYNC_ALL != 0 {
        return 0b111;
    }
    u32::from(sync & COPY != 0) | u32::from(sync & !(COPY | VIDEO) != 0) << 1 | u32::from(sync & VIDEO != 0) << 2
}

/// Whether a sync after meets a sync before: the chain the two orders
/// make one after the other.
fn meets(after: u32, before: u32) -> bool {
    classes(after) & classes(before) != 0
}

/// One entry's sync and access pairs.
#[derive(Clone, Copy)]
struct Side {
    sync: [u32; 2],
    access: [u32; 2],
}

/// The global barrier that keeps what `a` then `b` ordered through each
/// other, when they chain and both have work to order.
fn bridge(a: Side, b: Side) -> Option<Global> {
    if !meets(a.sync[1], b.sync[0]) || a.sync[0] == SYNC_NONE || b.sync[1] == SYNC_NONE {
        return None;
    }
    let mut g = Global { sync: [a.sync[0], b.sync[1]], access: [a.access[0], b.access[1]] };
    if !g.global_takes() {
        g.access = [ACCESS_COMMON, ACCESS_COMMON];
    }
    Some(g)
}

fn widen(sync: &mut u32, by: u32) {
    if *sync & SYNC_ALL == 0 {
        *sync |= by & !SYNC_SPLIT;
    }
}

fn boundary_buffers(buffers: &[Buffer]) -> bool {
    buffers.iter().any(|b| b.access.contains(&ACCESS_NO_ACCESS) || b.sync.iter().any(|s| s & SYNC_SPLIT != 0))
}

/// Joins `globals`, `buffers` and `textures` (`b`, recorded second) into
/// the queued globals and textures `a` (recorded first): bridges added to
/// `a_globals`, texture syncs widened. `false` (nothing changed): not
/// joinable.
fn join(
    a_globals: &mut Vec<Global>,
    a_textures: &mut [Texture],
    b_globals: &[Global],
    b_buffers: &[Buffer],
    b_textures: &mut Vec<Texture>,
) -> bool {
    if ordering_boundary(a_globals, a_textures)
        || ordering_boundary(b_globals, b_textures)
        || boundary_buffers(b_buffers)
        || b_textures.iter().any(|b| {
            a_textures.iter().any(|a| a.resource == b.resource && subresources_overlap(a.sub, b.sub))
        })
    {
        totals::add([(totals::JOIN_REFUSED, 1)]);
        return false;
    }
    #[cfg(feature = "diagnostics")]
    let before = (a_globals.clone(), a_textures.to_vec(), b_textures.clone());
    let a_sides: smallvec::SmallVec<[Side; 16]> = a_globals
        .iter()
        .map(|g| Side { sync: g.sync, access: g.access })
        .chain(a_textures.iter().map(|t| Side { sync: t.sync, access: t.access }))
        .collect();
    let b_sides: smallvec::SmallVec<[Side; 16]> = b_globals
        .iter()
        .map(|g| Side { sync: g.sync, access: g.access })
        .chain(b_buffers.iter().map(|b| Side { sync: b.sync, access: b.access }))
        .chain(b_textures.iter().map(|t| Side { sync: t.sync, access: t.access }))
        .collect();
    let mut bridges: smallvec::SmallVec<[Global; 8]> = smallvec::SmallVec::new();
    for a in &a_sides {
        for b in &b_sides {
            if let Some(g) = bridge(*a, *b)
                && !bridges.contains(&g)
            {
                bridges.push(g);
            }
        }
    }
    // A texture of `a`: its layout change done before what follows `b`.
    for t in a_textures.iter_mut() {
        let after = t.sync[1];
        for b in &b_sides {
            if meets(after, b.sync[0]) {
                widen(&mut t.sync[1], b.sync[1]);
            }
        }
    }
    // A texture of `b`: its layout change done after what precedes `a`.
    for t in b_textures.iter_mut() {
        let before = t.sync[0];
        for a in &a_sides {
            if meets(a.sync[1], before) {
                widen(&mut t.sync[0], a.sync[0]);
            }
        }
    }
    totals::add([(totals::JOIN_BRIDGES, bridges.len() as u64)]);
    a_globals.extend_from_slice(b_globals);
    a_globals.extend_from_slice(&bridges);
    dedup_globals(a_globals);
    #[cfg(feature = "diagnostics")]
    check(&before.0, &before.1, b_globals, b_buffers, &before.2, a_globals, a_textures, b_textures);
    true
}

/// The b33d proof (diagnostics builds): the joined call keeps every entry
/// of both calls (a global covered by one of the call's, a texture with
/// its sync widened only) and every chain through them (a global from
/// the first's before to the second's after, texture syncs widened).
/// Counted; the first failures said.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
fn check(
    a_globals: &[Global],
    a_textures: &[Texture],
    b_globals: &[Global],
    b_buffers: &[Buffer],
    b_textures: &[Texture],
    joined: &[Global],
    a_after: &[Texture],
    b_after: &[Texture],
) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static SAID: AtomicU32 = AtomicU32::new(0);
    let covers = |r: &Global, sync: [u32; 2], access: [u32; 2]| {
        sync_covers(r.sync[0], sync[0])
            && sync_covers(r.sync[1], sync[1])
            && access_covers(r.access[0], access[0])
            && access_covers(r.access[1], access[1])
    };
    let kept = |g: &Global| joined.iter().any(|r| covers(r, g.sync, g.access));
    let widened = |was: &[Texture], now: &[Texture]| {
        was.len() == now.len()
            && was.iter().zip(now).all(|(w, n)| {
                w.resource == n.resource
                    && w.sub == n.sub
                    && w.layout == n.layout
                    && w.access == n.access
                    && w.flags == n.flags
                    && sync_covers(n.sync[0], w.sync[0])
                    && sync_covers(n.sync[1], w.sync[1])
            })
    };
    let mut failed: Option<String> = None;
    let mut fail = |what: String| {
        failed.get_or_insert(what);
    };
    for g in a_globals.iter().chain(b_globals) {
        if !kept(g) {
            fail(format!("entry {} not kept", g.text()));
        }
    }
    if !widened(a_textures, a_after) || !widened(b_textures, b_after) {
        fail("a texture entry changed beyond its syncs".to_owned());
    }
    let a_sides: Vec<Side> = a_globals
        .iter()
        .map(|g| Side { sync: g.sync, access: g.access })
        .chain(a_textures.iter().map(|t| Side { sync: t.sync, access: t.access }))
        .collect();
    let b_sides: Vec<Side> = b_globals
        .iter()
        .map(|g| Side { sync: g.sync, access: g.access })
        .chain(b_buffers.iter().map(|b| Side { sync: b.sync, access: b.access }))
        .chain(b_textures.iter().map(|t| Side { sync: t.sync, access: t.access }))
        .collect();
    for a in &a_sides {
        for b in &b_sides {
            if !meets(a.sync[1], b.sync[0]) || a.sync[0] == SYNC_NONE || b.sync[1] == SYNC_NONE {
                continue;
            }
            if !joined.iter().any(|r| covers(r, [a.sync[0], b.sync[1]], [ACCESS_COMMON, ACCESS_COMMON]))
                && !joined.iter().any(|r| covers(r, [a.sync[0], b.sync[1]], [a.access[0], b.access[1]]))
            {
                fail(format!(
                    "chain sync {:#x}>{:#x} access {:#x}>{:#x} not bridged",
                    a.sync[0], b.sync[1], a.access[0], b.access[1]
                ));
            }
        }
    }
    for (was, now) in a_textures.iter().zip(a_after) {
        if b_sides.iter().any(|b| meets(was.sync[1], b.sync[0]) && !sync_covers(now.sync[1], b.sync[1])) {
            fail(format!("texture sync after {:#x} not widened", now.sync[1]));
        }
    }
    for (was, now) in b_textures.iter().zip(b_after) {
        if a_sides.iter().any(|a| meets(a.sync[1], was.sync[0]) && !sync_covers(now.sync[0], a.sync[0])) {
            fail(format!("texture sync before {:#x} not widened", now.sync[0]));
        }
    }
    totals::add([(totals::JOIN_CHECKED, 1)]);
    if let Some(what) = failed {
        totals::add([(totals::JOIN_CHECK_FAILED, 1)]);
        if SAID.fetch_add(1, Relaxed) < 16 {
            tracing::warn!("barrier join check failed: {what}");
        }
    }
}

/// A title call's `globals` and `textures` joined into the queued `batch`
/// where [`Batch::try_merge`] refuses them for textures queued and
/// global entries next. `false`: not joined (record the batch first).
pub(super) fn title(batch: &mut Batch, globals: &[Global], textures: &[Texture]) -> bool {
    // b33b: never (the queued textures would need their syncs widened).
    if !crate::perf_flags::barrier_join() || !batch.textures.is_empty() || !textures.is_empty() {
        return false;
    }
    let mut b_textures = textures.to_vec();
    let mut a_globals = std::mem::take(&mut batch.globals);
    let joined = join(&mut a_globals, &mut batch.textures, globals, &[], &mut b_textures);
    batch.globals = a_globals;
    if joined {
        batch.textures.extend_from_slice(&b_textures);
        totals::add([(totals::JOIN_TITLES, 1)]);
    }
    joined
}

/// A wait of the layer's own, `globals` (sanitized for a compute list
/// already) and `buffers`, about to be
/// recorded on `list`: with the switch, recorded now in one call with
/// the title barriers queued on the list, if any (`true`: recorded; the
/// caller records nothing more). Counts the wait when title barriers are
/// queued, with the switch or without. The caller says the wait was
/// recorded ([`waited`]) after.
pub(super) fn wait(list: &HostList, globals: &[Global], buffers: &[Buffer]) -> bool {
    if !list.has_queued_barriers() {
        return false;
    }
    totals::add([(totals::JOIN_WAIT_BEHIND_TITLE, 1)]);
    if !crate::perf_flags::barrier_join() {
        return false;
    }
    list.with_queued_barriers(|batch| {
        if !batch.textures.is_empty() {
            totals::add([(totals::JOIN_WAIT_TEXTURES, 1)]);
            return false;
        }
        let before = batch.globals.clone();
        let mut a_globals = std::mem::take(&mut batch.globals);
        let mut none = Vec::new();
        let joined = join(&mut a_globals, &mut [], globals, buffers, &mut none);
        if !joined {
            a_globals.truncate(0);
        }
        if joined && !valid(&a_globals, buffers) {
            totals::add([(totals::JOIN_INVALID, 1)]);
            // Not joined: the queue stays as it was.
            a_globals.truncate(0);
        }
        if a_globals.is_empty() {
            batch.globals = before;
            return false;
        }
        batch.globals = a_globals;
        let kept: smallvec::SmallVec<[[u32; 4]; 2]> =
            buffers.iter().map(|b| [b.sync[0], b.sync[1], b.access[0], b.access[1]]).collect();
        list.keep_joined(&batch.globals, &kept);
        record_joined(list, &batch.globals, buffers, &[]);
        totals::add([(totals::JOIN_WAITS, 1)]);
        true
    })
}

/// D3D12's basic rules for the entries of a joined call: no split, no
/// NO_ACCESS, sync NONE nowhere, and a global's
/// access pair one D3D12 takes in a global barrier.
fn valid(globals: &[Global], buffers: &[Buffer]) -> bool {
    let sync_ok = |s: u32| s != SYNC_NONE && s & SYNC_SPLIT == 0;
    let access_ok = |a: u32| a != ACCESS_NO_ACCESS;
    globals.iter().all(|g| {
        g.sync.iter().all(|&s| sync_ok(s)) && g.access.iter().all(|&a| access_ok(a)) && g.global_takes()
    }) && buffers.iter().all(|b| b.sync.iter().all(|&s| sync_ok(s)) && b.access.iter().all(|&a| access_ok(a)))
}

/// The text of a joined call kept by a list (`HostList::keep_joined`),
/// said when the list fails to close.
pub(crate) fn said_on_fail(globals: &[Global], buffers: &[[u32; 4]]) -> String {
    format!("last joined Barrier call: globals {globals:?}, buffers (sync before, after, access before, after) {buffers:?}")
}

/// A card-copy wait recorded while title barriers stay queued on `list`
/// (counted only: the queued ones record after the copy).
pub(super) fn card_wait(list: &HostList) {
    if list.has_queued_barriers() {
        totals::add([(totals::JOIN_CARD_WAIT_QUEUED, 1)]);
    }
}

/// A wait of the layer's own was recorded on `list`: a title call queued
/// next with nothing between is counted (`HostList::queue_barriers`).
pub(super) fn waited(list: &HostList) {
    list.set_wait_last(true);
}

/// One `Barrier` call of `globals`, `buffers` and `textures` on `list`,
/// timed with `VODKA_GPU_TIMING`.
fn record_joined(list: &HostList, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
    let mut groups = [D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default(), D3D12_BARRIER_GROUP::default()];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !buffers.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    totals::host_call(
        [u64::from(!globals.is_empty()), u64::from(!textures.is_empty()), u64::from(!buffers.is_empty())],
        globals.iter().map(|g| (g.sync, *g == FULL)),
        textures.iter().map(|t| t.sync),
        buffers.iter().map(|b| b.sync),
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "joined Barrier call: {} global, {} buffer, {} texture barriers",
            globals.len(),
            buffers.len(),
            textures.len()
        )
    });
    let timed = gputime::begin(list, gputime::kind(globals, textures));
    // SAFETY: an open list; `Global`, `Buffer` and `Texture` have the
    // layouts of the D3D12 barrier structs; the barriers outlive the
    // call, and the resources they borrow are held by the callers.
    unsafe { list.list7.Barrier(&groups[..count]) };
    gputime::finish(list, timed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(sync: [u32; 2], access: [u32; 2]) -> Global {
        Global { sync, access }
    }

    #[test]
    fn classes_meet() {
        assert!(meets(SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING));
        assert!(meets(SYNC_COPY, SYNC_ALL));
        assert!(!meets(SYNC_COPY, SYNC_PIXEL_SHADING));
        assert!(!meets(SYNC_NONE, SYNC_ALL));
    }

    #[test]
    fn chained_globals_bridge() {
        let mut a = vec![g([SYNC_PIXEL_SHADING, SYNC_COPY], [ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST])];
        let b = [g([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE])];
        assert!(join(&mut a, &mut [], &b, &[], &mut Vec::new()));
        assert!(a.iter().any(|x| x.sync == [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING]));
    }

    #[test]
    fn unchained_globals_no_bridge() {
        let mut a = vec![g([SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE])];
        let b = [g([SYNC_COPY, SYNC_COPY], [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE])];
        assert!(join(&mut a, &mut [], &b, &[], &mut Vec::new()));
        assert_eq!(a.len(), 2);
    }
}
