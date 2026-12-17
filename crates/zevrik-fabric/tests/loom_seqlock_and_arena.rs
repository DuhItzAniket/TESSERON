//! Exhaustive C++11 / ARMv8 weak-memory permutation model-checking proofs (`loom::model`)
//! for `ZevrikStateTable` (Boehm MSPC 2012 fence-paired seqlock) and `ZevrikArena`
//! (capability-handle zero-copy slab lifecycle + `UnsafeCell` causal access witness).
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p zevrik-fabric --test loom_seqlock_and_arena --release`

#![cfg(loom)]

use loom::sync::Arc;
use loom::thread;
use zevrik_fabric::{
    ArenaError, PayloadKind, ZevrikArena, ZevrikLinkState, ZevrikStateTable, TTA_CLEAR_LOS_MS,
};

#[inline]
const fn invariant_tag(slot_id: u64, sinr: i16, tbs: u32, pos_x: i16) -> u16 {
    let mix = slot_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((sinr as u16 as u64) << 17)
        .wrapping_add((tbs as u64) << 5)
        .wrapping_add(pos_x as u16 as u64);
    ((mix ^ (mix >> 32) ^ (mix >> 16)) & 0xFFFF) as u16
}

#[test]
fn loom_weak_memory_seqlock_never_tears_under_all_reorderings() {
    loom::model(|| {
        const SID: u64 = 7;
        let table = Arc::new(ZevrikStateTable::new(4).unwrap());

        let tag0 = invariant_tag(1, 1200, 8192, 140);
        table
            .publish(ZevrikLinkState {
                session_id: SID,
                slot_id: 1,
                rbir_sinr_centidb: 1200,
                next_tbs_bytes: 8192,
                pos_xyz_dm: [140, -30, 15],
                tta_blockage_ms: TTA_CLEAR_LOS_MS,
                app_tag_u16: tag0,
                ..ZevrikLinkState::default()
            })
            .unwrap();

        let t_writer = Arc::clone(&table);
        let writer = thread::spawn(move || {
            let tag1 = invariant_tag(2, -450, 4096, 220);
            t_writer
                .publish(ZevrikLinkState {
                    session_id: SID,
                    slot_id: 2,
                    rbir_sinr_centidb: -450,
                    next_tbs_bytes: 4096,
                    pos_xyz_dm: [220, 65, 18],
                    tta_blockage_ms: 9,
                    app_tag_u16: tag1,
                    ..ZevrikLinkState::default()
                })
                .unwrap();
        });

        // Reader concurrently inspects the slot across all weak-memory store/load permutations.
        if let Ok((snap, gen)) = table.read_session_bounded(SID, 4) {
            assert_eq!(gen & 1, 0);
            assert_eq!(snap.session_id, SID);
            let expected = invariant_tag(
                snap.slot_id,
                snap.rbir_sinr_centidb,
                snap.next_tbs_bytes,
                snap.pos_xyz_dm[0],
            );
            assert_eq!(
                snap.app_tag_u16, expected,
                "weak-memory seqlock tear observed under Loom!"
            );
        }

        writer.join().unwrap();
        let (final_snap, _) = table.read_session_bounded(SID, 4).unwrap();
        assert_eq!(final_snap.slot_id, 2);
    });
}

#[test]
fn loom_concurrent_phy_and_isac_partial_writers_preserve_orthogonal_fields() {
    loom::model(|| {
        const SID: u64 = 11;
        let table = Arc::new(ZevrikStateTable::new(4).unwrap());

        let t_phy = Arc::clone(&table);
        let phy = thread::spawn(move || {
            t_phy
                .upsert_with(SID, |prev| {
                    let mut st = prev.unwrap_or_default();
                    st.slot_id = 55;
                    st.rbir_sinr_centidb = 1850;
                    st.next_tbs_bytes = 16_384;
                    st
                })
                .unwrap();
        });

        let t_isac = Arc::clone(&table);
        let isac = thread::spawn(move || {
            t_isac
                .upsert_with(SID, |prev| {
                    let mut st = prev.unwrap_or_default();
                    st.pos_xyz_dm = [180, 20, 14];
                    st.tta_blockage_ms = 12;
                    st.p_nlos_q15 = 26_000;
                    st
                })
                .unwrap();
        });

        phy.join().unwrap();
        isac.join().unwrap();

        let (merged, _) = table.read_session_bounded(SID, 4).unwrap();
        assert_eq!(merged.slot_id, 55);
        assert_eq!(merged.rbir_sinr_centidb, 1850);
        assert_eq!(merged.next_tbs_bytes, 16_384);
        assert_eq!(merged.pos_xyz_dm, [180, 20, 14]);
        assert_eq!(merged.tta_blockage_ms, 12);
        assert_eq!(merged.p_nlos_q15, 26_000);
    });
}

#[test]
fn loom_arena_pinning_prevents_read_write_overlap_and_stale_reuse() {
    loom::model(|| {
        let arena = Arc::new(ZevrikArena::new(2, 64).unwrap());
        let mut lease = arena.try_acquire().unwrap();
        lease.as_mut_slice()[..8].copy_from_slice(b"ZEVRIK2!");
        let handle = lease.freeze(8, PayloadKind::SemanticTensor, 1).unwrap();

        let a_reader = Arc::clone(&arena);
        let reader = thread::spawn(move || {
            if let Ok(guard) = a_reader.read_frozen(handle) {
                assert_eq!(&*guard, b"ZEVRIK2!");
            }
        });

        // Concurrent release attempt while reader may be attaching, reading, or detaching:
        // If `release` succeeds, no reader can subsequently access or overlap a new write lease!
        if arena.release(handle).is_ok() {
            let mut next_lease = arena.try_acquire().unwrap();
            next_lease.as_mut_slice()[..8].copy_from_slice(b"NEWWRITE");
            let new_h = next_lease.freeze(8, PayloadKind::OfdmIqGrid, 2).unwrap();
            assert_eq!(
                arena.read_frozen(handle).err(),
                Some(ArenaError::StaleOrInvalidHandle)
            );
            let _ = arena.release(new_h);
        }

        reader.join().unwrap();
    });
}
