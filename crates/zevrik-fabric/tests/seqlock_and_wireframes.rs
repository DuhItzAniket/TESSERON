//! Concurrency torture tests (1,000,000 updates), cross-process SHM tests, temporal arena
//! capability safety tests, and `Apsidal` / `Oktara` TMR-FEC wireframe tests.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use zevrik_fabric::{
    decode_protected_tile_mask, encode_protected_tile_mask, ApsidalReflexGrant, ArenaError,
    OktaraTileHeader, PayloadKind, WireError, ZevrikArena, ZevrikLinkState, ZevrikSlotHandle,
    ZevrikStateTable, KYMARA_ENGINE_NLOS_DEEPRX, LINK_FLAG_HARQ_ACK,
    OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE, TTA_CLEAR_LOS_MS,
};

#[inline]
const fn compute_state_invariant_tag(slot_id: u64, sinr: i16, tbs: u32, pos_x: i16) -> u16 {
    let mix = slot_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((sinr as u16 as u64) << 17)
        .wrapping_add((tbs as u64) << 5)
        .wrapping_add(pos_x as u16 as u64);
    ((mix ^ (mix >> 32) ^ (mix >> 16)) & 0xFFFF) as u16
}

#[test]
fn seqlock_1m_updates_zero_torn_reads() {
    const UPDATES: u64 = if cfg!(miri) { 64 } else { 1_000_000 };
    const SESSION_ID: u64 = 0x7E55_E206_0001;

    let table = Arc::new(ZevrikStateTable::new(64).expect("valid power-of-two table"));
    let done = Arc::new(AtomicBool::new(false));
    let total_verified_reads = Arc::new(AtomicU64::new(0));

    // Seed initial state before readers start.
    let init_tag = compute_state_invariant_tag(0, 1800, 32_768, 100);
    table
        .publish(ZevrikLinkState {
            session_id: SESSION_ID,
            slot_id: 0,
            rbir_sinr_centidb: 1800,
            next_tbs_bytes: 32_768,
            pos_xyz_dm: [100, -50, 220],
            app_tag_u16: init_tag,
            tai_timestamp_ns: 0,
            ..ZevrikLinkState::default()
        })
        .expect("seed publish");

    // Spawn 2 concurrent reader threads verifying cross-word algebraic invariants on every snapshot.
    let mut readers = Vec::new();
    for _ in 0..2 {
        let t_ref = Arc::clone(&table);
        let done_ref = Arc::clone(&done);
        let count_ref = Arc::clone(&total_verified_reads);
        readers.push(thread::spawn(move || {
            let mut local_reads = 0u64;
            while !done_ref.load(Ordering::Relaxed) || local_reads == 0 {
                if let Ok((st, gen)) = t_ref.read_session_bounded(SESSION_ID, 4096) {
                    assert_eq!(gen & 1, 0, "committed generation must always be even");
                    assert_eq!(st.session_id, SESSION_ID);
                    let expected_tag = compute_state_invariant_tag(
                        st.slot_id,
                        st.rbir_sinr_centidb,
                        st.next_tbs_bytes,
                        st.pos_xyz_dm[0],
                    );
                    assert_eq!(
                        st.app_tag_u16, expected_tag,
                        "TORN SEQLOCK READ DETECTED at slot {}",
                        st.slot_id
                    );
                    assert_eq!(st.tai_timestamp_ns, st.slot_id.wrapping_mul(125_000));
                    local_reads += 1;
                }
            }
            count_ref.fetch_add(local_reads, Ordering::Relaxed);
        }));
    }

    // Writer hammers rapid 250-us-slot mutations across all payload words.
    for slot in 1..=UPDATES {
        let sinr = ((slot % 3000) as i16) - 500;
        let tbs = 2048 + ((slot as u32 & 63) * 512);
        let pos_x = ((slot % 1200) as i16) - 600;
        let tag = compute_state_invariant_tag(slot, sinr, tbs, pos_x);
        table
            .publish(ZevrikLinkState {
                session_id: SESSION_ID,
                slot_id: slot,
                rbir_sinr_centidb: sinr,
                sinr_ewma_centidb: sinr / 2,
                doppler_hz_u16: (slot & 0x0FFF) as u16,
                tta_blockage_ms: (slot % 50) as u16,
                p_nlos_q15: ((slot * 137) & 0x7FFF) as u16,
                bler_ewma_q16: 655,
                next_tbs_bytes: tbs,
                pos_xyz_dm: [pos_x, -pos_x, 185],
                active_mcs: (slot % 29) as u8,
                active_beam: (slot & 63) as u8,
                harq_rv_ack: LINK_FLAG_HARQ_ACK,
                target_class: 2,
                engine_profile: (slot % 3) as u8,
                flags: LINK_FLAG_HARQ_ACK,
                prb_load_q8: 200,
                slice_5qi: 82,
                app_tag_u16: tag,
                tai_timestamp_ns: slot.wrapping_mul(125_000),
            })
            .expect("writer publish");
    }

    done.store(true, Ordering::Release);
    for r in readers {
        r.join().expect("reader panicked");
    }

    let final_state = table.read_session(SESSION_ID).expect("final read").0;
    assert_eq!(final_state.slot_id, UPDATES);
    assert!(total_verified_reads.load(Ordering::Relaxed) > 0);
}

#[test]
fn concurrent_kymara_phy_and_kovara_isac_writers_never_clobber() {
    const SESSION_ID: u64 = 42;
    const ITERS: u64 = if cfg!(miri) { 32 } else { 40_000 };
    let table = Arc::new(ZevrikStateTable::new(32).unwrap());

    let t_phy = Arc::clone(&table);
    let phy_writer = thread::spawn(move || {
        for s in 1..=ITERS {
            t_phy
                .upsert_with(SESSION_ID, |prev| {
                    let mut st = prev.unwrap_or_default();
                    st.slot_id = s;
                    st.rbir_sinr_centidb = 1450;
                    st.next_tbs_bytes = 24_576;
                    st
                })
                .unwrap();
        }
    });

    let t_isac = Arc::clone(&table);
    let isac_writer = thread::spawn(move || {
        for k in 1..=ITERS {
            t_isac
                .upsert_with(SESSION_ID, |prev| {
                    let mut st = prev.unwrap_or_default();
                    st.pos_xyz_dm = [125, -84, 310];
                    st.tta_blockage_ms = 7;
                    st.p_nlos_q15 = 29_000;
                    st.app_tag_u16 = (k & 0xFFFF) as u16;
                    st
                })
                .unwrap();
        }
    });

    phy_writer.join().unwrap();
    isac_writer.join().unwrap();

    let (merged, _) = table.read_session(SESSION_ID).unwrap();
    assert_eq!(merged.slot_id, ITERS);
    assert_eq!(merged.rbir_sinr_centidb, 1450);
    assert_eq!(merged.next_tbs_bytes, 24_576);
    assert_eq!(merged.pos_xyz_dm, [125, -84, 310]);
    assert_eq!(merged.tta_blockage_ms, 7);
    assert_eq!(merged.p_nlos_q15, 29_000);
    assert_eq!(merged.app_tag_u16, (ITERS & 0xFFFF) as u16);
}

#[test]
fn open_addressing_prevents_modulo_collisions_and_shm_roundtrips() {
    // 1. In-memory open-addressing check (runs under both native & Miri).
    let mem_table = ZevrikStateTable::new(16).unwrap();
    for idx in 1..=16u64 {
        let sid = idx * 16 + 1; // Deliberately congruent modulo 16 before SplitMix64!
        mem_table
            .publish(ZevrikLinkState {
                session_id: sid,
                slot_id: idx * 100,
                rbir_sinr_centidb: (idx as i16) * 100,
                tta_blockage_ms: TTA_CLEAR_LOS_MS,
                ..ZevrikLinkState::default()
            })
            .unwrap();
    }
    for idx in 1..=16u64 {
        let sid = idx * 16 + 1;
        let (st, _) = mem_table.read_session(sid).unwrap();
        assert_eq!(st.session_id, sid);
        assert_eq!(st.slot_id, idx * 100);
    }

    // 2. Cross-mapping POSIX `/dev/shm` roundtrip (native Unix).
    #[cfg(all(unix, not(miri)))]
    {
        let shm_path =
            std::env::temp_dir().join(format!("tesseron_zevrik_test_{}.shm", std::process::id()));
        let writer_table = ZevrikStateTable::open_or_create_shm(&shm_path, 16, true).unwrap();
        for idx in 1..=16u64 {
            let sid = idx * 16 + 1;
            writer_table
                .publish(ZevrikLinkState {
                    session_id: sid,
                    slot_id: idx * 100,
                    rbir_sinr_centidb: (idx as i16) * 100,
                    tta_blockage_ms: TTA_CLEAR_LOS_MS,
                    ..ZevrikLinkState::default()
                })
                .unwrap();
        }

        let reader_table = ZevrikStateTable::open_or_create_shm(&shm_path, 16, false).unwrap();
        for idx in 1..=16u64 {
            let sid = idx * 16 + 1;
            let (st, _) = reader_table.read_session(sid).unwrap();
            assert_eq!(st.session_id, sid);
            assert_eq!(st.slot_id, idx * 100);
            assert_eq!(st.rbir_sinr_centidb, (idx as i16) * 100);
        }
        let _ = std::fs::remove_file(&shm_path);
    }
}

#[test]
fn arena_enforces_temporal_capability_safety_and_reader_pinning() {
    let arena = ZevrikArena::new(8, 65_536).unwrap();
    assert_eq!(arena.available(), 8);

    let mut lease = arena.try_acquire().unwrap();
    lease.as_mut_slice()[..12].copy_from_slice(b"TESSERON_6G!");
    let handle = lease
        .freeze(12, PayloadKind::SemanticTensor, 0x00A5)
        .unwrap();

    // Wasm 2x u64 register roundtrip preserves exact capability bits.
    let (lo, hi) = handle.to_wasm_regs();
    assert_eq!(ZevrikSlotHandle::from_wasm_regs(lo, hi), handle);

    // Pinning via `ArenaReadGuard` blocks premature `release()`.
    {
        let guard = arena.read_frozen(handle).unwrap();
        assert_eq!(&*guard, b"TESSERON_6G!");
        assert_eq!(arena.release(handle), Err(ArenaError::ReadersStillActive));
    }

    // Once guard drops, `release()` succeeds and invalidates `handle` via generation bump.
    arena.release(handle).unwrap();
    assert_eq!(arena.available(), 8);
    assert!(matches!(
        arena.read_frozen(handle),
        Err(ArenaError::StaleOrInvalidHandle)
    ));
    assert_eq!(arena.release(handle), Err(ArenaError::StaleOrInvalidHandle));
}

#[test]
fn apsidal_grant_crc_and_oktara_tmr_fec_mask_recover_bit_flips() {
    let link_state = ZevrikLinkState {
        session_id: 99,
        slot_id: 777,
        rbir_sinr_centidb: 850,
        tta_blockage_ms: 6,
        p_nlos_q15: 28_000, // Imminent Fresnel blockage!
        next_tbs_bytes: 8_192,
        active_beam: 27,
        ..ZevrikLinkState::default()
    };

    let grant = ApsidalReflexGrant::safe_fallback(&link_state);
    assert!(grant.is_valid());
    assert_eq!(grant.kymara_engine_id, KYMARA_ENGINE_NLOS_DEEPRX);
    assert_eq!(
        grant.oktara_policy_id,
        OKTARA_POLICY_PRE_BLOCKAGE_AGGRESSIVE
    );

    let mut raw = grant.to_le_bytes();
    assert!(ApsidalReflexGrant::from_le_bytes(&raw).is_valid());
    raw[16] ^= 0x01; // Corrupt MCS byte
    assert!(!ApsidalReflexGrant::from_le_bytes(&raw).is_valid());

    // Oktara 24B tile header + Rate-1/3 TMR majority-vote bitmask FEC test
    let hdr = OktaraTileHeader {
        flags: 0x03,
        dtype: 1, // FP16
        session_id: 99,
        frame_seq: 1024,
        task_id: 7,
        tile_idx: 2,
        num_tiles: 8,
        chan_start: 64,
        chan_count: 32,
    };
    let wire_hdr = hdr.encode();
    assert_eq!(OktaraTileHeader::decode(&wire_hdr).unwrap(), hdr);

    let raw_mask = [0b1010_0101u8, 0b0011_1100, 0b1111_0000, 0b0101_1010];
    let bn_mean_bits: u16 = 0x3C00; // 1.0 in IEEE 754 FP16
    let mut mask_wire = [0u8; 32];
    let written = encode_protected_tile_mask(&raw_mask, bn_mean_bits, &mut mask_wire).unwrap();
    assert_eq!(written, hdr.protected_mask_wire_len());

    // Inject wireless bit flips into Copy 0, Copy 1, and Copy 2 at non-overlapping bit positions!
    mask_wire[0] ^= 0b1000_0001; // 2 bit flips in Copy 0 byte 0
    mask_wire[4 + 1] ^= 0b0100_0010; // 2 bit flips in Copy 1 byte 1
    mask_wire[8 + 3] ^= 0b0001_1000; // 2 bit flips in Copy 2 byte 3

    let mut recovered_mask = [0u8; 4];
    let (recovered_bn, corrected) =
        decode_protected_tile_mask(&mask_wire[..written], 4, &mut recovered_mask).unwrap();
    assert_eq!(recovered_mask, raw_mask);
    assert_eq!(recovered_bn, bn_mean_bits);
    assert_eq!(corrected, 6);

    // Corrupting the SAME bit position across 2 of 3 copies defeats TMR, and CRC-16 catches it!
    mask_wire[0] ^= 0b0000_0100;
    mask_wire[4] ^= 0b0000_0100;
    assert_eq!(
        decode_protected_tile_mask(&mask_wire[..written], 4, &mut recovered_mask),
        Err(WireError::MaskCrcMismatchAfterFec)
    );
}
