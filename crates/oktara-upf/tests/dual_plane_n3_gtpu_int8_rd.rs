use oktara_upf::{
    encode_gtpu_qfi_pdu, encode_int8_rd_payload, f16_bits_to_f32, f32_to_f16_bits,
    parse_gtpu_qfi_pdu, reconstruct_int8_to_f16_tolerant, solve_lagrangian_rd_int8,
    OktaraTaskRegistry, PfcpForwardAction, PfcpForwardingTable, PfcpPdrRule, PfcpQerProfile,
    SemanticWireQuant, TensorShape, MAX_TENSOR_CHANNELS, TASK_SPLIT_RESNET18,
};
use zevrik_fabric::encode_protected_tile_mask;

#[test]
fn dual_plane_n3_gtpu_pfcp_and_lagrangian_int8_tolerant_decode_verify() {
    // 1. Verify 3GPP TS 29.281 GTP-U + TS 38.415 QFI + TS 29.244 PFCP (PDR -> FAR -> QER):
    let mut pfcp = PfcpForwardingTable::new();
    assert!(pfcp.install_rule(
        0,
        PfcpPdrRule {
            active: true,
            teid: 0x00AB_CDEF,
            qfi: 9,
            far_id: 1,
            qer_id: 2,
            session_id: 0x2026_6601,
            task_id: TASK_SPLIT_RESNET18,
        },
        PfcpForwardAction::ForwardN6Quic9221 { peer_slot: 0 },
        PfcpQerProfile {
            qer_id: 2,
            mbr_kbps: 250_000,
            prefer_int8_wire: true,
            n3_tolerant_bitmask: true,
        },
    ));

    let sample_payload = [0xA5u8; 256];
    let mut pkt = [0u8; 512];
    let encoded_len = encode_gtpu_qfi_pdu(0x00AB_CDEF, 9, true, &sample_payload, &mut pkt)
        .expect("encode GTP-U+QFI");
    let view = parse_gtpu_qfi_pdu(&pkt[..encoded_len]).expect("parse GTP-U+QFI");
    assert_eq!(view.teid, 0x00AB_CDEF);
    assert_eq!(view.qfi, 9);
    assert!(view.pdu_type_ul);
    assert_eq!(view.payload, &sample_payload);

    let decision = pfcp.match_n3(&view).expect("PFCP PDR match");
    assert_eq!(decision.session_id, 0x2026_6601);
    assert!(decision.qer.prefer_int8_wire);
    assert_eq!(pfcp.packets_matched(), 1);

    // 2. Verify Lagrangian R-D solver selects symmetric INT8 under tight 12 dB TBS budget (~1.94x denser than FP16):
    let reg = OktaraTaskRegistry::with_canonical_split_models();
    let shape = TensorShape::split_resnet18_fp16();
    let mut clean_fp16 = vec![0u8; shape.total_bytes()];
    for ch in 0..usize::from(shape.channels) {
        let base = ch * shape.bytes_per_channel();
        let amp = if ch < 96 {
            1.5 - (ch as f32) * 0.01
        } else {
            0.05
        };
        for e in 0..shape.elements_per_channel() {
            let v = amp * (((e % 7) as f32) - 3.0) * 0.25;
            let bits = f32_to_f16_bits(v).to_le_bytes();
            clean_fp16[base + e * 2] = bits[0];
            clean_fp16[base + e * 2 + 1] = bits[1];
        }
    }

    let mut scores = [(0.0f32, 0u16); MAX_TENSOR_CHANNELS];
    let rd = solve_lagrangian_rd_int8(
        &clean_fp16,
        shape,
        TASK_SPLIT_RESNET18,
        12.0,
        12_000, // Tight NLoS TBS budget where INT8 retains ~2x more channels than FP16!
        true,
        Some(&reg),
        &mut scores,
    )
    .expect("Lagrangian R-D solution");
    assert_eq!(rd.wire_quant, SemanticWireQuant::SymmetricInt8);
    assert!(rd.estimated_wire_bytes <= 12_000);
    assert!((64..=128).contains(&rd.retained_channels));

    let rd_fp16 = solve_lagrangian_rd_int8(
        &clean_fp16,
        shape,
        TASK_SPLIT_RESNET18,
        12.0,
        12_000,
        false,
        Some(&reg),
        &mut scores,
    )
    .expect("FP16-only R-D baseline");
    assert!(
        rd.total_rd_cost < rd_fp16.total_rd_cost,
        "INT8 R-D cost ({:.4}) must strictly beat FP16-only ({:.4}) under tight TBS",
        rd.total_rd_cost,
        rd_fp16.total_rd_cost
    );

    let mut int8_buf = vec![0u8; shape.total_bytes()];
    let wire_len =
        encode_int8_rd_payload(&clean_fp16, shape, &rd, &mut int8_buf).expect("INT8 encode");
    assert!(wire_len < shape.total_bytes() / 2);

    // 3. Verify N3/UDP-Lite fault-tolerant bitmask decode survives BOTH TMR-correctable and residual multi-bit flips!
    let mask_bytes = usize::from(shape.channels).div_ceil(8);
    let mut tmr_mask = vec![0u8; mask_bytes * 3 + 4];
    encode_protected_tile_mask(&rd.channel_mask[..mask_bytes], 0, &mut tmr_mask).unwrap();
    // Flip 2 of 3 copies of bit 0 in byte 0 (simulating residual 0 dB TR 38.901 bitmask corruption past TMR!):
    tmr_mask[0] ^= 0x01;
    tmr_mask[mask_bytes] ^= 0x01;

    let mut recon_fp16 = vec![0u8; shape.total_bytes()];
    let rep = reconstruct_int8_to_f16_tolerant(
        &tmr_mask,
        &int8_buf[..wire_len],
        shape,
        TASK_SPLIT_RESNET18,
        Some(&reg),
        &mut recon_fp16,
    )
    .expect("fault-tolerant INT8 decode must never panic on residual bitmask flips");
    assert!(rep.residual_mask_mismatch_handled);
    assert!(rep.channels_decoded > 0);
    // Verify zero NaN/Inf anywhere in reconstructed tensor:
    for pair in recon_fp16.chunks_exact(2) {
        let v = f16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
        assert!(v.is_finite());
    }
}
