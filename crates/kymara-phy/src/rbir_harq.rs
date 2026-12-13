//! LUT-accelerated RBIR (Received Bit Mutual Information Rate) soft-LLR effective SINR estimator,
//! 16-process 5G NR HARQ-IR soft-combiner with pilotless ground-truth residual extraction,
//! and zero-allocation `ZevrikStateTable` telemetry bridge.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use zevrik_fabric::{
    tai_now_ns, SeqlockError, ZevrikLinkState, ZevrikStateTable, LINK_FLAG_HARQ_ACK,
    TTA_CLEAR_LOS_MS,
};

use crate::grid::{compute_nr_tbs_bytes, SampleDtype, F16};
use crate::slot::CompletedSlot;

/// 32,768-entry L2-cache-resident FP16 RBIR Mutual Information Lookup Table (`128 KiB`).
///
/// Indexed directly by `f16.to_bits() & 0x7FFF` (magnitude bits `0..32768`), mapping any IEEE 754
/// `F16` LLR $\Lambda$ in $O(1)$ without float conversions or `exp`/`log2` calls to:
/// $$I(|\Lambda|) = 1 - \log_2\bigl(1 + e^{-|\Lambda|}\bigr) \in [0, 1]$$
static FP16_RBIR_LUT: OnceLock<Box<[f32; 32_768]>> = OnceLock::new();

/// Warms the 128 KiB FP16 RBIR LUT once at startup so the real-time hot path performs `0` allocations.
pub fn warmup_rbir_lut() -> &'static [f32; 32_768] {
    FP16_RBIR_LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 32_768];
        for (mag_bits, slot) in table.iter_mut().enumerate() {
            let x = F16::from_bits(mag_bits as u16).to_f32();
            *slot = if !x.is_finite() {
                // +Inf -> 1.0 bit mutual information; NaN -> 0.0 safe fallback.
                if x.is_nan() {
                    0.0
                } else {
                    1.0
                }
            } else if x >= 18.0 {
                1.0
            } else {
                (1.0 - (1.0 + (-x).exp()).log2()).clamp(0.0, 1.0)
            };
        }
        table
            .into_boxed_slice()
            .try_into()
            .expect("exact 32,768 LUT length")
    })
}

/// Summary telemetry computed from a slot's demapped soft LLRs in `< 2 µs`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RbirTelemetry {
    /// Average per-bit mutual information $\bar{I}_{\text{RBIR}} \in [0.0, 1.0]$.
    pub mean_mi: f32,
    /// Post-equalization AWGN-equivalent effective SINR in `dB`.
    pub rbir_sinr_db: f32,
    /// Post-equalization effective SINR quantized to `0.01 dB` (`i16`) for `ZevrikLinkState`.
    pub rbir_sinr_centidb: i16,
    /// Estimated coded slot BLER surrogate in Q16 fixed-point (`0..=65535`).
    pub predicted_bler_q16: u16,
}

/// Computes RBIR mutual information and effective SINR over `F16` soft LLRs using 4-way unrolled
/// direct 15-bit sign-masked LUT indexing (`0` allocations, `0` transcendental calls per bit).
#[inline]
pub fn estimate_rbir_f16(llrs: &[F16], bits_per_symbol: usize) -> RbirTelemetry {
    if llrs.is_empty() {
        return RbirTelemetry::default();
    }
    let lut = warmup_rbir_lut();

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let chunks = llrs.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        acc0 += lut[(c[0].to_bits() & 0x7FFF) as usize];
        acc1 += lut[(c[1].to_bits() & 0x7FFF) as usize];
        acc2 += lut[(c[2].to_bits() & 0x7FFF) as usize];
        acc3 += lut[(c[3].to_bits() & 0x7FFF) as usize];
    }
    let mut rem_sum = 0.0f32;
    for r in rem {
        rem_sum += lut[(r.to_bits() & 0x7FFF) as usize];
    }

    let mean_mi = ((acc0 + acc1) + (acc2 + acc3) + rem_sum) / (llrs.len() as f32);
    finalize_rbir_metrics(mean_mi, bits_per_symbol)
}

/// Computes RBIR mutual information and effective SINR over `f32` soft LLRs via `F16` LUT projection.
#[inline]
pub fn estimate_rbir_f32(llrs: &[f32], bits_per_symbol: usize) -> RbirTelemetry {
    if llrs.is_empty() {
        return RbirTelemetry::default();
    }
    let lut = warmup_rbir_lut();
    let mut sum = 0.0f32;
    for &x in llrs {
        let h = F16::from_f32(x.abs());
        sum += lut[(h.to_bits() & 0x7FFF) as usize];
    }
    let mean_mi = sum / (llrs.len() as f32);
    finalize_rbir_metrics(mean_mi, bits_per_symbol)
}

#[inline]
fn finalize_rbir_metrics(mean_mi_raw: f32, bits_per_symbol: usize) -> RbirTelemetry {
    let mean_mi = mean_mi_raw.clamp(0.0, 0.999_5);
    let spectral_mi = (bits_per_symbol.max(1) as f32) * mean_mi;
    // Inverse capacity mapping: `C = M * I_RBIR ≈ log2(1 + SNR_lin) => SNR_lin = 2^(M * I) - 1`.
    let snr_lin = (spectral_mi.exp2() - 1.0).max(1e-3);
    let rbir_sinr_db = (10.0 * snr_lin.log10()).clamp(-15.0, 40.0);
    let centi = (rbir_sinr_db * 100.0).round() as i32;
    let rbir_sinr_centidb = centi.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;

    // Smooth monotonic RBIR-to-coded-BLER waterfall around Rate-1/2 LDPC threshold (`I_thresh ≈ 0.54`).
    let margin = (mean_mi - 0.54) * 14.0;
    let bler = 1.0 / (1.0 + margin.exp());
    let predicted_bler_q16 = (bler * 65_535.0).round().clamp(0.0, 65_535.0) as u16;

    RbirTelemetry {
        mean_mi,
        rbir_sinr_db,
        rbir_sinr_centidb,
        predicted_bler_q16,
    }
}

/// Evaluates RBIR telemetry on a [`CompletedSlot`] regardless of `F16` or `F32` pool dtype (`0` allocs).
#[inline]
pub fn evaluate_completed_slot_rbir(slot: &CompletedSlot<'_>) -> RbirTelemetry {
    let m = slot.shape().bits_per_symbol;
    match slot.dtype() {
        SampleDtype::F16 => estimate_rbir_f16(slot.as_llr_f16_slice(), m),
        SampleDtype::F32 => estimate_rbir_f32(slot.as_llr_slice(), m),
    }
}

/// Number of standard 3GPP 5G/6G NR parallel HARQ processes per UE.
pub const MAX_HARQ_PROCESSES: usize = 16;

/// Result of combining a HARQ transmission/retransmission inside [`HarqProcessBank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarqCombineReport {
    pub harq_pid: u8,
    pub transmission_count: u8,
    pub post_combine_rbir: RbirTelemetry,
    /// Number of hard-bit sign flips recovered relative to initial RV=0 transmission
    /// (pilotless HARQ ground-truth bit residual per ETH Zurich & NVIDIA `arXiv:2603.09644`).
    pub corrected_initial_bit_errors: u32,
}

struct HarqSlotEntry {
    initial_signs_packed: Box<[u64]>,
    accum_llrs_f32: Box<[f32]>,
    tx_count: u8,
}

/// Pre-allocated 16-process 5G NR HARQ soft-LLR Chase/IR combiner and pilotless bit-residual extractor.
pub struct HarqProcessBank {
    processes: Box<[HarqSlotEntry]>,
    llr_len: usize,
    bits_per_symbol: usize,
}

impl HarqProcessBank {
    /// Pre-allocates 16 HARQ process buffers sized to `llr_len` soft bits once at startup.
    pub fn new(llr_len: usize, bits_per_symbol: usize) -> Self {
        let sign_words = llr_len.div_ceil(64).max(1);
        let mut processes = Vec::with_capacity(MAX_HARQ_PROCESSES);
        for _ in 0..MAX_HARQ_PROCESSES {
            processes.push(HarqSlotEntry {
                initial_signs_packed: vec![0u64; sign_words].into_boxed_slice(),
                accum_llrs_f32: vec![0.0f32; llr_len].into_boxed_slice(),
                tx_count: 0,
            });
        }
        Self {
            processes: processes.into_boxed_slice(),
            llr_len,
            bits_per_symbol,
        }
    }

    /// Processes a new transmission (`is_new_data = true`) or soft-combines a HARQ retransmission
    /// (`is_new_data = false`), extracting pilotless ground-truth bit error counts (`0` allocations).
    pub fn update_from_f16(
        &mut self,
        harq_pid: u8,
        is_new_data: bool,
        rx_llrs: &[F16],
    ) -> HarqCombineReport {
        let pid = (harq_pid as usize) & (MAX_HARQ_PROCESSES - 1);
        let entry = &mut self.processes[pid];
        let n = self.llr_len.min(rx_llrs.len());

        if is_new_data || entry.tx_count == 0 {
            entry.initial_signs_packed.fill(0);
            for (i, &h) in rx_llrs.iter().take(n).enumerate() {
                let val = h.to_f32().clamp(-32.0, 32.0);
                entry.accum_llrs_f32[i] = val;
                if val < 0.0 {
                    entry.initial_signs_packed[i >> 6] |= 1u64 << (i & 63);
                }
            }
            entry.tx_count = 1;
            let post_combine_rbir =
                estimate_rbir_f32(&entry.accum_llrs_f32[..n], self.bits_per_symbol);
            return HarqCombineReport {
                harq_pid: pid as u8,
                transmission_count: 1,
                post_combine_rbir,
                corrected_initial_bit_errors: 0,
            };
        }

        entry.tx_count = entry.tx_count.saturating_add(1);
        let mut corrected: u32 = 0;
        for (i, &h) in rx_llrs.iter().take(n).enumerate() {
            let combined = (entry.accum_llrs_f32[i] + h.to_f32()).clamp(-32.0, 32.0);
            entry.accum_llrs_f32[i] = combined;
            let init_neg = ((entry.initial_signs_packed[i >> 6] >> (i & 63)) & 1) != 0;
            let comb_neg = combined < 0.0;
            if init_neg != comb_neg {
                corrected += 1;
            }
        }

        let post_combine_rbir = estimate_rbir_f32(&entry.accum_llrs_f32[..n], self.bits_per_symbol);
        HarqCombineReport {
            harq_pid: pid as u8,
            transmission_count: entry.tx_count,
            post_combine_rbir,
            corrected_initial_bit_errors: corrected,
        }
    }
}

/// Atomically publishes a retired [`CompletedSlot`]'s RBIR SINR, BLER estimate, active engine
/// profile, and next-slot 3GPP `TBS` into [`ZevrikStateTable`] (`0` heap allocations, preserves `Kovara` 3D track).
#[inline]
pub fn publish_completed_slot_to_zevrik(
    slot: &CompletedSlot<'_>,
    session_id: u64,
    harq_ack: bool,
    table: &ZevrikStateTable,
) -> Result<(RbirTelemetry, u64), SeqlockError> {
    let rbir = evaluate_completed_slot_rbir(slot);
    let n_prb = slot.shape().num_prbs();
    let now_ns = tai_now_ns();

    let (_, gen) = table.upsert_with(session_id, |prev| {
        let mut st = prev.unwrap_or(ZevrikLinkState {
            session_id,
            tta_blockage_ms: TTA_CLEAR_LOS_MS,
            active_mcs: 12,
            ..ZevrikLinkState::default()
        });
        st.slot_id = slot.seq();
        st.rbir_sinr_centidb = rbir.rbir_sinr_centidb;
        st.sinr_ewma_centidb = if prev.is_some() {
            ((i32::from(st.sinr_ewma_centidb) * 7 + i32::from(rbir.rbir_sinr_centidb)) / 8) as i16
        } else {
            rbir.rbir_sinr_centidb
        };
        st.bler_ewma_q16 = if prev.is_some() {
            ((u32::from(st.bler_ewma_q16) * 7 + u32::from(rbir.predicted_bler_q16)) / 8) as u16
        } else {
            rbir.predicted_bler_q16
        };
        st.engine_profile = slot.profile_id();
        if harq_ack {
            st.harq_rv_ack |= 0x80;
            st.flags |= LINK_FLAG_HARQ_ACK;
        } else {
            st.harq_rv_ack &= !0x80;
            st.flags &= !LINK_FLAG_HARQ_ACK;
        }
        // Compute physically grounded 3GPP next-slot Transport Block Size for `Oktara`!
        st.next_tbs_bytes = compute_nr_tbs_bytes(st.active_mcs, n_prb, 144, 1);
        st.tai_timestamp_ns = now_ns;
        st
    })?;

    Ok((rbir, gen))
}
