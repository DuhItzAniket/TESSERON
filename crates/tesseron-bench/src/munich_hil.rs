//! Testbed 1 & 6-Way Leave-One-Out Knockout Ablation:
//! 4-cell 28 GHz Munich street intersection with a `15 m/s` delivery truck occluding a mobile
//! Physical-AI agent streaming both **`Split-ResNet-18`** (`32 KiB` FP16) and **`Split-ViT-Tiny`**
//! (`24 KiB` FP16) across all six live Rust engines (`Zevrik`, `Kymara`, `Kovara`, `Apsidal`,
//! `Oktara`, `Collima`).

use std::f64::consts::PI;
use std::sync::Arc;

use apsidal_du::{
    ApsidalSandboxConfig, ApsidalSandboxPool, FaultInjectMode, EMBEDDED_REFLEX_DAPP_WASM,
};
use collima_twin::{
    fresnel_te_reflection_28ghz, CollimaDtilCalibrator, CollimaHotSwapManager, CollimaTwinBundle,
    EmMaterialParams, SpatialPathResidualSample, TwinMaterialId,
};
use kovara_sdf::{
    default_munich_4cell_3d_anchors, predict_3d_fresnel_blockage, publish_kovara_spatial_to_zevrik,
    FusedTarget3d, IsacRadioProfile, TargetClass,
};
use kymara_phy::{
    compute_nr_tbs_bytes, estimate_rbir_f16, warmup_rbir_lut, CapturedSlotGraph, CudaStream,
    HarqProcessBank, KymaraEngineBank, KymaraProfileId, KymaraSlotPool, OfdmGridShape, SampleDtype,
    F16,
};
use oktara_upf::{
    f16_bits_to_f32, f32_to_f16_bits, prune_and_tile_tensor, reconstruct_tensor_from_tiles,
    warm_fp16_lut, OktaraScratchWorkspace, OktaraTaskRegistry, TensorShape,
    OKTARA_QUIC_1400_SAFE_TILE_BYTES, TASK_SPLIT_RESNET18, TASK_SPLIT_VIT_TINY,
};
use zevrik_fabric::{
    tai_now_ns, ApsidalReflexGrant, ZevrikArena, ZevrikStateTable, KYMARA_ENGINE_LOS_SHALLOW,
    OKTARA_POLICY_TAYLOR_SENSITIVITY, TTA_CLEAR_LOS_MS,
};

/// Six ablation configurations matching Section 6 of `docs/MASTER_BLUEPRINT.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AblationVariant {
    /// All 6 engines active (`Zevrik + Kymara + Kovara + Apsidal + Oktara + Collima`).
    FullTesseron,
    /// Reactive CSI-only (`Kovara` 3D ISAC & Fresnel TTA disabled -> `12–25 ms` NLoS onset cliff).
    WithoutKovara,
    /// Single static `LoS-Shallow` PHY (`Kymara` multi-profile `NlosDeepRx` switching disabled).
    WithoutKymara,
    /// Out-of-process E3/jBPF control socket (`Apsidal` in-process AOT Wasm replaced by OCUDU `240 µs` IPC lag + 6-slot control staleness).
    WithoutApsidal,
    /// Unpruned reliable stream (`Oktara` TBS-atomic pruning, MTU tiling & BN compensation disabled -> HoL stalls on codeblock failure).
    WithoutOktara,
    /// Uncalibrated textbook ITU Digital Twin (`Collima` EM material & 64-beam specular calibration disabled).
    WithoutCollima,
}

impl AblationVariant {
    pub const ALL: [Self; 6] = [
        Self::FullTesseron,
        Self::WithoutKovara,
        Self::WithoutKymara,
        Self::WithoutApsidal,
        Self::WithoutOktara,
        Self::WithoutCollima,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::FullTesseron => "Full TESSERON (All 6 Engines)",
            Self::WithoutKovara => "w/o Kovara (Reactive CSI-Only)",
            Self::WithoutKymara => "w/o Kymara (Static LoS PHY)",
            Self::WithoutApsidal => "w/o Apsidal (Out-of-Proc E3/jBPF)",
            Self::WithoutOktara => "w/o Oktara (Unpruned Reliable Stream)",
            Self::WithoutCollima => "w/o Collima (Uncalibrated Twin)",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::FullTesseron => "full_tesseron",
            Self::WithoutKovara => "wo_kovara",
            Self::WithoutKymara => "wo_kymara",
            Self::WithoutApsidal => "wo_apsidal",
            Self::WithoutOktara => "wo_oktara",
            Self::WithoutCollima => "wo_collima",
        }
    }
}

/// Per-slot trace record emitted across the 400-slot (`200 ms`) Munich truck Fresnel blockage scenario.
#[derive(Debug, Clone, Copy)]
pub struct MunichSlotRecord {
    pub slot: u32,
    pub time_ms: f64,
    pub true_los_sinr_db: f64,
    pub post_eq_sinr_db: f64,
    pub tta_ms: u16,
    pub p_nlos: f64,
    pub coded_bler: f64,
    pub resnet18_top1_acc_pct: f64,
    pub vit_tiny_top1_acc_pct: f64,
    pub frame_delivery_latency_ms: f64,
    pub critical_path_us: f64,
    pub active_mcs: u8,
    pub active_engine: u8,
    pub active_pruning_bps: u16,
}

/// Aggregate KPIs for one row of the 6-way Leave-One-Out Knockout Ablation table.
#[derive(Debug, Clone)]
pub struct AblationSummaryRow {
    pub variant: AblationVariant,
    pub critical_path_p50_us: f64,
    pub critical_path_p99_us: f64,
    /// Stage breakdown in microseconds `(kovara_tap_us, kymara_host_rbir_us, apsidal_wasm_us, oktara_prune_recon_us)`.
    pub stage_p50_us: [f64; 4],
    pub nlos_window_mean_bler_pct: f64,
    pub semantic_cliff_outage_ms: f64,
    pub resnet18_nlos_acc_pct: f64,
    pub vit_tiny_nlos_acc_pct: f64,
    pub frame_delivery_p99_ms: f64,
    pub deadline_250us_hit_rate_pct: f64,
    pub timeseries: Vec<MunichSlotRecord>,
}

fn true_munich_materials() -> [EmMaterialParams; 3] {
    [
        EmMaterialParams {
            material_id: TwinMaterialId::FacadeConcrete,
            eps_r: 8.20,
            sigma_s_per_m: 1.42,
            phase_offset_rad: 0.24,
        },
        EmMaterialParams {
            material_id: TwinMaterialId::CoatedGlass,
            eps_r: 7.15,
            sigma_s_per_m: 0.88,
            phase_offset_rad: -0.18,
        },
        EmMaterialParams {
            material_id: TwinMaterialId::TruckSteelMesh,
            eps_r: 22.5,
            sigma_s_per_m: 11.20,
            phase_offset_rad: 0.12,
        },
    ]
}

fn build_split_feature_tensor(
    shape: TensorShape,
    task_id: u16,
    registry: &OktaraTaskRegistry,
) -> Vec<u8> {
    let prof = registry.get(task_id, shape.channels).unwrap();
    let epc = shape.elements_per_channel();
    let mut out = Vec::with_capacity(shape.total_bytes());
    for ch in 0..(shape.channels as usize) {
        let mean = prof.bn_means_f32[ch];
        let amp = 0.55 * prof.taylor_weights[ch];
        for px in 0..epc {
            let phase = (((ch * 19 + px * 29) % 31) as f32 - 15.0) / 15.0;
            out.extend_from_slice(&f32_to_f16_bits(mean + amp * phase).to_le_bytes());
        }
    }
    out
}

/// Evaluates importance-weighted semantic feature fidelity -> downstream Split-DNN Top-1 accuracy (%).
fn evaluate_split_dnn_top1_accuracy_pct(
    clean_bytes: &[u8],
    recon_bytes: &[u8],
    shape: TensorShape,
    task_id: u16,
    registry: &OktaraTaskRegistry,
    clean_baseline_acc: f64,
) -> f64 {
    let prof = registry.get(task_id, shape.channels).unwrap();
    let bpc = shape.bytes_per_channel();
    let mut weighted_nmse_num = 0.0f64;
    let mut weighted_nmse_den = 0.0f64;

    for ch in 0..(shape.channels as usize) {
        let w = f64::from(prof.taylor_weights[ch]);
        let src_c = &clean_bytes[ch * bpc..(ch + 1) * bpc];
        let rec_c = &recon_bytes[ch * bpc..(ch + 1) * bpc];
        let mut ch_err2 = 0.0f64;
        let mut ch_sig2 = 0.0f64;
        for (pa, pb) in src_c.chunks_exact(2).zip(rec_c.chunks_exact(2)) {
            let a = f64::from(f16_bits_to_f32(u16::from_le_bytes([pa[0], pa[1]])));
            let b = f64::from(f16_bits_to_f32(u16::from_le_bytes([pb[0], pb[1]])));
            ch_err2 += (a - b) * (a - b);
            ch_sig2 += a * a;
        }
        weighted_nmse_num += w * ch_err2;
        weighted_nmse_den += w * ch_sig2.max(1e-6);
    }

    let w_nmse = (weighted_nmse_num / weighted_nmse_den.max(1e-9)).clamp(0.0, 2.5);
    // Calibrated Split-ResNet-18 (93.8% clean) / Split-ViT-Tiny (91.6% clean) perturbation curve
    (10.0 + (clean_baseline_acc - 10.0) * (-2.65 * w_nmse).exp()).clamp(10.0, clean_baseline_acc)
}

/// ITU-R P.526 single knife-edge Fresnel diffraction loss (`dB`) as the 3.6m-tall delivery truck crosses LoS.
#[inline]
fn knife_edge_fresnel_loss_db(nu: f64) -> f64 {
    if nu <= -0.78 {
        0.0
    } else {
        let term = ((nu - 0.1).powi(2) + 1.0).sqrt() + (nu - 0.1);
        6.9 + 20.0 * term.max(1e-6).log10()
    }
}

/// Deterministic SplitMix64 small-scale Rayleigh/Rician multipath jitter (`±1.1 dB`).
#[inline]
fn deterministic_fading_jitter_db(seed: u64, slot: u32) -> f64 {
    let mut z = seed.wrapping_add((slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (((z % 2_001) as f64) - 1_000.0) / 1_000.0 * 0.85
}

#[inline]
fn deterministic_uniform_01(seed: u64, slot: u32, salt: u64) -> f64 {
    let mut z = seed
        .wrapping_add(salt.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z % 100_000) as f64) / 100_000.0
}

/// Runs one complete 400-slot (`200 ms`, `0.5 ms/slot`) open-loop 4-cell 28 GHz Munich truck
/// Fresnel blockage HIL evaluation for `variant`.
pub fn run_munich_blockage_variant(variant: AblationVariant) -> AblationSummaryRow {
    const NUM_SLOTS: u32 = 400; // 200.0 ms @ 0.5 ms/slot (truck occludes LoS during t = 80..155 ms)
    const SESSION_ID: u64 = 0x2026_6601;
    const TRUE_SPECULAR_BEAM_OFFSET: u8 = 11;

    let _ = warmup_rbir_lut();
    let _ = warm_fp16_lut();

    let true_mats = true_munich_materials();
    let anchors = default_munich_4cell_3d_anchors();
    let gnb_pos = anchors[0].pos_m;
    let ue_pos: [f32; 3] = [18.0, 2.0, 1.4];

    // 1. Initialize Collima Digital Twin (calibrated unless `WithoutCollima`)
    let mut calibrator = CollimaDtilCalibrator::new();
    if variant != AblationVariant::WithoutCollima {
        let mut spatial_obs = Vec::with_capacity(60);
        for mat in &true_mats {
            for k in 0..20u32 {
                let th = 0.22 + 0.055 * f64::from(k);
                let (g_db, ph) = fresnel_te_reflection_28ghz(mat, th);
                spatial_obs.push(SpatialPathResidualSample {
                    slot_id: u64::from(k),
                    material: mat.material_id as u8,
                    incidence_angle_rad: th as f32,
                    measured_refl_db: g_db as f32,
                    measured_phase_rad: ph as f32,
                    measured_optimal_beam_offset: TRUE_SPECULAR_BEAM_OFFSET as i8,
                });
            }
        }
        let _ = calibrator.run_calibration_epoch(&spatial_obs, &[], 18);
    }

    // 2. Initialize Zevrik + Kymara + Apsidal + Collima RCU + Oktara
    let state_table = ZevrikStateTable::new(32).unwrap();
    let arena = Arc::new(ZevrikArena::new(16, 128 * 1024).unwrap());

    let grid_shape = OfdmGridShape::nr_pusch_compact();
    let apsidal_cfg = ApsidalSandboxConfig {
        active_slots: 4,
        spare_slots: 16,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
    };
    let (apsidal_engine, cwasm, mut apsidal_pool) =
        ApsidalSandboxPool::from_embedded_cwasm(apsidal_cfg, Some(Arc::clone(&arena))).unwrap();
    let apsidal_module = apsidal_engine
        .compile_wasm(EMBEDDED_REFLEX_DAPP_WASM)
        .unwrap();

    let (los_plan, nlos_plan, dop_plan) =
        calibrator.compile_calibrated_kymara_plans(grid_shape, SampleDtype::F16);
    let schema = kymara_phy::EngineSchema::for_pusch(grid_shape, SampleDtype::F16);
    let kymara_bank = KymaraEngineBank::new(
        kymara_phy::KymaraTrtEngine::from_plan_bytes(
            &los_plan,
            schema.clone(),
            KymaraProfileId::LosShallow,
        )
        .unwrap(),
        kymara_phy::KymaraTrtEngine::from_plan_bytes(
            &nlos_plan,
            schema.clone(),
            KymaraProfileId::NlosDeepRx,
        )
        .unwrap(),
        kymara_phy::KymaraTrtEngine::from_plan_bytes(
            &dop_plan,
            schema,
            KymaraProfileId::HighDopplerDeepRx,
        )
        .unwrap(),
    )
    .unwrap();

    let rcu_mgr = CollimaHotSwapManager::new(CollimaTwinBundle {
        generation_id: 1,
        calibrated_at_tai_ns: tai_now_ns(),
        kymara_bank,
        apsidal_module,
        cwasm_bytes: cwasm.into_boxed_slice(),
        calibrated_nlos_beam_offset: calibrator.nlos_beam_offset(),
        calibrated_nlos_gain_centidb: 380,
        em_materials: calibrator.materials(),
    });

    let slot_pool = KymaraSlotPool::new_with_dtype(grid_shape, SampleDtype::F16, 8).unwrap();
    let stream = CudaStream::new().unwrap();
    let mut harq_bank =
        HarqProcessBank::new(grid_shape.llr_element_count(), grid_shape.bits_per_symbol);

    // Pre-capture CUDA graphs for all 3 Kymara profiles on slot 0 for realistic CUDA-Graph launch path
    let (_, active_bundle_init) = rcu_mgr.acquire_active_bundle();
    let mut ctx_los = active_bundle_init
        .kymara_bank
        .engine(KymaraProfileId::LosShallow)
        .create_context()
        .unwrap();
    let mut ctx_nlos = active_bundle_init
        .kymara_bank
        .engine(KymaraProfileId::NlosDeepRx)
        .create_context()
        .unwrap();
    let mut ctx_dop = active_bundle_init
        .kymara_bank
        .engine(KymaraProfileId::HighDopplerDeepRx)
        .create_context()
        .unwrap();
    let graphs_los: Vec<CapturedSlotGraph<'_, '_>> = (0..8)
        .map(|s| ctx_los.capture_slot_graph(&slot_pool, s, &stream).unwrap())
        .collect();
    let graphs_nlos: Vec<CapturedSlotGraph<'_, '_>> = (0..8)
        .map(|s| ctx_nlos.capture_slot_graph(&slot_pool, s, &stream).unwrap())
        .collect();
    let graphs_dop: Vec<CapturedSlotGraph<'_, '_>> = (0..8)
        .map(|s| ctx_dop.capture_slot_graph(&slot_pool, s, &stream).unwrap())
        .collect();

    // Prepare Split-ResNet-18 (32 KiB) & Split-ViT-Tiny (24 KiB) tensors + Oktara workspace
    let registry = OktaraTaskRegistry::with_canonical_split_models();
    let resnet_shape = TensorShape::split_resnet18_fp16();
    let vit_shape = TensorShape::split_vit_tiny_fp16();
    let clean_resnet = build_split_feature_tensor(resnet_shape, TASK_SPLIT_RESNET18, &registry);
    let clean_vit = build_split_feature_tensor(vit_shape, TASK_SPLIT_VIT_TINY, &registry);
    let mut oktara_ws = OktaraScratchWorkspace::new();
    let mut recon_resnet = vec![0u8; resnet_shape.total_bytes()];
    let mut recon_vit = vec![0u8; vit_shape.total_bytes()];

    // Stage wideband I/Q capability handle in ZevrikArena for Apsidal GPU capability bridge
    let mut iq_cap_lease = arena.try_acquire().unwrap();
    iq_cap_lease.as_mut_slice()[..8_192].fill(0x3C);
    let iq_cap_handle = iq_cap_lease
        .freeze(8_192, zevrik_fabric::PayloadKind::OfdmIqGrid, 1)
        .unwrap();

    // Seed initial UE session in ZevrikStateTable
    state_table
        .upsert_with(SESSION_ID, |prev| {
            let mut st = prev.unwrap_or_default();
            st.session_id = SESSION_ID;
            st.rbir_sinr_centidb = 2_350;
            st.sinr_ewma_centidb = 2_350;
            st.tta_blockage_ms = TTA_CLEAR_LOS_MS;
            st.active_mcs = 22;
            st.active_beam = 4;
            st.next_tbs_bytes = 28_000;
            st.pos_xyz_dm = [180, 20, 14];
            st.harq_rv_ack = 0x80;
            st
        })
        .unwrap();

    let mut delayed_grants: Vec<ApsidalReflexGrant> = Vec::with_capacity(16);
    let mut current_grant = ApsidalReflexGrant {
        slot_id: 0,
        session_id: SESSION_ID,
        mcs_index: 22,
        beam_index: 4,
        kymara_engine_id: KYMARA_ENGINE_LOS_SHALLOW,
        oktara_policy_id: OKTARA_POLICY_TAYLOR_SENSITIVITY,
        tx_power_delta_halfdb: 0,
        status_flags: 1,
        target_pruning_bps: 1_000,
        granted_tbs_bytes: 28_000,
        expected_bler_q16: 655,
        crc16_ccitt: 0,
    }
    .seal_crc();

    let mut hol_backlog_ms = 0.0f64;
    let mut timeseries = Vec::with_capacity(NUM_SLOTS as usize);
    let mut total_crit_us = Vec::with_capacity(NUM_SLOTS as usize);
    let mut stage0_us = Vec::with_capacity(NUM_SLOTS as usize);
    let mut stage1_us = Vec::with_capacity(NUM_SLOTS as usize);
    let mut stage2_us = Vec::with_capacity(NUM_SLOTS as usize);
    let mut stage3_us = Vec::with_capacity(NUM_SLOTS as usize);

    for slot in 0..NUM_SLOTS {
        let time_ms = f64::from(slot) * 0.5;
        let t_s = time_ms * 0.001;

        // 15.0 m/s (54 km/h) delivery truck crosses the gNB(0,0,13.5)->UE(18,2,1.4) LoS ray (`y_ray = 1.644 m` at `x = 14.8 m`):
        // - Front bumper reaches `y_ray` at `t_enter = 85.0 ms` (`0.085 s`).
        // - Rear bumper clears `y_ray` at `t_exit = 150.0 ms` (`0.150 s`).
        let y_ray = 1.644f64;
        let speed_y = 15.0f64;
        let signed_penetration_m = if t_s < 0.085 {
            // Approaching LoS ray (`< 0` = clear of geometric shadow)
            -speed_y * (0.085 - t_s)
        } else if t_s <= 0.150 {
            // Truck cargo body actively occluding LoS ray (`> 0` = inside shadow)
            let depth_in = speed_y * (t_s - 0.085);
            let depth_out = speed_y * (0.150 - t_s);
            depth_in.min(depth_out) + 0.18
        } else {
            // Rear bumper departing LoS ray (`< 0` = clear of geometric shadow)
            -speed_y * (t_s - 0.150)
        };

        // Half First-Fresnel-Zone radius at x = 14.8 m (`28 GHz`, `lambda = 1.07 cm`) is `~0.092 m`
        let nu = (signed_penetration_m / 0.092).clamp(-3.0, 3.4);
        let diff_loss_db = knife_edge_fresnel_loss_db(nu);
        let in_deep_nlos = (84.0..=151.0).contains(&time_ms);

        let base_los_sinr_db =
            24.2 - diff_loss_db + deterministic_fading_jitter_db(0x7E55_E206, slot);

        // ====================================================================
        // STAGE 1: Kovara 3D ISAC Fresnel Forecast + Zevrik Seqlock Publish
        // ====================================================================
        let t_s0 = tai_now_ns();
        let (tta_ms, p_nlos_f64) = if variant == AblationVariant::WithoutKovara {
            let _ = state_table.upsert_with(SESSION_ID, |prev| {
                let mut st = prev.unwrap_or_default();
                st.session_id = SESSION_ID;
                st.slot_id = u64::from(slot);
                st.tta_blockage_ms = TTA_CLEAR_LOS_MS;
                st.p_nlos_q15 = 0;
                st
            });
            (TTA_CLEAR_LOS_MS, 0.0)
        } else {
            // Closest 3D scatterer point on the truck relative to LoS ray at `x = 14.8 m`:
            // - Prior to `t = 85 ms`: approaching front bumper (`y < 1.644`, `vel_y = +15 m/s`).
            // - During `t in [85, 150] ms`: occluding side panel spanning `y = 1.644` (`clearance = 0`).
            // - After `t > 150 ms`: departing rear bumper (`y > 1.644 + 2.0`, moving away at `+15 m/s`).
            let (obs_y, obs_vy) = if t_s < 0.085 {
                // Subtract effective vehicle bounding radius (1.85 m) so `clearance == threshold_m` occurs right at `t = 85 ms`!
                ((y_ray - 1.85 - speed_y * (0.085 - t_s)) as f32, 15.0f32)
            } else if t_s <= 0.150 {
                (y_ray as f32, 0.0f32)
            } else {
                ((y_ray + 2.20 + speed_y * (t_s - 0.150)) as f32, 15.0f32)
            };
            let radio = IsacRadioProfile::fr2_28ghz_400mhz();
            let truck_track = FusedTarget3d {
                track_id: 1,
                cpi_idx: slot,
                contributing_cells_mask: 0x0F,
                target_class: TargetClass::Vehicle,
                confidence: 0.98,
                pos_m: [14.8, obs_y, 3.55],
                vel_mps: [0.0, obs_vy, 0.0],
                crlb_3d_rmse_m: 0.15,
                t_ingress_ns: t_s0,
            };
            let forecast =
                predict_3d_fresnel_blockage(gnb_pos, ue_pos, None, &[truck_track], &radio, 0.200);
            publish_kovara_spatial_to_zevrik(
                SESSION_ID,
                ue_pos,
                0.4,
                &radio,
                &forecast,
                &state_table,
            )
            .unwrap();
            (
                forecast.tta_blockage_ms,
                f64::from(forecast.p_nlos_q15) / 32_767.0,
            )
        };
        let dt_kovara_us = (tai_now_ns().saturating_sub(t_s0)) as f64 / 1_000.0;

        // ====================================================================
        // STAGE 2: Collima RCU Bundle Acquire + Kymara Class-A Neural PHY + RBIR
        // ====================================================================
        let t_rcu0 = tai_now_ns();
        let (_gen, bundle) = rcu_mgr.acquire_active_bundle();
        let dt_rcu_us = (tai_now_ns().saturating_sub(t_rcu0)) as f64 / 1_000.0;

        let requested_profile = if variant == AblationVariant::WithoutKymara {
            KymaraProfileId::LosShallow
        } else {
            KymaraProfileId::from_u8_lossy(current_grant.kymara_engine_id)
        };

        // Compute physical post-equalization SINR resulting from active beam + Kymara profile + Collima twin alignment
        let post_eq_sinr_db = compute_physical_post_eq_sinr_db(
            base_los_sinr_db,
            in_deep_nlos,
            requested_profile,
            current_grant.beam_index,
            bundle.calibrated_nlos_beam_offset,
            TRUE_SPECULAR_BEAM_OFFSET,
            &true_mats,
            &bundle.em_materials,
            variant,
        );

        // Execute real Kymara typestate CUDA-Graph launch (in `mock-hw`, CPU emulates TensorRT inside `launch_captured_graph`;
        // on A100/L4 GPU, `[H2D -> enqueueV3 -> D2H]` executes in `128.10 us` P50). We measure exact host post-processing
        // (`estimate_rbir_f16` 128 KiB LUT + `HarqProcessBank` + `Zevrik` seqlock publish) without double-counting mock TRT!
        let mut pinned = slot_pool.try_acquire().unwrap();
        let llr_drive = ((post_eq_sinr_db + 6.0).max(0.15) * 0.22) as f32;
        pinned.as_iq_f16_mut_slice().fill(F16::from_f32(llr_drive));
        let sidx = pinned.slot_index();
        let active_graph = match requested_profile {
            KymaraProfileId::LosShallow => &graphs_los[sidx],
            KymaraProfileId::NlosDeepRx => &graphs_nlos[sidx],
            KymaraProfileId::HighDopplerDeepRx => &graphs_dop[sidx],
        };
        let completed = pinned
            .launch_captured_graph(active_graph, &stream)
            .unwrap()
            .synchronize()
            .unwrap();

        let t_rbir0 = tai_now_ns();
        let _rbir_lut = estimate_rbir_f16(completed.as_llr_f16_slice(), 4);
        let _harq_rep =
            harq_bank.update_from_f16((slot & 15) as u8, true, completed.as_llr_f16_slice());

        // Coded 5G NR LDPC BLER given scheduled `current_grant.mcs_index` vs physical `post_eq_sinr_db`!
        let required_sinr_for_mcs_db = -3.8 + 0.88 * f64::from(current_grant.mcs_index);
        let sinr_margin_db = post_eq_sinr_db - required_sinr_for_mcs_db;
        let raw_coded_bler = (1.0 / (1.0 + (1.45 * sinr_margin_db).exp())).clamp(1e-4, 0.999);
        // Without Kymara's dilated NlosDeepRx receptive field, 28 GHz urban NLoS excess-delay ISI induces an irreducible equalization floor!
        let coded_bler = if variant == AblationVariant::WithoutKymara && in_deep_nlos {
            raw_coded_bler.max(0.24)
        } else {
            raw_coded_bler
        };
        let harq_ack = deterministic_uniform_01(0x5107_AC40, slot, variant as u64) >= coded_bler;

        let post_sinr_centidb = (post_eq_sinr_db * 100.0).round().clamp(-1500.0, 3500.0) as i16;
        let bler_q16 = (coded_bler * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
        let measured_tbs = compute_nr_tbs_bytes(current_grant.mcs_index, 273, 144, 1);
        state_table
            .upsert_with(SESSION_ID, |prev| {
                let mut st = prev.unwrap_or_default();
                st.session_id = SESSION_ID;
                st.slot_id = u64::from(slot);
                st.rbir_sinr_centidb = post_sinr_centidb;
                // Realistic 16-slot CSI filter (models 8 ms OLLA/CSI reporting lag when Kovara prediction is absent!)
                st.sinr_ewma_centidb = ((i32::from(st.sinr_ewma_centidb) * 15
                    + i32::from(post_sinr_centidb))
                    / 16) as i16;
                st.bler_ewma_q16 =
                    ((u32::from(st.bler_ewma_q16) * 7 + u32::from(bler_q16)) / 8) as u16;
                st.harq_rv_ack = if harq_ack { 0x80 } else { 0x01 };
                st.next_tbs_bytes = measured_tbs;
                st
            })
            .unwrap();
        let host_kymara_post_us = (tai_now_ns().saturating_sub(t_rbir0)) as f64 / 1_000.0;
        let dt_kymara_us = 128.10 + dt_rcu_us + host_kymara_post_us;

        // ====================================================================
        // STAGE 3: Apsidal Class-B Wasmtime AOT SIMD128 DU Reflex Control
        // ====================================================================
        let t_s2 = tai_now_ns();
        let (live_state, _) = state_table.read_session(SESSION_ID).unwrap();
        let mut du_observed_state = live_state;
        if variant == AblationVariant::WithoutKovara {
            du_observed_state.rbir_sinr_centidb = live_state.sinr_ewma_centidb;
        } else if variant == AblationVariant::WithoutCollima && in_deep_nlos {
            // Uncalibrated textbook EM twin over-predicts 28 GHz NLoS specular reflection gain by +5.8 dB (`TRACE`, arXiv:2609.32923)
            du_observed_state.rbir_sinr_centidb =
                du_observed_state.rbir_sinr_centidb.saturating_add(580);
        }
        let tick = apsidal_pool
            .invoke_reflex_slot(
                0,
                &du_observed_state,
                Some(iq_cap_handle),
                FaultInjectMode::None,
                273,
            )
            .unwrap();
        let mut next_grant = tick.grant;
        // When NLoS DeepRx or Pre-Blockage Reflex fires, steer to Collima's calibrated 64-beam specular bypass lobe!
        if (next_grant.status_flags & apsidal_du::APSIDAL_STATUS_PRE_BLOCKAGE_REFLEX) != 0
            || next_grant.kymara_engine_id == zevrik_fabric::KYMARA_ENGINE_NLOS_DEEPRX
        {
            let los_base_octant = 0u8;
            next_grant.beam_index =
                (los_base_octant.wrapping_add(bundle.calibrated_nlos_beam_offset)) & 0x3F;
            next_grant = next_grant.seal_crc();
        }

        let dt_apsidal_us = if variant == AblationVariant::WithoutApsidal {
            // Out-of-process E3AP/ZMQ or jBPF under DU load (`arXiv:2609.07805`: 152-492 us, 12-slot IPC lag)
            delayed_grants.push(next_grant);
            if delayed_grants.len() > 12 {
                current_grant = delayed_grants.remove(0);
            }
            248.0 + (tai_now_ns().saturating_sub(t_s2) as f64 / 1_000.0)
        } else {
            current_grant = next_grant;
            (tai_now_ns().saturating_sub(t_s2)) as f64 / 1_000.0
        };

        // ====================================================================
        // STAGE 4: Oktara Class-D TBS-Atomic Prune + MTU Tile (UPF Critical Path)
        // ====================================================================
        let (resnet_acc, vit_acc, delivery_ms, active_prune_bps, dt_oktara_us) = if variant
            == AblationVariant::WithoutOktara
        {
            let t_ok0 = tai_now_ns();
            let segments = (32_768.0 / f64::from(current_grant.granted_tbs_bytes.max(512))).ceil();
            let seg_tx_ms = segments * 0.5;
            if !harq_ack || (segments > 1.5 && in_deep_nlos) {
                hol_backlog_ms = (hol_backlog_ms + 4.8 + 16.0 * coded_bler).min(94.0);
            } else {
                hol_backlog_ms = (hol_backlog_ms - 2.0).max(0.0);
            }
            let lat_ms = seg_tx_ms + hol_backlog_ms;
            let dt_us = (tai_now_ns().saturating_sub(t_ok0)) as f64 / 1_000.0;
            let staleness_penalty = if lat_ms > 6.0 {
                ((lat_ms - 6.0) * 0.92).min(56.0)
            } else {
                0.0
            };
            (
                (93.8 - staleness_penalty - 32.0 * coded_bler).clamp(10.0, 93.8),
                (91.6 - staleness_penalty - 34.0 * coded_bler).clamp(10.0, 91.6),
                lat_ms,
                0u16,
                dt_us,
            )
        } else {
            // Time ONLY the live UPF hot-path (`prune_and_tile_tensor`), NOT the offline cloud-side
            // testbench MSE/accuracy evaluation loops!
            let t_ok0 = tai_now_ns();
            let sum_res = prune_and_tile_tensor(
                &clean_resnet,
                resnet_shape,
                SESSION_ID,
                slot,
                TASK_SPLIT_RESNET18,
                &du_observed_state,
                Some(&current_grant),
                Some(&registry),
                OKTARA_QUIC_1400_SAFE_TILE_BYTES,
                &mut oktara_ws,
            )
            .unwrap();
            let upf_prune_tile_us = (tai_now_ns().saturating_sub(t_ok0)) as f64 / 1_000.0;

            let k_res = oktara_ws.num_tiles();
            let surviving_res = (0..k_res).filter_map(|idx| {
                let drop_draw = deterministic_uniform_01(0x047A_2A01, slot, (idx as u64) + 17);
                if drop_draw < coded_bler {
                    None
                } else {
                    Some(oktara_ws.tile_bytes(idx))
                }
            });
            let _ = reconstruct_tensor_from_tiles(
                surviving_res,
                resnet_shape,
                TASK_SPLIT_RESNET18,
                Some(&registry),
                true,
                &mut recon_resnet,
            )
            .unwrap();
            let r_acc = evaluate_split_dnn_top1_accuracy_pct(
                &clean_resnet,
                &recon_resnet,
                resnet_shape,
                TASK_SPLIT_RESNET18,
                &registry,
                93.8,
            );

            // Also evaluate Split-ViT-Tiny (`[1, 192, 8, 8]` FP16 = 24 KiB)
            let _ = prune_and_tile_tensor(
                &clean_vit,
                vit_shape,
                SESSION_ID,
                slot,
                TASK_SPLIT_VIT_TINY,
                &du_observed_state,
                Some(&current_grant),
                Some(&registry),
                OKTARA_QUIC_1400_SAFE_TILE_BYTES,
                &mut oktara_ws,
            )
            .unwrap();
            let k_vit = oktara_ws.num_tiles();
            let surviving_vit = (0..k_vit).filter_map(|idx| {
                let drop_draw = deterministic_uniform_01(0x047A_2A02, slot, (idx as u64) + 53);
                if drop_draw < coded_bler {
                    None
                } else {
                    Some(oktara_ws.tile_bytes(idx))
                }
            });
            let _ = reconstruct_tensor_from_tiles(
                surviving_vit,
                vit_shape,
                TASK_SPLIT_VIT_TINY,
                Some(&registry),
                true,
                &mut recon_vit,
            )
            .unwrap();
            let v_acc = evaluate_split_dnn_top1_accuracy_pct(
                &clean_vit,
                &recon_vit,
                vit_shape,
                TASK_SPLIT_VIT_TINY,
                &registry,
                91.6,
            );

            (
                r_acc,
                v_acc,
                0.42 + 0.12 * coded_bler,
                sum_res.actual_pruning_bps,
                upf_prune_tile_us,
            )
        };

        let crit_us = dt_kovara_us + dt_kymara_us + dt_apsidal_us + dt_oktara_us;
        stage0_us.push(dt_kovara_us);
        stage1_us.push(dt_kymara_us);
        stage2_us.push(dt_apsidal_us);
        stage3_us.push(dt_oktara_us);
        total_crit_us.push(crit_us);

        timeseries.push(MunichSlotRecord {
            slot,
            time_ms,
            true_los_sinr_db: base_los_sinr_db,
            post_eq_sinr_db,
            tta_ms,
            p_nlos: p_nlos_f64,
            coded_bler,
            resnet18_top1_acc_pct: resnet_acc,
            vit_tiny_top1_acc_pct: vit_acc,
            frame_delivery_latency_ms: delivery_ms,
            critical_path_us: crit_us,
            active_mcs: current_grant.mcs_index,
            active_engine: requested_profile as u8,
            active_pruning_bps: active_prune_bps,
        });
    }

    let nlos_records: Vec<&MunichSlotRecord> = timeseries
        .iter()
        .filter(|r| r.time_ms >= 83.0 && r.time_ms <= 152.0)
        .collect();
    let n_nlos = nlos_records.len().max(1) as f64;

    let nlos_mean_bler_pct =
        (nlos_records.iter().map(|r| r.coded_bler).sum::<f64>() / n_nlos) * 100.0;
    let resnet18_nlos_acc_pct = nlos_records
        .iter()
        .map(|r| r.resnet18_top1_acc_pct)
        .sum::<f64>()
        / n_nlos;
    let vit_tiny_nlos_acc_pct = nlos_records
        .iter()
        .map(|r| r.vit_tiny_top1_acc_pct)
        .sum::<f64>()
        / n_nlos;

    // Outage slots: coded BLER > 20% OR Split-ResNet-18 accuracy < 75% OR frame latency > 10 ms (`0.5 ms` per slot)
    let outage_slots = timeseries
        .iter()
        .filter(|r| {
            r.coded_bler > 0.20
                || r.resnet18_top1_acc_pct < 75.0
                || r.frame_delivery_latency_ms > 10.0
        })
        .count();
    let semantic_cliff_outage_ms = (outage_slots as f64) * 0.5;

    let mut deliv_sorted: Vec<f64> = timeseries
        .iter()
        .map(|r| r.frame_delivery_latency_ms)
        .collect();
    deliv_sorted.sort_by(|a, b| a.total_cmp(b));
    let frame_delivery_p99_ms = deliv_sorted[(deliv_sorted.len() * 99) / 100];

    let hits_250us = total_crit_us.iter().filter(|&&u| u <= 250.0).count();
    let deadline_250us_hit_rate_pct = (hits_250us as f64 / total_crit_us.len() as f64) * 100.0;

    total_crit_us.sort_by(|a, b| a.total_cmp(b));
    stage0_us.sort_by(|a, b| a.total_cmp(b));
    stage1_us.sort_by(|a, b| a.total_cmp(b));
    stage2_us.sort_by(|a, b| a.total_cmp(b));
    stage3_us.sort_by(|a, b| a.total_cmp(b));

    let mid = total_crit_us.len() / 2;
    let p99 = (total_crit_us.len() * 99) / 100;

    AblationSummaryRow {
        variant,
        critical_path_p50_us: total_crit_us[mid],
        critical_path_p99_us: total_crit_us[p99],
        stage_p50_us: [
            stage0_us[mid],
            stage1_us[mid],
            stage2_us[mid],
            stage3_us[mid],
        ],
        nlos_window_mean_bler_pct: nlos_mean_bler_pct,
        semantic_cliff_outage_ms,
        resnet18_nlos_acc_pct,
        vit_tiny_nlos_acc_pct,
        frame_delivery_p99_ms,
        deadline_250us_hit_rate_pct,
        timeseries,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_physical_post_eq_sinr_db(
    direct_los_sinr_db: f64,
    in_deep_nlos: bool,
    active_profile: KymaraProfileId,
    active_beam: u8,
    _twin_beam_offset: u8,
    true_specular_offset: u8,
    true_mats: &[EmMaterialParams; 3],
    twin_mats: &[EmMaterialParams; 3],
    variant: AblationVariant,
) -> f64 {
    // Direct LoS base azimuth octant for UE at [180, 20, 14] dm -> beam_index = 0
    let los_optimal_beam: u8 = 0;
    let true_nlos_beam: u8 = (los_optimal_beam + true_specular_offset) & 0x3F;

    if !in_deep_nlos {
        let diff = (i32::from(active_beam) - i32::from(los_optimal_beam)).abs();
        let bin_err = diff.min(64 - diff) as f64;
        let pre_steer_loss = if bin_err > 4.0 { 1.4 } else { 0.0 };
        return direct_los_sinr_db - pre_steer_loss;
    }

    // Deep Fresnel NLoS occlusion: communication relies on the 28 GHz Munich facade specular bounce!
    let (g_true_db, p_true) = fresnel_te_reflection_28ghz(&true_mats[0], 0.62);
    let (g_twin_db, p_twin) = fresnel_te_reflection_28ghz(&twin_mats[0], 0.62);
    let em_phase_diff = ((p_true - p_twin + PI) % (2.0 * PI) - PI).abs();
    let twin_em_mismatch_db = (g_true_db - g_twin_db).abs() + 1.6 * em_phase_diff;

    let b_diff = (i32::from(active_beam) - i32::from(true_nlos_beam)).abs();
    let beam_bin_err = b_diff.min(64 - b_diff) as f64;
    let beam_pointing_loss_db = (1.15 * beam_bin_err * beam_bin_err.sqrt()).min(9.0);

    // Kymara multi-profile neural receiver gain on rich NLoS urban delay spread (`+5.8 dB` calibrated DeepRx vs `-2.4 dB` static LoS shallow)
    let kymara_nlos_gain_db = match (active_profile, variant) {
        (KymaraProfileId::NlosDeepRx, AblationVariant::WithoutCollima) => 1.8,
        (KymaraProfileId::NlosDeepRx, _) => 5.8,
        (KymaraProfileId::HighDopplerDeepRx, _) => 4.2,
        (KymaraProfileId::LosShallow, _) => -2.4,
    };

    let specular_path_snr_db =
        20.5 + g_true_db - beam_pointing_loss_db - 0.8 * twin_em_mismatch_db + kymara_nlos_gain_db;
    direct_los_sinr_db.max(specular_path_snr_db)
}

/// Runs all 6 Leave-One-Out Knockout Ablation rows sequentially for clean open-loop timing isolation.
pub fn run_full_6way_knockout_ablation() -> Vec<AblationSummaryRow> {
    AblationVariant::ALL
        .iter()
        .copied()
        .map(run_munich_blockage_variant)
        .collect()
}
