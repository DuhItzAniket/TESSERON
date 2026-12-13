//! Canonical ISAC baseband signal constants, complex arithmetic, capability-backed mixed comm/sensing
//! frames, and 2D Delay-Doppler map containers (`100%` `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use core::ops::{Add, Mul, Sub};
use zevrik_fabric::ZevrikSlotHandle;

/// Fast-time delay / range taps per OFDM Channel Impulse Response (`CIR`).
pub const NUM_RANGE_BINS: usize = 64;
/// Slow-time OFDM sensing symbols per Coherent Processing Interval (`CPI`).
pub const NUM_DOPPLER_BINS: usize = 32;
/// Speed of light in vacuum (`m/s`).
pub const SPEED_OF_LIGHT_MPS: f32 = 299_792_458.0;

/// 8-byte IEEE 754 single-precision complex number (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

impl Complex32 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn from_polar(r: f32, theta_rad: f32) -> Self {
        let (s, c) = theta_rad.sin_cos();
        Self {
            re: r * c,
            im: r * s,
        }
    }

    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f32 {
        self.re.mul_add(self.re, self.im * self.im)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    /// Packs `(re, im)` losslessly into a 64-bit word for atomic lock-free ring storage (`0` `unsafe`).
    #[inline]
    pub fn pack_u64(self) -> u64 {
        (u64::from(self.re.to_bits())) | (u64::from(self.im.to_bits()) << 32)
    }

    /// Unpacks a 64-bit word back into [`Complex32`].
    #[inline]
    pub fn unpack_u64(word: u64) -> Self {
        Self {
            re: f32::from_bits((word & 0xFFFF_FFFF) as u32),
            im: f32::from_bits((word >> 32) as u32),
        }
    }
}

impl Add for Complex32 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex32 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex32 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re.mul_add(rhs.re, -(self.im * rhs.im)),
            im: self.re.mul_add(rhs.im, self.im * rhs.re),
        }
    }
}

/// Semantic scatterer class predicted by `DopplerNetV2` (`u8` matches `ZevrikLinkState::target_class`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetClass {
    Clutter = 0,
    Pedestrian = 1,
    Vehicle = 2,
    Uav = 3,
}

impl TargetClass {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Pedestrian,
            2 => Self::Vehicle,
            3 => Self::Uav,
            _ => Self::Clutter,
        }
    }

    /// Representative effective physical bounding radius (`m`) for 3D Fresnel occlusion clearance.
    #[inline]
    pub const fn effective_blockage_radius_m(self) -> f32 {
        match self {
            Self::Clutter => 0.0,
            Self::Pedestrian => 0.45,
            Self::Vehicle => 1.85,
            Self::Uav => 0.65,
        }
    }
}

/// Physical 6G ISAC waveform parameters determining range, Doppler, and Fresnel geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsacRadioProfile {
    pub carrier_freq_hz: f32,
    pub bandwidth_hz: f32,
    pub symbol_interval_s: f32,
}

impl IsacRadioProfile {
    /// Default 28 GHz FR2 street-canyon profile ($B = 400\text{ MHz} \implies \Delta R = 0.3747\text{ m}$,
    /// $T_{\text{sym}} = 100\,\mu\text{s} \implies \Delta v \approx 1.673\text{ m/s}$).
    #[inline]
    pub const fn fr2_28ghz_400mhz() -> Self {
        Self {
            carrier_freq_hz: 28.0e9,
            bandwidth_hz: 400.0e6,
            symbol_interval_s: 100.0e-6,
        }
    }

    /// Upper-midband 6G FR3 12 GHz profile ($B = 200\text{ MHz}$, $T_{\text{sym}} = 125\,\mu\text{s}$).
    #[inline]
    pub const fn fr3_12ghz_200mhz() -> Self {
        Self {
            carrier_freq_hz: 12.0e9,
            bandwidth_hz: 200.0e6,
            symbol_interval_s: 125.0e-6,
        }
    }

    /// Carrier wavelength $\lambda = c / f_c$ (`m`).
    #[inline]
    pub fn wavelength_m(&self) -> f32 {
        SPEED_OF_LIGHT_MPS / self.carrier_freq_hz
    }

    /// Monostatic / average bistatic range bin spacing $\Delta R = c / (2 B)$ (`m`).
    #[inline]
    pub fn range_resolution_m(&self) -> f32 {
        SPEED_OF_LIGHT_MPS / (2.0 * self.bandwidth_hz)
    }

    /// Bistatic total path-length bin spacing $\Delta L = c / B$ (`m`) for $d_{\text{tx}} + d_{\text{rx}}$.
    #[inline]
    pub fn bistatic_path_resolution_m(&self) -> f32 {
        SPEED_OF_LIGHT_MPS / self.bandwidth_hz
    }

    /// Monostatic radial velocity bin spacing $\Delta v = \lambda / (2 N_d T_{\text{sym}})$ (`m/s`).
    #[inline]
    pub fn velocity_resolution_mps(&self) -> f32 {
        self.wavelength_m() / (2.0 * (NUM_DOPPLER_BINS as f32) * self.symbol_interval_s)
    }
}

/// Zero-copy capability-referenced communication frame routed over the wait-free comm fast path.
///
/// Replaces `GlintSDF`'s fixed 256-byte `comm_payload` inline array so arbitrary `32–64 KiB`
/// `Oktara` semantic tensors or wideband transport blocks pass zero-copy in `< 1 µs`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommFastFrame {
    pub frame_seq: u64,
    pub t_ingress_ns: u64,
    pub handle: ZevrikSlotHandle,
    pub cell_id: u16,
    pub slice_5qi: u16,
}

/// 64-tap complex baseband CIR sensing echo symbol captured from DMRS / SRS pilots.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensingCirEcho {
    pub frame_seq: u64,
    pub t_ingress_ns: u64,
    pub cpi_idx: u32,
    pub cell_id: u16,
    pub symbol_idx: u16,
    pub cir_taps: [Complex32; NUM_RANGE_BINS],
}

/// Mixed 6G ISAC ingress frame entering `WaitFreeIsacSplitter` (`Copy` by design to forbid `Box` heap allocation).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KovaraIngressFrame {
    Communication(CommFastFrame),
    SensingEcho(SensingCirEcho),
}

/// 2D Range-Doppler dB power heatmap (`32 x 64`) produced by `NeuralMtiRangeDopplerDsp`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DelayDopplerMap {
    pub cell_id: u16,
    pub _pad: u16,
    pub cpi_idx: u32,
    pub range_resolution_m: f32,
    pub velocity_resolution_mps: f32,
    /// Measured clutter power suppression achieved by `NeuralMtiFilter` on this CPI (`dB`).
    pub clutter_suppression_db: f32,
    pub t_ingress_ns: u64,
    pub t_dsp_done_ns: u64,
    /// FFT-shifted log-power `[doppler_bin][range_bin]` (`doppler_bin == 16` is zero-Doppler DC).
    pub power_db: [[f32; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
}

impl Default for DelayDopplerMap {
    fn default() -> Self {
        Self {
            cell_id: 0,
            _pad: 0,
            cpi_idx: 0,
            range_resolution_m: 0.375,
            velocity_resolution_mps: 1.674,
            clutter_suppression_db: 0.0,
            t_ingress_ns: 0,
            t_dsp_done_ns: 0,
            power_db: [[-120.0; NUM_RANGE_BINS]; NUM_DOPPLER_BINS],
        }
    }
}
