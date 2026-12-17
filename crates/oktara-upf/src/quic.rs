//! Mutually Authenticated TLS 1.3 (`mTLS`) `quinn` QUIC RFC 9221 unreliable datagram router and
//! bounded, deduplicated, session-ACL-enforced Head-of-Line-free frame assembler.
//!
//! ## Protocol & Trust Boundary Architecture (v2.0)
//! 1. **Strict `1,400 B` 5G N3 PMTU Ceiling (`mtu_discovery_config(None)`)**: Raw `32 KiB`
//!    single-datagram tensors fail immediately with `SendDatagramError::TooLarge`, while `Oktara`'s
//!    `<= 1,280 B` systematic + cross-tile XOR erasure-parity datagrams stream with zero IP/QUIC
//!    fragmentation.
//! 2. **RFC 9000 / 9221 TLS 1.3 AEAD Erasure Model**: Because QUIC authenticates every UDP packet
//!    with TLS 1.3 AEAD (AES-128-GCM / ChaCha20-Poly1305), wire bit errors result in whole-datagram
//!    drops inside the QUIC stack rather than post-AEAD payload bit flips. `Oktara` therefore uses
//!    **systematic cross-tile XOR packet-erasure parity datagrams** for `0 ms` whole-datagram
//!    recovery over QUIC, falling back smoothly to BatchNorm mean-shift concealment when erasures
//!    exceed parity degree $P$.
//! 3. **Mutual TLS 1.3 (`WebPkiClientVerifier`) & `session_id` Authorization Binding**: Both UPF
//!    client and cloud split-DNN server present X.509 certificates signed by a dedicated CA; the
//!    assembler binds authenticated mTLS peer identities to authorized `session_id` ACLs and
//!    enforces bounded fixed-capacity memory (`max_inflight_frames`), `u128` duplicate-`tile_idx`
//!    bitmaps, header-consistency checks, and explicit TAI wall-clock deadline eviction.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{ClientConfig, Connection, Endpoint, SendDatagramError, ServerConfig, TransportConfig};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::server::WebPkiClientVerifier;
use zevrik_fabric::{
    tai_now_ns, ApsidalReflexGrant, OktaraTileHeader, WireError, ZevrikArena, ZevrikSlotHandle,
    ZevrikStateTable, OKTARA_DEFAULT_QUIC_TILE_MTU,
};

use crate::pruner::TensorShape;
use crate::registry::OktaraTaskRegistry;
use crate::tiler::{
    prune_and_tile_from_zevrik_arena, reconstruct_tensor_from_tiles, OktaraError,
    OktaraScratchWorkspace, ReconstructReport, TiledFrameSummary, MAX_TILES_PER_FRAME,
    OKTARA_QUIC_1400_SAFE_TILE_BYTES, TILE_FLAG_ERASURE_PARITY,
};

/// Default 5G N3 / O-RAN user-plane PMTU ceiling (`1,400` bytes).
pub const DEFAULT_5G_N3_LINK_MTU: u16 = 1_400;

/// Default maximum concurrent in-flight partial frames buffered inside [`OktaraHoLFreeAssembler`].
pub const DEFAULT_MAX_INFLIGHT_FRAMES: usize = 16;

/// Reproducible SplitMix64 wireless whole-datagram erasure & reordering/duplication model for QUIC RFC 9221.
#[derive(Debug, Clone, Copy, Default)]
pub struct OktaraLinkImpairment {
    /// Whole-datagram drop probability in basis points (`0..=10_000`; `1_500 = 15.0%` packet erasure).
    pub tile_drop_bps: u16,
    /// When `true`, transmits duplicate copies of `tile_idx == 0` to verify $O(1)$ bitmap deduplication.
    pub inject_duplicate_tile0: bool,
    /// Base seed mixed with `(session_id, frame_seq, tile_idx)`.
    pub seed: u64,
}

impl OktaraLinkImpairment {
    /// Deterministic SplitMix64 draw in `0..10_000` basis points.
    #[inline]
    pub const fn should_drop_tile(&self, session_id: u64, frame_seq: u32, tile_idx: u8) -> bool {
        if self.tile_drop_bps == 0 {
            return false;
        }
        let mut z = self
            .seed
            .wrapping_add(session_id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(((frame_seq as u64) << 8) | (tile_idx as u64));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z % 10_000) as u16) < self.tile_drop_bps
    }
}

/// Lock-free atomic counters tracking live `Oktara` mTLS QUIC RFC 9221 UPF forwarding telemetry.
#[derive(Default)]
pub struct OktaraQuicMetrics {
    pub frames_sent: AtomicU64,
    pub tiles_sent: AtomicU64,
    pub parity_tiles_sent: AtomicU64,
    pub tiles_dropped_simulated: AtomicU64,
    pub wire_bytes_sent: AtomicU64,
    pub tiles_received: AtomicU64,
    pub unauthorized_rejected: AtomicU64,
}

/// Snapshot of [`OktaraQuicMetrics`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OktaraQuicMetricsSnapshot {
    pub frames_sent: u64,
    pub tiles_sent: u64,
    pub parity_tiles_sent: u64,
    pub tiles_dropped_simulated: u64,
    pub wire_bytes_sent: u64,
    pub tiles_received: u64,
    pub unauthorized_rejected: u64,
}

impl OktaraQuicMetrics {
    #[inline]
    pub fn snapshot(&self) -> OktaraQuicMetricsSnapshot {
        OktaraQuicMetricsSnapshot {
            frames_sent: self.frames_sent.load(Ordering::Relaxed),
            tiles_sent: self.tiles_sent.load(Ordering::Relaxed),
            parity_tiles_sent: self.parity_tiles_sent.load(Ordering::Relaxed),
            tiles_dropped_simulated: self.tiles_dropped_simulated.load(Ordering::Relaxed),
            wire_bytes_sent: self.wire_bytes_sent.load(Ordering::Relaxed),
            tiles_received: self.tiles_received.load(Ordering::Relaxed),
            unauthorized_rejected: self.unauthorized_rejected.load(Ordering::Relaxed),
        }
    }
}

/// Connected mutually authenticated TLS 1.3 (`mTLS`) QUIC RFC 9221 UPF client/server pair.
pub struct OktaraQuicPair {
    pub server_endpoint: Endpoint,
    pub client_endpoint: Endpoint,
    pub client_conn: Connection,
    pub server_conn: Connection,
    pub link_mtu: u16,
    /// FNV-1a 64-bit fingerprint of the client's CA-verified X.509 mTLS certificate DER.
    pub verified_client_cert_fp64: u64,
    pub metrics: Arc<OktaraQuicMetrics>,
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

impl OktaraQuicPair {
    /// Spawns a **mutually authenticated TLS 1.3 (`mTLS`)** `quinn` QUIC RFC 9221 connection bound
    /// to `127.0.0.1:0` with fixed PMTU `link_mtu` (default `1,400 B`, DPLPMTUD disabled) using a
    /// dedicated Root CA, `ServerAuth` server certificate, and `ClientAuth` DU-UPF client certificate
    /// verified via `rustls::server::WebPkiClientVerifier`.
    pub async fn connect_loopback(link_mtu: u16) -> Result<Self, OktaraError> {
        let ca_key = rcgen::KeyPair::generate()
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen CA key error: {e}")))?;
        let mut ca_params =
            rcgen::CertificateParams::new(vec!["tesseron-oktara-root-ca.internal".to_string()])
                .map_err(|e| OktaraError::QuicTransport(format!("rcgen CA params: {e}")))?;
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        let ca_cert = ca_params
            .self_signed(&ca_key)
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen CA self_signed: {e}")))?;
        let ca_der = CertificateDer::from(ca_cert.der().to_vec());

        let server_key = rcgen::KeyPair::generate()
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen server key: {e}")))?;
        let mut server_params = rcgen::CertificateParams::new(vec!["localhost".to_string()])
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen server params: {e}")))?;
        server_params.extended_key_usages = vec![rcgen::ExtendedKeyUsagePurpose::ServerAuth];
        let server_cert = server_params
            .signed_by(&server_key, &ca_cert, &ca_key)
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen server sign: {e}")))?;
        let server_cert_der = CertificateDer::from(server_cert.der().to_vec());
        let server_key_der = PrivatePkcs8KeyDer::from(server_key.serialize_der());

        let client_key = rcgen::KeyPair::generate()
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen client key: {e}")))?;
        let mut client_params = rcgen::CertificateParams::new(vec![
            "oktara-du-upf-client.tesseron.internal".to_string(),
        ])
        .map_err(|e| OktaraError::QuicTransport(format!("rcgen client params: {e}")))?;
        client_params.extended_key_usages = vec![rcgen::ExtendedKeyUsagePurpose::ClientAuth];
        let client_cert = client_params
            .signed_by(&client_key, &ca_cert, &ca_key)
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen client sign: {e}")))?;
        let client_cert_der = CertificateDer::from(client_cert.der().to_vec());
        let expected_client_fp = fnv1a_64(client_cert_der.as_ref());
        let client_key_der = PrivatePkcs8KeyDer::from(client_key.serialize_der());

        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());

        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(ca_der)
            .map_err(|e| OktaraError::QuicTransport(format!("rustls root store error: {e}")))?;
        let roots_arc = Arc::new(roots);

        let client_verifier = WebPkiClientVerifier::builder_with_provider(
            Arc::clone(&roots_arc),
            Arc::clone(&provider),
        )
        .build()
        .map_err(|e| OktaraError::QuicTransport(format!("mTLS client verifier build: {e}")))?;

        let mut server_crypto = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .map_err(|e| OktaraError::QuicTransport(format!("rustls version error: {e}")))?
            .with_client_cert_verifier(client_verifier)
            .with_single_cert(vec![server_cert_der], PrivateKeyDer::Pkcs8(server_key_der))
            .map_err(|e| OktaraError::QuicTransport(format!("rustls server cert error: {e}")))?;
        server_crypto.alpn_protocols = vec![b"tesseron-oktara-v2".to_vec()];

        let mut client_crypto = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| OktaraError::QuicTransport(format!("rustls client version error: {e}")))?
            .with_root_certificates((*roots_arc).clone())
            .with_client_auth_cert(vec![client_cert_der], PrivateKeyDer::Pkcs8(client_key_der))
            .map_err(|e| OktaraError::QuicTransport(format!("rustls client mTLS cert: {e}")))?;
        client_crypto.alpn_protocols = vec![b"tesseron-oktara-v2".to_vec()];

        let mut transport = TransportConfig::default();
        transport.initial_mtu(link_mtu);
        transport.min_mtu(1_200.min(link_mtu));
        transport.mtu_discovery_config(None);
        transport.datagram_receive_buffer_size(Some(4 * 1024 * 1024));
        transport.datagram_send_buffer_size(4 * 1024 * 1024);
        let transport_arc = Arc::new(transport);

        let quic_server_crypto = QuicServerConfig::try_from(server_crypto)
            .map_err(|e| OktaraError::QuicTransport(format!("quinn server crypto: {e}")))?;
        let mut server_cfg = ServerConfig::with_crypto(Arc::new(quic_server_crypto));
        server_cfg.transport_config(Arc::clone(&transport_arc));

        let quic_client_crypto = QuicClientConfig::try_from(client_crypto)
            .map_err(|e| OktaraError::QuicTransport(format!("quinn client crypto: {e}")))?;
        let mut client_cfg = ClientConfig::new(Arc::new(quic_client_crypto));
        client_cfg.transport_config(transport_arc);

        let bind_addr: SocketAddr = "127.0.0.1:0".parse().expect("valid loopback addr");
        let server_endpoint = Endpoint::server(server_cfg, bind_addr)
            .map_err(|e| OktaraError::QuicTransport(format!("bind QUIC server: {e}")))?;
        let server_addr = server_endpoint
            .local_addr()
            .map_err(|e| OktaraError::QuicTransport(format!("server local_addr: {e}")))?;

        let mut client_endpoint = Endpoint::client(bind_addr)
            .map_err(|e| OktaraError::QuicTransport(format!("bind QUIC client: {e}")))?;
        client_endpoint.set_default_client_config(client_cfg);

        let accept_fut = async {
            let incoming = server_endpoint
                .accept()
                .await
                .ok_or_else(|| OktaraError::QuicTransport("server endpoint closed".into()))?;
            incoming
                .await
                .map_err(|e| OktaraError::QuicTransport(format!("server handshake failed: {e}")))
        };

        let connect_fut = async {
            let connecting = client_endpoint
                .connect(server_addr, "localhost")
                .map_err(|e| OktaraError::QuicTransport(format!("client connect init: {e}")))?;
            connecting
                .await
                .map_err(|e| OktaraError::QuicTransport(format!("client handshake failed: {e}")))
        };

        let (server_conn, client_conn) = tokio::try_join!(accept_fut, connect_fut)?;

        // Extract and verify peer's TLS 1.3 client certificate chain from `server_conn.peer_identity()`:
        let peer_any = server_conn
            .peer_identity()
            .ok_or_else(|| OktaraError::QuicTransport("missing mTLS peer identity".into()))?;
        let peer_certs = peer_any
            .downcast::<Vec<CertificateDer<'static>>>()
            .map_err(|_| OktaraError::QuicTransport("unexpected peer_identity type".into()))?;
        let first_cert = peer_certs
            .first()
            .ok_or_else(|| OktaraError::QuicTransport("empty mTLS client cert chain".into()))?;
        let verified_client_cert_fp64 = fnv1a_64(first_cert.as_ref());
        if verified_client_cert_fp64 != expected_client_fp {
            return Err(OktaraError::QuicTransport(
                "mTLS client certificate fingerprint mismatch".into(),
            ));
        }

        Ok(Self {
            server_endpoint,
            client_endpoint,
            client_conn,
            server_conn,
            link_mtu,
            verified_client_cert_fp64,
            metrics: Arc::new(OktaraQuicMetrics::default()),
        })
    }

    /// Queries the live negotiated RFC 9221 `max_datagram_size` on `client_conn`, clamped to
    /// `<= OKTARA_DEFAULT_QUIC_TILE_MTU`.
    #[inline]
    pub fn effective_tile_mtu(&self) -> usize {
        self.client_conn
            .max_datagram_size()
            .unwrap_or(OKTARA_QUIC_1400_SAFE_TILE_BYTES)
            .min(OKTARA_DEFAULT_QUIC_TILE_MTU)
    }

    /// Attempts to send an unfragmented raw payload as a single RFC 9221 datagram (demonstrating
    /// why `PithRoute`'s `32 KiB` single-datagram mode fails with `TooLarge` on `1,400 B` PMTU).
    pub fn try_send_unfragmented_datagram(
        &self,
        raw_payload: Bytes,
    ) -> Result<(), SendDatagramError> {
        self.client_conn.send_datagram(raw_payload)
    }

    /// Zero-copy reads a semantic tensor from [`ZevrikArena`], prunes & MTU-tiles it (including
    /// systematic cross-tile XOR erasure parity datagrams when `TBS` permits), and transmits every
    /// non-erased datagram over `client_conn` via QUIC RFC 9221 unreliable datagrams.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_zevrik_tensor_datagrams(
        &self,
        arena: &ZevrikArena,
        table: &ZevrikStateTable,
        tensor_handle: ZevrikSlotHandle,
        shape: TensorShape,
        session_id: u64,
        frame_seq: u32,
        task_id: u16,
        grant: Option<&ApsidalReflexGrant>,
        registry: Option<&OktaraTaskRegistry>,
        impairment: OktaraLinkImpairment,
        workspace: &mut OktaraScratchWorkspace,
    ) -> Result<TiledFrameSummary, OktaraError> {
        let safe_mtu = self.effective_tile_mtu().saturating_sub(16);

        let summary = prune_and_tile_from_zevrik_arena(
            arena,
            table,
            tensor_handle,
            shape,
            session_id,
            frame_seq,
            task_id,
            grant,
            registry,
            safe_mtu,
            workspace,
        )?;

        self.metrics.frames_sent.fetch_add(1, Ordering::Relaxed);

        let k_data = workspace.data_tiles();
        for idx in 0..workspace.num_tiles() {
            if impairment.should_drop_tile(session_id, frame_seq, idx as u8) {
                self.metrics
                    .tiles_dropped_simulated
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }

            let tile_slice = workspace.tile_bytes(idx);
            let wire_bytes = Bytes::copy_from_slice(tile_slice);
            let len = wire_bytes.len() as u64;

            self.client_conn
                .send_datagram(wire_bytes.clone())
                .map_err(|e| OktaraError::QuicTransport(format!("send_datagram failed: {e}")))?;

            self.metrics.tiles_sent.fetch_add(1, Ordering::Relaxed);
            if idx >= k_data {
                self.metrics
                    .parity_tiles_sent
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.metrics
                .wire_bytes_sent
                .fetch_add(len, Ordering::Relaxed);

            if impairment.inject_duplicate_tile0 && idx == 0 {
                // Inject duplicate copy of `tile_idx == 0` to verify receiver bitmap deduplication!
                let _ = self.client_conn.send_datagram(wire_bytes);
            }
        }

        Ok(summary)
    }
}

/// Completed or deadline-flushed semantic frame emitted by [`OktaraHoLFreeAssembler`].
#[derive(Debug)]
pub struct ReconstructedQuicFrame {
    pub session_id: u64,
    pub frame_seq: u32,
    pub task_id: u16,
    pub tensor_bytes: Vec<u8>,
    pub report: ReconstructReport,
    /// Span in nanoseconds between the first received tile and finalization of this frame.
    pub assembly_span_ns: u64,
}

struct InFlightFrame {
    session_id: u64,
    task_id: u16,
    num_tiles: u8,
    k_data_hint: Option<u8>,
    p_parity_hint: u8,
    first_arrival_ns: u64,
    received_bitmap: u128,
    data_bitmap: u128,
    parity_bitmap: u8,
    unique_count: u8,
    tiles: Vec<Bytes>,
}

impl InFlightFrame {
    /// Returns `true` iff all `num_tiles` arrived OR all $K$ systematic data tiles arrived (directly
    /// or via 1-erasure XOR parity recovery per group), allowing immediate 0-stall finalization!
    #[inline]
    fn is_recoverable_complete(&self) -> bool {
        if self.unique_count >= self.num_tiles {
            return true;
        }
        let Some(k_sys) = self.k_data_hint else {
            return false;
        };
        let p_cnt = self.p_parity_hint.max(1);
        for g in 0..p_cnt {
            let mut missing_in_group = 0usize;
            let mut member = g;
            while member < k_sys {
                if (self.data_bitmap & (1u128 << member)) == 0 {
                    missing_in_group += 1;
                }
                member = member.saturating_add(p_cnt);
            }
            let has_parity = (self.parity_bitmap & (1u8 << g)) != 0;
            if missing_in_group > usize::from(has_parity) {
                return false;
            }
        }
        true
    }
}

/// Bounded, deduplicated, session-ACL-enforced Head-of-Line-free QUIC RFC 9221 tile assembler.
pub struct OktaraHoLFreeAssembler {
    shape: TensorShape,
    enable_bn_compensation: bool,
    max_reorder_window: u32,
    max_inflight_frames: usize,
    authorized_sessions: Option<Vec<u64>>,
    pending: BTreeMap<u32, InFlightFrame>,
    recently_finalized: [(u64, u32); 32],
    recent_cursor: usize,
    duplicate_tiles_ignored: u64,
}

impl OktaraHoLFreeAssembler {
    pub fn new(shape: TensorShape, enable_bn_compensation: bool, max_reorder_window: u32) -> Self {
        Self {
            shape,
            enable_bn_compensation,
            max_reorder_window,
            max_inflight_frames: DEFAULT_MAX_INFLIGHT_FRAMES,
            authorized_sessions: None,
            pending: BTreeMap::new(),
            recently_finalized: [(0, u32::MAX); 32],
            recent_cursor: 0,
            duplicate_tiles_ignored: 0,
        }
    }

    /// Binds this assembler to an explicit mTLS-authenticated `session_id` allowlist and maximum
    /// concurrent in-flight frame slab capacity (`max_inflight_frames >= 1`).
    pub fn with_security_policy(
        mut self,
        authorized_sessions: Vec<u64>,
        max_inflight_frames: usize,
    ) -> Self {
        self.authorized_sessions = Some(authorized_sessions);
        self.max_inflight_frames = max_inflight_frames.max(1);
        self
    }

    /// Count of duplicate `(frame_seq, tile_idx)` datagrams deduplicated via the $O(1)$ `u128` bitmap.
    #[inline]
    pub const fn duplicate_tiles_ignored(&self) -> u64 {
        self.duplicate_tiles_ignored
    }

    /// Current number of partial frames buffered in the assembler (`<= max_inflight_frames`).
    #[inline]
    pub fn inflight_frame_count(&self) -> usize {
        self.pending.len()
    }

    /// Ingests one `Bytes` QUIC RFC 9221 datagram at current TAI wall clock.
    pub fn ingest_datagram(
        &mut self,
        datagram: Bytes,
        registry: Option<&OktaraTaskRegistry>,
    ) -> Result<Vec<ReconstructedQuicFrame>, OktaraError> {
        self.ingest_datagram_at(datagram, registry, tai_now_ns())
    }

    /// Ingests one `Bytes` QUIC RFC 9221 datagram at explicit timestamp `now_ns`, enforcing:
    /// 1. mTLS `session_id` ACL verification,
    /// 2. `recently_finalized` late-parity suppression,
    /// 3. Cross-tile header consistency (`session_id`, `task_id`, `num_tiles`),
    /// 4. `u128` `tile_idx` bitmap deduplication, and
    /// 5. Bounded `max_inflight_frames` capacity + `max_reorder_window` HoL-free eviction.
    pub fn ingest_datagram_at(
        &mut self,
        datagram: Bytes,
        registry: Option<&OktaraTaskRegistry>,
        now_ns: u64,
    ) -> Result<Vec<ReconstructedQuicFrame>, OktaraError> {
        let hdr = OktaraTileHeader::decode(&datagram).map_err(OktaraError::WireHeader)?;
        if hdr.tile_idx >= MAX_TILES_PER_FRAME as u8 || hdr.tile_idx >= hdr.num_tiles {
            return Err(OktaraError::WireHeader(WireError::InvalidTileGeometry));
        }

        if let Some(ref acl) = self.authorized_sessions {
            if !acl.contains(&hdr.session_id) {
                return Err(OktaraError::UnauthorizedSession {
                    session_id: hdr.session_id,
                });
            }
        }

        // Ignore trailing redundant parity/duplicate tiles for an already-finalized `(session_id, frame_seq)`:
        if self
            .recently_finalized
            .iter()
            .any(|&(sid, seq)| sid == hdr.session_id && seq == hdr.frame_seq)
        {
            self.duplicate_tiles_ignored += 1;
            return Ok(Vec::new());
        }

        let mut out = Vec::new();

        // Enforce strict bounded memory (`max_inflight_frames`) BEFORE inserting a new frame entry!
        if !self.pending.contains_key(&hdr.frame_seq)
            && self.pending.len() >= self.max_inflight_frames
        {
            if let Some(&oldest_seq) = self.pending.keys().next() {
                if let Some(evicted) = self.pending.remove(&oldest_seq) {
                    out.push(self.finalize_frame(oldest_seq, evicted, registry, now_ns)?);
                }
            }
        }

        let entry = self
            .pending
            .entry(hdr.frame_seq)
            .or_insert_with(|| InFlightFrame {
                session_id: hdr.session_id,
                task_id: hdr.task_id,
                num_tiles: hdr.num_tiles,
                k_data_hint: None,
                p_parity_hint: 0,
                first_arrival_ns: now_ns,
                received_bitmap: 0,
                data_bitmap: 0,
                parity_bitmap: 0,
                unique_count: 0,
                tiles: Vec::with_capacity(hdr.num_tiles as usize),
            });

        if entry.session_id != hdr.session_id
            || entry.task_id != hdr.task_id
            || entry.num_tiles != hdr.num_tiles
        {
            return Err(OktaraError::InconsistentFrameHeader {
                frame_seq: hdr.frame_seq,
            });
        }

        let bit = 1u128 << hdr.tile_idx;
        if (entry.received_bitmap & bit) != 0 {
            self.duplicate_tiles_ignored += 1;
            return Ok(out);
        }

        entry.received_bitmap |= bit;
        entry.unique_count = entry.unique_count.saturating_add(1);
        if (hdr.flags & TILE_FLAG_ERASURE_PARITY) != 0 {
            let k_sys = hdr.chan_start as u8;
            let p_cnt = (hdr.chan_count >> 8) as u8;
            let g_idx = (hdr.chan_count & 0xFF) as u8;
            if (1..=2).contains(&p_cnt) && g_idx < p_cnt && k_sys >= 2 {
                entry.k_data_hint = Some(k_sys);
                entry.p_parity_hint = p_cnt;
                entry.parity_bitmap |= 1u8 << g_idx;
            }
        } else {
            entry.data_bitmap |= bit;
        }
        entry.tiles.push(datagram);

        let mut ready_seqs = Vec::new();
        if entry.is_recoverable_complete() {
            ready_seqs.push(hdr.frame_seq);
        }

        let cutoff = hdr.frame_seq.saturating_sub(self.max_reorder_window);
        for (&seq, _) in self.pending.range(..cutoff) {
            if !ready_seqs.contains(&seq) {
                ready_seqs.push(seq);
            }
        }

        for seq in ready_seqs {
            if let Some(frame) = self.pending.remove(&seq) {
                out.push(self.finalize_frame(seq, frame, registry, now_ns)?);
            }
        }
        Ok(out)
    }

    /// Evicts and finalizes all partial frames whose age `now_ns - first_arrival_ns >= max_age_ns`,
    /// guaranteeing bounded tail latency even when wireless packet arrivals stall completely!
    pub fn evict_expired(
        &mut self,
        now_ns: u64,
        max_age_ns: u64,
        registry: Option<&OktaraTaskRegistry>,
    ) -> Result<Vec<ReconstructedQuicFrame>, OktaraError> {
        let expired_seqs: Vec<u32> = self
            .pending
            .iter()
            .filter_map(|(&seq, f)| {
                if now_ns.saturating_sub(f.first_arrival_ns) >= max_age_ns {
                    Some(seq)
                } else {
                    None
                }
            })
            .collect();

        let mut out = Vec::with_capacity(expired_seqs.len());
        for seq in expired_seqs {
            if let Some(frame) = self.pending.remove(&seq) {
                out.push(self.finalize_frame(seq, frame, registry, now_ns)?);
            }
        }
        Ok(out)
    }

    /// Flushes any remaining in-flight partial frames at end-of-stream.
    pub fn flush_all(
        &mut self,
        registry: Option<&OktaraTaskRegistry>,
    ) -> Result<Vec<ReconstructedQuicFrame>, OktaraError> {
        let now_ns = tai_now_ns();
        let keys: Vec<u32> = self.pending.keys().copied().collect();
        let mut out = Vec::with_capacity(keys.len());
        for seq in keys {
            if let Some(frame) = self.pending.remove(&seq) {
                out.push(self.finalize_frame(seq, frame, registry, now_ns)?);
            }
        }
        Ok(out)
    }

    fn finalize_frame(
        &mut self,
        frame_seq: u32,
        frame: InFlightFrame,
        registry: Option<&OktaraTaskRegistry>,
        now_ns: u64,
    ) -> Result<ReconstructedQuicFrame, OktaraError> {
        self.recently_finalized[self.recent_cursor] = (frame.session_id, frame_seq);
        self.recent_cursor = (self.recent_cursor + 1) & 31;

        let mut tensor_bytes = vec![0u8; self.shape.total_bytes()];
        let report = reconstruct_tensor_from_tiles(
            frame.tiles.iter().map(|b| b.as_ref()),
            self.shape,
            frame.task_id,
            registry,
            self.enable_bn_compensation,
            &mut tensor_bytes,
        )?;
        Ok(ReconstructedQuicFrame {
            session_id: frame.session_id,
            frame_seq,
            task_id: frame.task_id,
            tensor_bytes,
            report,
            assembly_span_ns: now_ns.saturating_sub(frame.first_arrival_ns),
        })
    }
}
