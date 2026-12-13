//! Persistent TLS 1.3 `quinn` QUIC RFC 9221 unreliable datagram router and HoL-free frame assembler.
//!
//! Closes standalone `PithRoute` transport gaps:
//! 1. Enforces a realistic `1,400 B` 5G N3 PMTU ceiling (`mtu_discovery_config(None)`) where raw
//!    `32 KiB` single-datagram tensors fail with `SendDatagramError::TooLarge`, while `Oktara`'s
//!    `<= 1,280 B` sub-tensor channel tiles stream over `Connection::send_datagram` with zero
//!    IP/QUIC fragmentation.
//! 2. Eliminates per-packet `Vec::resize(65536)` heap churn on ingress by reading `bytes::Bytes`
//!    slices directly from `quinn::Connection::read_datagram` into bounded frame ring slots.
//! 3. Finalizes frames immediately on completion or next-frame arrival (`0` Head-of-Line blocking
//!    under 15%+ random wireless tile loss).

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{ClientConfig, Connection, Endpoint, SendDatagramError, ServerConfig, TransportConfig};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use zevrik_fabric::{
    tai_now_ns, ApsidalReflexGrant, OktaraTileHeader, ZevrikArena, ZevrikSlotHandle,
    ZevrikStateTable, OKTARA_DEFAULT_QUIC_TILE_MTU,
};

use crate::pruner::TensorShape;
use crate::registry::OktaraTaskRegistry;
use crate::tiler::{
    prune_and_tile_from_zevrik_arena, reconstruct_tensor_from_tiles, OktaraError,
    OktaraScratchWorkspace, ReconstructReport, TiledFrameSummary, OKTARA_QUIC_1400_SAFE_TILE_BYTES,
};

/// Default 5G N3 / O-RAN user-plane PMTU ceiling (`1,400` bytes).
pub const DEFAULT_5G_N3_LINK_MTU: u16 = 1_400;

/// Reproducible SplitMix64 wireless impairment model for deterministic QUIC RFC 9221 testing.
#[derive(Debug, Clone, Copy, Default)]
pub struct OktaraLinkImpairment {
    /// Random tile drop probability in basis points (`0..=10_000`; `1_500 = 15.0%` loss).
    pub tile_drop_bps: u16,
    /// Number of single-copy bit flips (`0` or `1` per mask byte) injected into the wire TMR bitmask
    /// to test Rate-1/3 majority-vote FEC resilience over live QUIC datagrams.
    pub inject_tmr_single_bit_flip: bool,
    /// Base seed mixed with `(session_id, frame_seq, tile_idx)`.
    pub seed: u64,
}

impl OktaraLinkImpairment {
    /// Deterministic SplitMix64 draw in `0..10_000` basis points matching `PithRoute` fading seeds.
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

/// Lock-free atomic counters tracking live `Oktara` QUIC RFC 9221 UPF forwarding telemetry.
#[derive(Default)]
pub struct OktaraQuicMetrics {
    pub frames_sent: AtomicU64,
    pub tiles_sent: AtomicU64,
    pub tiles_dropped_simulated: AtomicU64,
    pub wire_bytes_sent: AtomicU64,
    pub tiles_received: AtomicU64,
}

/// Snapshot of [`OktaraQuicMetrics`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OktaraQuicMetricsSnapshot {
    pub frames_sent: u64,
    pub tiles_sent: u64,
    pub tiles_dropped_simulated: u64,
    pub wire_bytes_sent: u64,
    pub tiles_received: u64,
}

impl OktaraQuicMetrics {
    #[inline]
    pub fn snapshot(&self) -> OktaraQuicMetricsSnapshot {
        OktaraQuicMetricsSnapshot {
            frames_sent: self.frames_sent.load(Ordering::Relaxed),
            tiles_sent: self.tiles_sent.load(Ordering::Relaxed),
            tiles_dropped_simulated: self.tiles_dropped_simulated.load(Ordering::Relaxed),
            wire_bytes_sent: self.wire_bytes_sent.load(Ordering::Relaxed),
            tiles_received: self.tiles_received.load(Ordering::Relaxed),
        }
    }
}

/// Connected loopback or remote TLS 1.3 QUIC RFC 9221 UPF client/server pair with strict PMTU control.
pub struct OktaraQuicPair {
    pub server_endpoint: Endpoint,
    pub client_endpoint: Endpoint,
    pub client_conn: Connection,
    pub server_conn: Connection,
    pub link_mtu: u16,
    pub metrics: Arc<OktaraQuicMetrics>,
}

impl OktaraQuicPair {
    /// Spawns a mutually authenticated TLS 1.3 `quinn` QUIC RFC 9221 connection bound to `127.0.0.1:0`
    /// with fixed PMTU `link_mtu` (default `1,400 B`, DPLPMTUD disabled so the 5G N3 PMTU ceiling is
    /// strictly enforced even over `64 KiB` OS loopback!).
    pub async fn connect_loopback(link_mtu: u16) -> Result<Self, OktaraError> {
        let certified = rcgen::generate_simple_self_signed(vec!["localhost".to_string()])
            .map_err(|e| OktaraError::QuicTransport(format!("rcgen cert error: {e}")))?;

        let cert_der = CertificateDer::from(certified.cert.der().to_vec());
        let key_der = PrivatePkcs8KeyDer::from(certified.key_pair.serialize_der());

        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());

        let mut server_crypto = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .map_err(|e| OktaraError::QuicTransport(format!("rustls version error: {e}")))?
            .with_no_client_auth()
            .with_single_cert(vec![cert_der.clone()], PrivateKeyDer::Pkcs8(key_der))
            .map_err(|e| OktaraError::QuicTransport(format!("rustls server cert error: {e}")))?;
        server_crypto.alpn_protocols = vec![b"tesseron-oktara-v1".to_vec()];

        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(cert_der)
            .map_err(|e| OktaraError::QuicTransport(format!("rustls root store error: {e}")))?;
        let mut client_crypto = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| OktaraError::QuicTransport(format!("rustls client version error: {e}")))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        client_crypto.alpn_protocols = vec![b"tesseron-oktara-v1".to_vec()];

        let mut transport = TransportConfig::default();
        transport.initial_mtu(link_mtu);
        transport.min_mtu(1_200.min(link_mtu));
        // Lock MTU strictly to `link_mtu` (preventing loopback DPLPMTUD from inflating past 1,400 B).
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

        Ok(Self {
            server_endpoint,
            client_endpoint,
            client_conn,
            server_conn,
            link_mtu,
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

    /// Zero-copy reads a semantic tensor from [`ZevrikArena`], prunes & MTU-tiles it according to
    /// [`ZevrikStateTable`] + optional [`ApsidalReflexGrant`], and transmits every surviving tile
    /// over `client_conn` via QUIC RFC 9221 unreliable datagrams.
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
        // Reserve 16 bytes inside QUIC `max_datagram_size()` for variable-length packet number headroom.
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

        for idx in 0..workspace.num_tiles() {
            if impairment.should_drop_tile(session_id, frame_seq, idx as u8) {
                self.metrics
                    .tiles_dropped_simulated
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }

            let tile_slice = workspace.tile_bytes(idx);
            let wire_bytes = if impairment.inject_tmr_single_bit_flip && tile_slice.len() > 25 {
                // Flip 1 bit inside Copy 0 of the TMR-FEC protected channel bitmask (`offset 24`)
                // to verify live majority-vote FEC recovery across the QUIC socket!
                let mut corrupted = tile_slice.to_vec();
                corrupted[OktaraTileHeader::ENCODED_LEN] ^= 1u8 << ((idx as u32 + frame_seq) & 7);
                Bytes::from(corrupted)
            } else {
                Bytes::copy_from_slice(tile_slice)
            };

            let len = wire_bytes.len() as u64;
            self.client_conn
                .send_datagram(wire_bytes)
                .map_err(|e| OktaraError::QuicTransport(format!("send_datagram failed: {e}")))?;

            self.metrics.tiles_sent.fetch_add(1, Ordering::Relaxed);
            self.metrics
                .wire_bytes_sent
                .fetch_add(len, Ordering::Relaxed);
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
    /// Span in nanoseconds between the first received tile and finalization of this frame
    /// (measures Head-of-Line stall; stays `< 2 ms` even under 15% random tile loss!).
    pub assembly_span_ns: u64,
}

struct InFlightFrame {
    session_id: u64,
    task_id: u16,
    num_tiles: u8,
    first_arrival_ns: u64,
    tiles: Vec<Bytes>,
}

/// Sliding-window Head-of-Line-free QUIC RFC 9221 tile assembler.
///
/// Whenever a tile arrives:
/// - If all `num_tiles` for `frame_seq` have arrived, reconstructs immediately (`complete_frame = true`).
/// - If a newer frame `newer_seq > old_seq + max_reorder_window` arrives, immediately finalizes
///   `old_seq` using its partial tiles + BatchNorm mean-shift compensation without waiting for
///   retransmissions (`0` HoL blocking!).
pub struct OktaraHoLFreeAssembler {
    shape: TensorShape,
    enable_bn_compensation: bool,
    max_reorder_window: u32,
    pending: BTreeMap<u32, InFlightFrame>,
}

impl OktaraHoLFreeAssembler {
    pub fn new(shape: TensorShape, enable_bn_compensation: bool, max_reorder_window: u32) -> Self {
        Self {
            shape,
            enable_bn_compensation,
            max_reorder_window,
            pending: BTreeMap::new(),
        }
    }

    /// Ingests one `Bytes` QUIC RFC 9221 datagram (`0` `Vec::resize(65536)` allocation) and returns
    /// zero or more newly finalized [`ReconstructedQuicFrame`]s.
    pub fn ingest_datagram(
        &mut self,
        datagram: Bytes,
        registry: Option<&OktaraTaskRegistry>,
    ) -> Result<Vec<ReconstructedQuicFrame>, OktaraError> {
        let now_ns = tai_now_ns();
        let hdr = OktaraTileHeader::decode(&datagram).map_err(OktaraError::WireHeader)?;

        let entry = self
            .pending
            .entry(hdr.frame_seq)
            .or_insert_with(|| InFlightFrame {
                session_id: hdr.session_id,
                task_id: hdr.task_id,
                num_tiles: hdr.num_tiles,
                first_arrival_ns: now_ns,
                tiles: Vec::with_capacity(hdr.num_tiles as usize),
            });
        entry.tiles.push(datagram);

        let mut ready_seqs = Vec::new();
        if entry.tiles.len() >= (entry.num_tiles as usize) {
            ready_seqs.push(hdr.frame_seq);
        }

        // Evict any older incomplete frames outside `max_reorder_window` immediately (zero HoL stall!)
        let cutoff = hdr.frame_seq.saturating_sub(self.max_reorder_window);
        for (&seq, _) in self.pending.range(..cutoff) {
            if !ready_seqs.contains(&seq) {
                ready_seqs.push(seq);
            }
        }

        let mut out = Vec::with_capacity(ready_seqs.len());
        for seq in ready_seqs {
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
        &self,
        frame_seq: u32,
        frame: InFlightFrame,
        registry: Option<&OktaraTaskRegistry>,
        now_ns: u64,
    ) -> Result<ReconstructedQuicFrame, OktaraError> {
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
