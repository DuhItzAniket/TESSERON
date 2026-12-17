# TESSERON v2.0.0 — Security Architecture, Formal Memory-Model Audit & Zero-Day Hardening

**TESSERON** is engineered as a memory-safe, zero-allocation, zero-CVE 6G AI-RAN stack unifying four production-hardened companion repositories (**[`BorrowPHY v3.0.1`](https://github.com/DuhItzAniket/BorrowPHY)**, **[`Ferricage v2.0.0`](https://github.com/DuhItzAniket/Ferricage)**, **[`GlintSDF v1.0.0`](https://github.com/DuhItzAniket/GlintSDF)**, and **[`PithRoute v2.0.1`](https://github.com/DuhItzAniket/PithRoute)**) over a formally verified lock-free shared-memory substrate (`Zevrik`).

---

## 1. Crate-Level `unsafe` Trusted Computing Base (TCB) & Verification Matrix

| Crate | `unsafe` Policy | Formal Verification Gates | Security Boundary |
| :--- | :--- | :--- | :--- |
| [`crates/kovara-sdf`](crates/kovara-sdf) | **`#![forbid(unsafe_code)]`** (`0` LOC) | `clippy -D warnings`, `CountingAllocator` (`0` allocs) | Wait-free comm/ISAC splitter, RF `NaN`/`±Inf` sanitizer (`is_finite_valid`), reciprocal OFDM IFFT, 3D Rel-19 bistatic fusion, ITU-R P.526-15 Fresnel predictor |
| [`crates/oktara-upf`](crates/oktara-upf) | **`#![forbid(unsafe_code)]`** (`0` LOC) | `clippy -D warnings`, `CountingAllocator` (`0` allocs) | Dual-plane N3 (`3GPP GTP-U/QFI + PFCP`) & N6 (`mTLS 1.3 QUIC RFC 9221` + 0-RTT XOR parity), bounded `OktaraHoLFreeAssembler` DoS caps, `u128` duplicate-tile replay bitmap |
| [`crates/collima-twin`](crates/collima-twin) | **`#![forbid(unsafe_code)]`** (`0` LOC) | `clippy -D warnings`, `CountingAllocator` (`0` allocs) | ITU-R P.2040-3 EM calibrator & multi-generation atomic RCU bundle swapper (`0 / 802,048` dropped slots) |
| [`crates/tesseron-bench`](crates/tesseron-bench) | **`#![forbid(unsafe_code)]`** (`0` LOC) | `clippy -D warnings`, 50-seed Monte Carlo HIL | Surrogate-free FR2 $\mu=2$ ablation harness, real OS `UnixStream` IPC baseline, `.e3trace` binary replay |
| [`crates/zevrik-fabric`](crates/zevrik-fabric) | Audited minimal `unsafe` (`undocumented_unsafe_blocks = "deny"`) | **Miri (`-Zmiri-tree-borrows`) + Loom** exhaustive weak-memory permutation checker | Boehm (MSPC 2012) ARM64/C++11 weak-memory fenced 64 B seqlock (`ZevrikAtomicSlot`) + `Box<[UnsafeCell<AlignedBlock>]>` generation-tagged capability arena (`ZevrikArena`) |
| [`crates/zevrik-e3`](crates/zevrik-e3) | Audited minimal `unsafe` (`undocumented_unsafe_blocks = "deny"`) | **Miri (`-Zmiri-tree-borrows`)** (`0` data-race UB) | All-atomic `E3SharedMemoryHeader` + `E3_SHM_STATE_READY` handshake + `AtomicU64` word-level payload transfer (zero `read_volatile`/`copy_nonoverlapping` data races) |
| [`crates/kymara-phy`](crates/kymara-phy) | `#![deny(unsafe_code)]` (isolated FFI module) | **5 `compile_fail` affine DMA doctests** + **Miri (`LockFreeIndexRing`)** | Compile-time affine DMA FSM (`Pinned → InFlight → Completed`), Vyukov bounded lock-free MPMC `LockFreeIndexRing`, panic-free O-RAN Split 7.2x `eCPRI BFP9` parser |
| [`crates/apsidal-sdk`](crates/apsidal-sdk) | `#![no_std]` `wasm32::v128` intrinsics only | Bit-exact host vs. `wasm32` SIMD128 parity across 256 regimes | Isolated `256 KiB` linear memory guest executing Q7 INT8 joint grants + integer Q10 3GPP TS 38.214 TBS |
| [`crates/apsidal-du`](crates/apsidal-du) | Audited `.cwasm` deserialize boundary only | **5-vector rogue containment** + **`Wasmtime 51.0.2`** (`0` CVEs) | `max_wasm_stack(64 KiB)`, register fuel preemption, `checked_add` guest pointer guard (`WASI_NN_ERR_BOUNDS = -1`), `< 400 ns` zero-alloc hot-spare swap |

---

## 2. Zero-Day & Supply-Chain Vulnerability Hardening Checklist

1. **Wasmtime 27 → `51.0.2` Remediation (`RUSTSEC-2026-0641..0648`)**:
   - Eliminated all 2025–2026 Wasmtime advisories (including fuel-bypass DoS `GHSA-fc7q-w4mv-833p`) across **every** workspace crate (`apsidal-du` and `collima-twin`) — zero legacy `wasmtime 27` entries remain in `Cargo.lock`.
   - Enforced `Config::max_wasm_stack(64 * 1024)` and `Config::wasm_backtrace_max_frames(None)` so recursive stack-bomb attacks trap deterministically without heap allocation or stack unwinding overhead.
2. **Untrusted Guest & Capability-Handle Hardening (`Apsidal`)**:
   - All 5 adversarial rogue dApp vectors (`InfiniteLoop`, `OutOfBoundsWrite`, `MemoryExhaustion`, dual-recursive `StackOverflow`, and forged `HostcallSpoof` with `0xFFFF_FFF0`) are verified at **100% containment (`200/200`)** with **`0` RT heap allocations** and **`0` RT syscalls**.
   - `validate_guest_linear_slice` enforces overflow-safe `checked_add` bounds checks returning `WASI_NN_ERR_BOUNDS` (`-1`).
3. **Formal Memory-Model & Concurrency Soundness (`Zevrik` & `Kymara`)**:
   - Upgraded `ZevrikAtomicSlot` with Boehm MSPC 2012 `Release`/`Acquire` fence pairing and `ZevrikArena` to `Box<[UnsafeCell<AlignedBlock>]>` provenance.
   - Replaced `SpscIndexRing` behind `Sync` `KymaraSlotPool` with a 100% safe, 64 B cache-line-aligned **Vyukov bounded lock-free MPMC `LockFreeIndexRing`**.
   - Continuously verified in GitHub Actions under both **Loom** (`RUSTFLAGS="--cfg loom"`) and **Miri Tree Borrows** (`MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-preemption-rate=0.05"`).
4. **Network & RF Input Sanitization (`Kovara`, `Kymara`, `Oktara`)**:
   - **RF Fronthaul**: `parse_ecpri_bfp9_into_f16` rejects truncated, zero-PRB, or invalid eCPRI frames without panicking; `SensingCirEcho::is_finite_valid()` drops `NaN`/`±Inf` RF samples before wait-free ring insertion.
   - **N6 QUIC RFC 9221 Trust Boundary**: Enforces **mutual TLS 1.3 (`WebPkiClientVerifier`)** with CA-signed client/server X.509 certificates, client-cert $\leftrightarrow$ `session_id` ACL binding (`UnauthorizedSession` spoofing rejection), bounded `max_inflight_frames` DoS memory cap, `u128` duplicate-`tile_idx` replay bitmaps, cross-tile header consistency checks, and TAI wall-clock deadline eviction.
   - **N3 GTP-U / PFCP Boundary**: Zero-copy panic-free `parse_gtpu_qfi_pdu` + lock-free `PfcpForwardingTable` (`Drop` on unmatched TEID/QFI) + fault-tolerant INT8 bitmask decode (`reconstruct_int8_to_f16_tolerant`) clamping corrupted FP16 scale bits to finite bounds.
5. **Automated CI Supply-Chain Audit & SPDX 2.3 SBOM**:
   - [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs **`rustsec/audit-check@v2`** on every push and pull request.
   - Machine-readable SPDX 2.3 Software Bill of Materials generated from live `Cargo.lock`: [`docs/security/sbom.spdx.json`](docs/security/sbom.spdx.json).
