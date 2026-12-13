### Bug Detection Matrix (5 Baseband Memory & Stream Hazards)

| # | Baseband Hazard | BorrowPHY (Safe Rust) | C++17 (`-O3 -Werror`) | C++17 + ASan | C++17 + TSan |
|---:|---|---|---|---|---|
| 1 | Concurrent H2D write race | **Rejected (Compile-Time)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime) |
| 2 | SlotPool use-after-free | **Rejected (Compile-Time)** | MISSED (Silent) | Caught (Runtime) | Caught (Runtime) |
| 3 | Premature LLR read race | **Rejected (Compile-Time)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime) |
| 4 | Double-stream submit race | **Rejected (Compile-Time)** | MISSED (Silent) | MISSED (Silent) | Caught (Runtime) |
| 5 | ICudaEngine use-after-free | **Rejected (Compile-Time)** | Crash (exit -11) | Caught (Runtime) | Caught (Runtime) |

### Sanitizer Runtime Overhead (5,000 Slots, 3 Streams, Compact Profile)

| Configuration | Throughput (slots/s) | Coded Mbps | P50 (µs) | P99.9 (µs) | Slowdown vs. C++ Plain |
|---|---:|---:|---:|---:|---:|
| BorrowPHY (Safe Rust) | 308593.2 | 1244.25 | 8.60 | 132.09 | 0.42x |
| C++17 Plain (-O3) | 128366.0 | 517.57 | 20.90 | 138.39 | 1.00x |
| C++17 + ASan | 46004.4 | 185.49 | 58.28 | 313.40 | 2.79x |
| C++17 + TSan | 14005.0 | 56.47 | 199.22 | 420.17 | 9.17x |
