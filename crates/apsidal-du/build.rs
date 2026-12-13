use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let guest_src = manifest_dir.join("../apsidal-sdk/src/lib.rs");
    println!("cargo:rerun-if-changed={}", guest_src.display());
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let wasm_out = out_dir.join("apsidal_reflex_guest.wasm");

    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let status = Command::new(&rustc)
        .arg("--edition=2021")
        .arg("--target=wasm32-unknown-unknown")
        .arg("--crate-type=cdylib")
        .arg("-Copt-level=3")
        .arg("-Ccodegen-units=1")
        .arg("-Cpanic=abort")
        .arg("-Ctarget-feature=+simd128,+bulk-memory")
        .arg("-Clink-arg=-zstack-size=32768")
        .arg("-Clink-arg=--initial-memory=131072")
        .arg("-Clink-arg=--max-memory=262144")
        .arg(&guest_src)
        .arg("-o")
        .arg(&wasm_out)
        .status()
        .unwrap_or_else(|err| {
            panic!("failed to invoke `{rustc}` for wasm32 guest build: {err}");
        });

    assert!(
        status.success(),
        "failed to compile `apsidal-sdk` into wasm32-unknown-unknown guest artifact (`status = {status}`). Ensure `rustup target add wasm32-unknown-unknown` is installed."
    );
}
