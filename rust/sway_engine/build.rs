// links omni_lib (ggml/omni_ggml.cpp built with OMNI_LIB, ggml/build.bat). Directory: env OMNI_LIB_DIR (default: where ggml/build.bat puts it).
fn main() {
    let dir = std::env::var("OMNI_LIB_DIR").unwrap_or_else(|_| format!("{}/../../data/build/omni_ggml/Release", std::env::var("CARGO_MANIFEST_DIR").unwrap()));
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=omni_lib");
    println!("cargo:rerun-if-env-changed=OMNI_LIB_DIR");
}
