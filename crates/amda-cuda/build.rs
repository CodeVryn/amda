use std::env;
use std::fs;
use std::path::PathBuf;

fn extract_extern_c_fns(src: &str) -> Vec<String> {
    let needle = "pub extern \"C\" fn ";
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(pos) = rest.find(needle) {
        rest = &rest[pos + needle.len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() && (name.starts_with("cuda") || name.starts_with("__cuda")) {
            out.push(name);
        }
    }
    out.sort();
    out.dedup();
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/runtime.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let symver_rs = out_dir.join("symver.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let rt_src =
            fs::read_to_string(manifest_dir.join("src/runtime.rs")).expect("read src/runtime.rs");
        let syms = extract_extern_c_fns(&rt_src);

        let mut asm_lines = String::from("core::arch::global_asm!(\n");
        for sym in &syms {
            match sym.as_str() {
                "cudaGetDeviceProperties_v13" | "cudaGetDeviceProperties_v2_v13" => {}
                "cudaGetDeviceProperties" => {
                    asm_lines.push_str(
                        "    \".symver cudaGetDeviceProperties_v13, cudaGetDeviceProperties@libcudart.so.13\",\n\
                         \x20   \".symver cudaGetDeviceProperties, cudaGetDeviceProperties@@libcudart.so.12, remove\",\n",
                    );
                }
                "cudaGetDeviceProperties_v2" => {
                    asm_lines.push_str(
                        "    \".symver cudaGetDeviceProperties_v2_v13, cudaGetDeviceProperties_v2@libcudart.so.13\",\n\
                         \x20   \".symver cudaGetDeviceProperties_v2, cudaGetDeviceProperties_v2@@libcudart.so.12, remove\",\n",
                    );
                }
                _ => {
                    asm_lines.push_str(&format!(
                        "    \".symver {sym}, {sym}@libcudart.so.13\",\n\
                         \x20   \".symver {sym}, {sym}@@libcudart.so.12, remove\",\n"
                    ));
                }
            }
        }
        asm_lines.push_str(");\n");
        fs::write(&symver_rs, asm_lines).expect("write symver.rs");

        let script_path = out_dir.join("amda_cuda.ver");
        fs::write(&script_path, "libcudart.so.12 {};\nlibcudart.so.13 {};\n")
            .expect("write amda_cuda.ver");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            script_path.display()
        );
        println!(
            "cargo:rustc-link-arg-tests=-Wl,--version-script={}",
            script_path.display()
        );
    } else {
        fs::write(&symver_rs, "").expect("write empty symver.rs");
    }
}
