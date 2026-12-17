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
        if name.starts_with("cublas") {
            out.push(name);
        }
    }
    let macro_needle = "cublas_not_supported!(";
    let mut mrest = src;
    while let Some(pos) = mrest.find(macro_needle) {
        mrest = &mrest[pos + macro_needle.len()..];
        if let Some(end) = mrest.find(");") {
            let block = &mrest[..end];
            for tok in block.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                if tok.starts_with("cublas") {
                    out.push(tok.to_owned());
                }
            }
            mrest = &mrest[end..];
        } else {
            break;
        }
    }
    out.sort();
    out.dedup();
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=src/aten_blas.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let symver_rs = out_dir.join("symver.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let lib_src =
            fs::read_to_string(manifest_dir.join("src/lib.rs")).expect("read src/lib.rs");
        let aten_src = fs::read_to_string(manifest_dir.join("src/aten_blas.rs"))
            .expect("read src/aten_blas.rs");
        let mut syms = extract_extern_c_fns(&lib_src);
        syms.extend(extract_extern_c_fns(&aten_src));
        syms.sort();
        syms.dedup();

        let mut asm_lines = String::from("core::arch::global_asm!(\n");
        for sym in &syms {
            let (v12, v13) = if sym.starts_with("cublasLt") {
                ("libcublasLt.so.12", "libcublasLt.so.13")
            } else {
                ("libcublas.so.12", "libcublas.so.13")
            };
            asm_lines.push_str(&format!(
                "    \".symver {sym}, {sym}@{v13}\",\n\
                 \x20   \".symver {sym}, {sym}@@{v12}, remove\",\n"
            ));
        }
        asm_lines.push_str(");\n");
        fs::write(&symver_rs, asm_lines).expect("write symver.rs");

        let script_path = out_dir.join("amda_cublas.ver");
        fs::write(
            &script_path,
            "libcudart.so.12 {};\nlibcudart.so.13 {};\nlibcublas.so.12 {};\nlibcublas.so.13 {};\nlibcublasLt.so.12 {};\nlibcublasLt.so.13 {};\n",
        )
        .expect("write amda_cublas.ver");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            script_path.display()
        );
    } else {
        fs::write(&symver_rs, "").expect("write empty symver.rs");
    }
}
