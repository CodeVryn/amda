use std::env;
use std::fs;
use std::path::PathBuf;

fn collect_exports(src: &str, macro_name: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    let needle = "pub extern \"C\" fn ";
    let mut rest = src;
    while let Some(pos) = rest.find(needle) {
        rest = &rest[pos + needle.len()..];
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            out.push(name);
        }
    }
    if let Some(mname) = macro_name {
        let mneedle = format!("{mname}!(");
        let mut mrest = src;
        while let Some(pos) = mrest.find(&mneedle) {
            mrest = &mrest[pos + mneedle.len()..];
            if let Some(end) = mrest.find(");") {
                for line in mrest[..end].lines() {
                    let code = line.split("//").next().unwrap_or("");
                    for tok in code.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                        if tok.starts_with("curand")
                            || tok.starts_with("cudnn")
                            || tok.starts_with("cusparse")
                            || tok.starts_with("cusolver")
                            || tok.starts_with("cufft")
                            || tok.starts_with("nvJitLink")
                            || tok.starts_with("cupti")
                            || tok.starts_with("cuFile")
                            || tok.starts_with("nvtx")
                            || tok.starts_with("nvshmem")
                        {
                            out.push(tok.to_owned());
                        }
                    }
                }
                mrest = &mrest[end..];
            } else {
                break;
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/curand.rs");
    println!("cargo:rerun-if-changed=src/cudnn.rs");
    println!("cargo:rerun-if-changed=src/stubs.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let symver_rs = out_dir.join("symver.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let curand_src = fs::read_to_string(manifest_dir.join("src/curand.rs")).unwrap();
        let cudnn_src = fs::read_to_string(manifest_dir.join("src/cudnn.rs")).unwrap();
        let stubs_src = fs::read_to_string(manifest_dir.join("src/stubs.rs")).unwrap();

        let mut all_syms = Vec::new();
        all_syms.extend(collect_exports(&curand_src, None));
        all_syms.extend(collect_exports(&cudnn_src, Some("cudnn_not_supported")));
        all_syms.extend(collect_exports(&stubs_src, Some("compat_status_stubs")));
        all_syms.sort();
        all_syms.dedup();

        let mut asm_lines = String::from("core::arch::global_asm!(\n");
        for sym in &all_syms {
            if sym.starts_with("curand") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@@libcurand.so.10, remove\",\n"
                ));
            } else if sym.starts_with("cudnn") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@@libcudnn.so.9, remove\",\n"
                ));
            } else if sym.starts_with("cusparseLt") {
                // unversioned
            } else if sym.starts_with("cusparse") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@@libcusparse.so.12, remove\",\n"
                ));
            } else if sym.starts_with("cusolver") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@libcusolver.so.12\",\n\
                     \x20   \".symver {sym}, {sym}@@libcusolver.so.11, remove\",\n"
                ));
            } else if sym.starts_with("cufft") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@libcufft.so.12\",\n\
                     \x20   \".symver {sym}, {sym}@@libcufft.so.11, remove\",\n"
                ));
            } else if sym.starts_with("nvJitLink") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@libnvJitLink.so.13\",\n\
                     \x20   \".symver {sym}, {sym}@@libnvJitLink.so.12, remove\",\n"
                ));
            } else if sym.starts_with("cupti") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@libcupti.so.13\",\n\
                     \x20   \".symver {sym}, {sym}@@libcupti.so.12, remove\",\n"
                ));
            } else if sym == "nvshmem_init" {
                // unversioned in libtorch_nvshmem.so
            } else if sym.starts_with("nvshmem") {
                asm_lines.push_str(&format!(
                    "    \".symver {sym}, {sym}@@NVSHMEM, remove\",\n"
                ));
            }
        }
        asm_lines.push_str(");\n");
        fs::write(&symver_rs, asm_lines).expect("write symver.rs");

        let script_path = out_dir.join("amda_compat.ver");
        fs::write(
            &script_path,
            concat!(
                "libcurand.so.10 {};\n",
                "libcudnn.so.9 {};\n",
                "libcusparse.so.12 {};\n",
                "libcusolver.so.11 {};\n",
                "libcusolver.so.12 {};\n",
                "libcufft.so.11 {};\n",
                "libcufft.so.12 {};\n",
                "libnvJitLink.so.12 {};\n",
                "libnvJitLink.so.13 {};\n",
                "libcupti.so.12 {};\n",
                "libcupti.so.13 {};\n",
                "NVSHMEM {};\n",
            ),
        )
        .expect("write amda_compat.ver");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            script_path.display()
        );
    } else {
        fs::write(&symver_rs, "").expect("write empty symver.rs");
    }
}
