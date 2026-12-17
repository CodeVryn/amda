use std::env;
use std::fs;
use std::path::PathBuf;

const NVRTC_EXPORTS: &[&str] = &[
    "nvrtcAddNameExpression",
    "nvrtcCompileProgram",
    "nvrtcCreateProgram",
    "nvrtcDestroyProgram",
    "nvrtcGetCUBIN",
    "nvrtcGetCUBINSize",
    "nvrtcGetErrorString",
    "nvrtcGetLoweredName",
    "nvrtcGetPTX",
    "nvrtcGetPTXSize",
    "nvrtcGetProgramLog",
    "nvrtcGetProgramLogSize",
    "nvrtcVersion",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/lib.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set"));
    let symver_rs = out_dir.join("symver.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        let mut asm_lines = String::from("core::arch::global_asm!(\n");
        for &sym in NVRTC_EXPORTS {
            asm_lines.push_str(&format!(
                "    \".symver {sym}, {sym}@libnvrtc.so.13\",\n\
                 \x20   \".symver {sym}, {sym}@@libnvrtc.so.12, remove\",\n"
            ));
        }
        asm_lines.push_str(");\n");
        fs::write(&symver_rs, asm_lines).expect("write symver.rs");

        let script_path = out_dir.join("amda_nvrtc.ver");
        fs::write(&script_path, "libnvrtc.so.12 {};\nlibnvrtc.so.13 {};\n")
            .expect("write amda_nvrtc.ver");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            script_path.display()
        );
    } else {
        fs::write(&symver_rs, "").expect("write empty symver.rs");
    }
}
