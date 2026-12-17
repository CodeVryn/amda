//! Clean-room drop-in NVRTC (`libnvrtc.so.{12,13}`) backed by AMDA's Clang CUDA frontend.

#![allow(non_camel_case_types, non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use amda_compiler::cache::sha256;
use amda_compiler::clang::{compile_cu_to_hsaco, compile_cu_to_ptx};
use amda_compiler::fatbin::build_lz4_ptx_fatbin;
use amda_compiler::ptx::parse_ptx;
use amda_elf::{parse_hsaco, IsaTarget};
use core::ffi::{c_char, c_int, CStr};
use std::collections::HashMap;
use std::env;
use std::ffi::CString;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub type NvrtcProgram = *mut core::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum NvrtcResult {
    NVRTC_SUCCESS = 0,
    NVRTC_ERROR_OUT_OF_MEMORY = 1,
    NVRTC_ERROR_PROGRAM_CREATION_FAILURE = 2,
    NVRTC_ERROR_INVALID_INPUT = 3,
    NVRTC_ERROR_INVALID_PROGRAM = 4,
    NVRTC_ERROR_INVALID_OPTION = 5,
    NVRTC_ERROR_COMPILATION = 6,
    NVRTC_ERROR_BUILTIN_OPERATION_FAILURE = 7,
    NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION = 8,
    NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION = 9,
    NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID = 10,
    NVRTC_ERROR_INTERNAL_ERROR = 11,
}

#[derive(Default)]
struct ProgramState {
    src: String,
    name: String,
    headers: Vec<(String, String)>,
    name_expressions: Vec<String>,
    lowered_names: HashMap<String, CString>,
    ptx: Option<String>,
    cubin: Option<Vec<u8>>,
    log: String,
    compiled: bool,
}

static NEXT_PROG_HANDLE: AtomicU64 = AtomicU64::new(0x5001);
static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);
static PROGRAMS: OnceLock<Mutex<HashMap<usize, ProgramState>>> = OnceLock::new();

fn programs() -> &'static Mutex<HashMap<usize, ProgramState>> {
    PROGRAMS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn nvrtc_try<F>(f: F) -> NvrtcResult
where
    F: FnOnce() -> Result<(), NvrtcResult>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => NvrtcResult::NVRTC_SUCCESS,
        Ok(Err(e)) => e,
        Err(_) => NvrtcResult::NVRTC_ERROR_INTERNAL_ERROR,
    }
}

fn cache_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("AMDA_CACHE_DIR").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir).join("nvrtc"));
    }
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("amda/nvrtc"));
    }
    env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/amda/nvrtc"))
}

fn sanitize_options(raw_opts: &[String]) -> (String, String, Vec<String>) {
    let mut cxx_std = "c++17".to_owned();
    let mut opt_level = "O3".to_owned();
    let mut extra = Vec::new();
    let mut i = 0usize;
    while i < raw_opts.len() {
        let opt = &raw_opts[i];
        if let Some(std_val) = opt.strip_prefix("--std=").or_else(|| opt.strip_prefix("-std=")) {
            cxx_std = std_val.to_owned();
        } else if matches!(opt.as_str(), "-O0" | "-O1" | "-O2" | "-O3" | "-Os") {
            opt_level = opt[1..].to_owned();
        } else if opt.starts_with("-I") || opt.starts_with("-D") || opt.starts_with("-U") {
            extra.push(opt.clone());
            if matches!(opt.as_str(), "-I" | "-D" | "-U") {
                if let Some(next) = raw_opts.get(i + 1) {
                    extra.push(next.clone());
                    i += 1;
                }
            }
        } else if matches!(opt.as_str(), "-fmad=true" | "-fmad=false") {
            extra.push(opt.clone());
        } else if opt == "-include" {
            if let Some(next) = raw_opts.get(i + 1) {
                extra.push("-include".to_owned());
                extra.push(next.clone());
                i += 1;
            }
        } else if opt == "--include-path" {
            if let Some(next) = raw_opts.get(i + 1) {
                extra.push(format!("-I{next}"));
                i += 1;
            }
        } else if let Some(inc) = opt.strip_prefix("--include-path=") {
            extra.push(format!("-I{inc}"));
        }
        // Ignore NVIDIA-specific flags like --gpu-architecture=compute_*, -default-device, etc.
        i += 1;
    }
    (cxx_std, opt_level, extra)
}

fn match_lowered_kernel_name(expr: &str, available_kernels: &[String]) -> Option<String> {
    let trimmed = expr.trim();
    if available_kernels.iter().any(|k| k == trimmed) {
        return Some(trimmed.to_owned());
    }
    // Extract base identifier/qualified path before `<` or `(`.
    let base = trimmed
        .split('<')
        .next()
        .unwrap_or(trimmed)
        .split('(')
        .next()
        .unwrap_or(trimmed)
        .trim();
    let ident = base.rsplit("::").next().unwrap_or(base).trim();
    if !ident.is_empty() {
        if let Some(found) = available_kernels.iter().find(|k| k.contains(ident)) {
            return Some(found.clone());
        }
    }
    available_kernels.first().cloned()
}

fn hex_sha256(bytes: &[u8]) -> String {
    let digest = sha256(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

struct CompiledNvrtcOutput {
    ptx: Option<String>,
    cubin: Vec<u8>,
    kernels: Vec<String>,
    log: String,
}

fn compile_cuda_source(
    src: &str,
    name: &str,
    headers: &[(String, String)],
    name_expressions: &[String],
    raw_opts: &[String],
) -> Result<CompiledNvrtcOutput, String> {
    // Check disk cache first
    let mut cache_key_input = Vec::new();
    cache_key_input.extend_from_slice(src.as_bytes());
    cache_key_input.push(0);
    for (hn, hc) in headers {
        cache_key_input.extend_from_slice(hn.as_bytes());
        cache_key_input.push(0);
        cache_key_input.extend_from_slice(hc.as_bytes());
        cache_key_input.push(0);
    }
    for o in raw_opts {
        cache_key_input.extend_from_slice(o.as_bytes());
        cache_key_input.push(0);
    }
    let key = hex_sha256(&cache_key_input);
    let cdir = cache_dir();
    if let Some(dir) = &cdir {
        let ptx_path = dir.join(format!("{key}.ptx"));
        let bin_path = dir.join(format!("{key}.bin"));
        if ptx_path.is_file() {
            if let Ok(ptx) = fs::read_to_string(&ptx_path) {
                let kernels = parse_ptx(&ptx)
                    .map(|m| m.kernels.into_iter().map(|k| k.name).collect())
                    .unwrap_or_default();
                let cubin = fs::read(&bin_path).unwrap_or_else(|_| build_lz4_ptx_fatbin(&ptx));
                return Ok(CompiledNvrtcOutput {
                    ptx: Some(ptx),
                    cubin,
                    kernels,
                    log: String::new(),
                });
            }
        } else if bin_path.is_file() {
            if let Ok(bin) = fs::read(&bin_path) {
                let kernels = parse_hsaco(&bin)
                    .map(|h| h.kernels.into_iter().map(|k| k.name).collect())
                    .unwrap_or_default();
                return Ok(CompiledNvrtcOutput {
                    ptx: None,
                    cubin: bin,
                    kernels,
                    log: String::new(),
                });
            }
        }
    }

    // Prepare temporary directory with headers + .cu source.
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = env::temp_dir().join(format!("amda_nvrtc_{}_{seq}", std::process::id()));
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("failed to create NVRTC temp dir: {e}"))?;

    for (hname, hbody) in headers {
        let rel = hname.trim_start_matches('/');
        let dest = tmp_dir.join(rel);
        if let Some(parent) = dest.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&dest, hbody.as_bytes());
    }

    // Ensure template name_expressions get instantiated if needed via explicit dummy global/instantiation?
    // Note: explicit `template` instantiation is usually already in user source or `__global__`; keep source pristine.
    let _ = name_expressions;

    let cu_fname = if name.ends_with(".cu") {
        PathBuf::from(name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("kernel.cu")
            .to_owned()
    } else {
        "kernel.cu".to_owned()
    };
    let cu_path = tmp_dir.join(cu_fname);
    fs::write(&cu_path, src.as_bytes()).map_err(|e| format!("failed writing NVRTC source: {e}"))?;

    let (cxx_std, opt_level, mut extra) = sanitize_options(raw_opts);
    extra.insert(0, format!("-I{}", tmp_dir.display()));

    let res = match compile_cu_to_ptx(&cu_path, &cxx_std, &opt_level, &extra) {
        Ok(ptx) => {
            let kernels = parse_ptx(&ptx)
                .map(|m| m.kernels.into_iter().map(|k| k.name).collect())
                .unwrap_or_default();
            let cubin = build_lz4_ptx_fatbin(&ptx);
            if let Some(dir) = &cdir {
                let _ = fs::create_dir_all(dir);
                let _ = fs::write(dir.join(format!("{key}.ptx")), ptx.as_bytes());
                let _ = fs::write(dir.join(format!("{key}.bin")), &cubin);
            }
            Ok(CompiledNvrtcOutput {
                ptx: Some(ptx),
                cubin,
                kernels,
                log: String::new(),
            })
        }
        Err(ptx_err) => {
            // If Clang lacks NVPTX backend (AMDGPU-only LLVM) compile directly to gfx942 HSACO ELF.
            let msg = ptx_err.to_string();
            if msg.contains("nvptx64") || msg.contains("No available targets") {
                match compile_cu_to_hsaco(&cu_path, IsaTarget::Gfx942, &cxx_std, &opt_level, &extra)
                {
                    Ok(hsaco) => {
                        let kernels = parse_hsaco(&hsaco)
                            .map(|h| h.kernels.into_iter().map(|k| k.name).collect())
                            .unwrap_or_default();
                        if let Some(dir) = &cdir {
                            let _ = fs::create_dir_all(dir);
                            let _ = fs::write(dir.join(format!("{key}.bin")), &hsaco);
                        }
                        Ok(CompiledNvrtcOutput {
                            ptx: None,
                            cubin: hsaco,
                            kernels,
                            log: String::new(),
                        })
                    }
                    Err(hsaco_err) => Err(hsaco_err.to_string()),
                }
            } else {
                Err(msg)
            }
        }
    };

    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

#[no_mangle]
pub extern "C" fn nvrtcVersion(major: *mut c_int, minor: *mut c_int) -> NvrtcResult {
    nvrtc_try(|| {
        if major.is_null() || minor.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        unsafe {
            *major = 12;
            *minor = 8;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcCreateProgram(
    prog: *mut NvrtcProgram,
    src: *const c_char,
    name: *const c_char,
    numHeaders: c_int,
    headers: *const *const c_char,
    includeNames: *const *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || src.is_null() || numHeaders < 0 {
            return Err(NvrtcResult::NVRTC_ERROR_PROGRAM_CREATION_FAILURE);
        }
        if numHeaders > 0 && (headers.is_null() || includeNames.is_null()) {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let src_str = unsafe { CStr::from_ptr(src) }
            .to_str()
            .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
            .to_owned();
        let name_str = if name.is_null() {
            "default_program.cu".to_owned()
        } else {
            unsafe { CStr::from_ptr(name) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
                .to_owned()
        };

        let mut hdrs = Vec::with_capacity(numHeaders as usize);
        for idx in 0..(numHeaders as usize) {
            let h_ptr = unsafe { *headers.add(idx) };
            let i_ptr = unsafe { *includeNames.add(idx) };
            if h_ptr.is_null() || i_ptr.is_null() {
                return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
            }
            let h_body = unsafe { CStr::from_ptr(h_ptr) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
                .to_owned();
            let i_name = unsafe { CStr::from_ptr(i_ptr) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
                .to_owned();
            hdrs.push((i_name, h_body));
        }

        let handle = NEXT_PROG_HANDLE.fetch_add(1, Ordering::Relaxed) as usize;
        programs().lock().expect("nvrtc lock").insert(
            handle,
            ProgramState {
                src: src_str,
                name: name_str,
                headers: hdrs,
                ..Default::default()
            },
        );
        unsafe {
            *prog = handle as NvrtcProgram;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcDestroyProgram(prog: *mut NvrtcProgram) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM);
        }
        let handle = unsafe { *prog } as usize;
        if handle == 0 {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM);
        }
        programs()
            .lock()
            .expect("nvrtc lock")
            .remove(&handle)
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        unsafe {
            *prog = core::ptr::null_mut();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcAddNameExpression(
    prog: NvrtcProgram,
    name_expression: *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || name_expression.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let expr = unsafe { CStr::from_ptr(name_expression) }
            .to_str()
            .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?
            .to_owned();
        let mut map = programs().lock().expect("nvrtc lock");
        let st = map
            .get_mut(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        if st.compiled {
            return Err(NvrtcResult::NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION);
        }
        st.name_expressions.push(expr);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcCompileProgram(
    prog: NvrtcProgram,
    numOptions: c_int,
    options: *const *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || numOptions < 0 || (numOptions > 0 && options.is_null()) {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let mut opts = Vec::with_capacity(numOptions as usize);
        for idx in 0..(numOptions as usize) {
            let ptr = unsafe { *options.add(idx) };
            if ptr.is_null() {
                return Err(NvrtcResult::NVRTC_ERROR_INVALID_OPTION);
            }
            let s = unsafe { CStr::from_ptr(ptr) }
                .to_str()
                .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_OPTION)?
                .to_owned();
            opts.push(s);
        }

        let (src, name, headers, name_exprs) = {
            let map = programs().lock().expect("nvrtc lock");
            let st = map
                .get(&(prog as usize))
                .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
            (
                st.src.clone(),
                st.name.clone(),
                st.headers.clone(),
                st.name_expressions.clone(),
            )
        };

        let result = compile_cuda_source(&src, &name, &headers, &name_exprs, &opts);
        let mut map = programs().lock().expect("nvrtc lock");
        let st = map
            .get_mut(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        st.compiled = true;
        match result {
            Ok(out) => {
                st.lowered_names.clear();
                for expr in &st.name_expressions {
                    if let Some(lowered) = match_lowered_kernel_name(expr, &out.kernels) {
                        if let Ok(cstr) = CString::new(lowered) {
                            st.lowered_names.insert(expr.clone(), cstr);
                        }
                    }
                }
                st.ptx = out.ptx;
                st.cubin = Some(out.cubin);
                st.log = out.log;
                Ok(())
            }
            Err(err_log) => {
                st.ptx = None;
                st.cubin = None;
                st.log = err_log;
                Err(NvrtcResult::NVRTC_ERROR_COMPILATION)
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetPTXSize(prog: NvrtcProgram, ptxSizeRet: *mut usize) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || ptxSizeRet.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        if let Some(ptx) = st.ptx.as_ref() {
            unsafe {
                *ptxSizeRet = ptx.len() + 1;
            }
            return Ok(());
        }
        if let Some(bin) = st.cubin.as_ref() {
            // AMDGPU-only Clang compiles directly to HSACO ELF64; expose those bytes via
            // nvrtcGetPTX{Size,} as well so callers feeding the buffer to cuModuleLoadData work.
            unsafe {
                *ptxSizeRet = bin.len() + 1;
            }
            return Ok(());
        }
        Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT)
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetPTX(prog: NvrtcProgram, ptx: *mut c_char) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || ptx.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        let payload = if let Some(src_ptx) = st.ptx.as_ref() {
            src_ptx.as_bytes()
        } else if let Some(bin) = st.cubin.as_ref() {
            bin.as_slice()
        } else {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        };
        unsafe {
            core::ptr::copy_nonoverlapping(payload.as_ptr(), ptx as *mut u8, payload.len());
            *ptx.add(payload.len()) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetCUBINSize(prog: NvrtcProgram, cubinSizeRet: *mut usize) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || cubinSizeRet.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        let Some(bin) = st.cubin.as_ref() else {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        };
        unsafe {
            *cubinSizeRet = bin.len();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetCUBIN(prog: NvrtcProgram, cubin: *mut c_char) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || cubin.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        let Some(bin) = st.cubin.as_ref() else {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        };
        unsafe {
            core::ptr::copy_nonoverlapping(bin.as_ptr(), cubin as *mut u8, bin.len());
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetProgramLogSize(
    prog: NvrtcProgram,
    logSizeRet: *mut usize,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || logSizeRet.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        unsafe {
            *logSizeRet = st.log.len() + 1;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetProgramLog(prog: NvrtcProgram, log: *mut c_char) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || log.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        unsafe {
            core::ptr::copy_nonoverlapping(st.log.as_ptr(), log as *mut u8, st.log.len());
            *log.add(st.log.len()) = 0;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetLoweredName(
    prog: NvrtcProgram,
    name_expression: *const c_char,
    lowered_name: *mut *const c_char,
) -> NvrtcResult {
    nvrtc_try(|| {
        if prog.is_null() || name_expression.is_null() || lowered_name.is_null() {
            return Err(NvrtcResult::NVRTC_ERROR_INVALID_INPUT);
        }
        let expr = unsafe { CStr::from_ptr(name_expression) }
            .to_str()
            .map_err(|_| NvrtcResult::NVRTC_ERROR_INVALID_INPUT)?;
        let map = programs().lock().expect("nvrtc lock");
        let st = map
            .get(&(prog as usize))
            .ok_or(NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM)?;
        if !st.compiled {
            return Err(NvrtcResult::NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION);
        }
        let cstr = st
            .lowered_names
            .get(expr)
            .ok_or(NvrtcResult::NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID)?;
        unsafe {
            *lowered_name = cstr.as_ptr();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn nvrtcGetErrorString(result: NvrtcResult) -> *const c_char {
    let msg: &'static [u8] = match result {
        NvrtcResult::NVRTC_SUCCESS => b"NVRTC_SUCCESS\0",
        NvrtcResult::NVRTC_ERROR_OUT_OF_MEMORY => b"NVRTC_ERROR_OUT_OF_MEMORY\0",
        NvrtcResult::NVRTC_ERROR_PROGRAM_CREATION_FAILURE => {
            b"NVRTC_ERROR_PROGRAM_CREATION_FAILURE\0"
        }
        NvrtcResult::NVRTC_ERROR_INVALID_INPUT => b"NVRTC_ERROR_INVALID_INPUT\0",
        NvrtcResult::NVRTC_ERROR_INVALID_PROGRAM => b"NVRTC_ERROR_INVALID_PROGRAM\0",
        NvrtcResult::NVRTC_ERROR_INVALID_OPTION => b"NVRTC_ERROR_INVALID_OPTION\0",
        NvrtcResult::NVRTC_ERROR_COMPILATION => b"NVRTC_ERROR_COMPILATION\0",
        NvrtcResult::NVRTC_ERROR_BUILTIN_OPERATION_FAILURE => {
            b"NVRTC_ERROR_BUILTIN_OPERATION_FAILURE\0"
        }
        NvrtcResult::NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION => {
            b"NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION\0"
        }
        NvrtcResult::NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION => {
            b"NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION\0"
        }
        NvrtcResult::NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID => {
            b"NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID\0"
        }
        NvrtcResult::NVRTC_ERROR_INTERNAL_ERROR => b"NVRTC_ERROR_INTERNAL_ERROR\0",
    };
    msg.as_ptr() as *const c_char
}

#[cfg(all(target_os = "linux", not(test)))]
include!(concat!(env!("OUT_DIR"), "/symver.rs"));

#[cfg(test)]
mod tests {
    use super::*;
    use amda_compiler::llvm_toolchain::LlvmToolchain;

    #[test]
    fn nvrtc_version_error_and_program_lifecycle() {
        let mut maj = 0;
        let mut min = 0;
        assert_eq!(nvrtcVersion(&mut maj, &mut min), NvrtcResult::NVRTC_SUCCESS);
        assert_eq!((maj, min), (12, 8));

        let err_str = unsafe { CStr::from_ptr(nvrtcGetErrorString(NvrtcResult::NVRTC_SUCCESS)) };
        assert_eq!(err_str.to_str().unwrap(), "NVRTC_SUCCESS");

        let src = CString::new(
            "#include \"helper.cuh\"\nextern \"C\" __global__ void saxpy(float a, float* x) { x[0] = add1(a); }\n",
        )
        .unwrap();
        let name = CString::new("saxpy.cu").unwrap();
        let hdr_body = CString::new("__device__ float add1(float v) { return v + 1.0f; }\n").unwrap();
        let hdr_name = CString::new("helper.cuh").unwrap();
        let headers = [hdr_body.as_ptr()];
        let inc_names = [hdr_name.as_ptr()];
        let expr = CString::new("saxpy").unwrap();

        let mut prog: NvrtcProgram = core::ptr::null_mut();
        assert_eq!(
            nvrtcCreateProgram(&mut prog, src.as_ptr(), name.as_ptr(), 1, headers.as_ptr(), inc_names.as_ptr()),
            NvrtcResult::NVRTC_SUCCESS
        );
        assert_eq!(
            nvrtcAddNameExpression(prog, expr.as_ptr()),
            NvrtcResult::NVRTC_SUCCESS
        );

        let mut lowered_before: *const c_char = core::ptr::null();
        assert_eq!(
            nvrtcGetLoweredName(prog, expr.as_ptr(), &mut lowered_before),
            NvrtcResult::NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION
        );

        if LlvmToolchain::discover().has_codegen_tools() {
            let opt = CString::new("--std=c++17").unwrap();
            let opts = [opt.as_ptr()];
            let rc = nvrtcCompileProgram(prog, 1, opts.as_ptr());
            let mut log_sz = 0usize;
            assert_eq!(nvrtcGetProgramLogSize(prog, &mut log_sz), NvrtcResult::NVRTC_SUCCESS);
            let mut log_buf = vec![0u8; log_sz.max(1)];
            assert_eq!(
                nvrtcGetProgramLog(prog, log_buf.as_mut_ptr() as *mut c_char),
                NvrtcResult::NVRTC_SUCCESS
            );
            assert_eq!(
                rc,
                NvrtcResult::NVRTC_SUCCESS,
                "nvrtcCompileProgram log: {}",
                String::from_utf8_lossy(&log_buf)
            );
            let mut cubin_sz = 0usize;
            assert_eq!(nvrtcGetCUBINSize(prog, &mut cubin_sz), NvrtcResult::NVRTC_SUCCESS);
            assert!(cubin_sz > 0);
            let mut ptx_sz = 0usize;
            assert_eq!(nvrtcGetPTXSize(prog, &mut ptx_sz), NvrtcResult::NVRTC_SUCCESS);
            assert!(ptx_sz > 1);
            let mut ptx_buf = vec![0u8; ptx_sz];
            assert_eq!(
                nvrtcGetPTX(prog, ptx_buf.as_mut_ptr() as *mut c_char),
                NvrtcResult::NVRTC_SUCCESS
            );
            assert_eq!(*ptx_buf.last().unwrap(), 0);
            let mut lowered: *const c_char = core::ptr::null();
            assert_eq!(
                nvrtcGetLoweredName(prog, expr.as_ptr(), &mut lowered),
                NvrtcResult::NVRTC_SUCCESS
            );
            let lowered_str = unsafe { CStr::from_ptr(lowered) }.to_str().unwrap();
            assert!(lowered_str.contains("saxpy"));
        } else {
            let rc = nvrtcCompileProgram(prog, 0, core::ptr::null());
            assert_eq!(rc, NvrtcResult::NVRTC_ERROR_COMPILATION);
            let mut log_sz = 0usize;
            assert_eq!(nvrtcGetProgramLogSize(prog, &mut log_sz), NvrtcResult::NVRTC_SUCCESS);
            assert!(log_sz > 1);
        }

        assert_eq!(
            nvrtcAddNameExpression(prog, expr.as_ptr()),
            NvrtcResult::NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION
        );
        assert_eq!(nvrtcDestroyProgram(&mut prog), NvrtcResult::NVRTC_SUCCESS);
        assert!(prog.is_null());
    }
}
