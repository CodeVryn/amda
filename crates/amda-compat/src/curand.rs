//! Clean-room `libcurand.so.10` backed by deterministic Philox-4x32-10 PRNG.

use crate::resolve_dyn_symbol;
use core::ffi::{c_double, c_float, c_int, c_uint, c_ulonglong, c_void};
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub type CurandGeneratorT = *mut c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CurandStatusT {
    CURAND_STATUS_SUCCESS = 0,
    CURAND_STATUS_VERSION_MISMATCH = 100,
    CURAND_STATUS_NOT_INITIALIZED = 101,
    CURAND_STATUS_ALLOCATION_FAILED = 102,
    CURAND_STATUS_TYPE_ERROR = 103,
    CURAND_STATUS_OUT_OF_RANGE = 104,
    CURAND_STATUS_LENGTH_NOT_MULTIPLE = 105,
    CURAND_STATUS_LAUNCH_FAILURE = 201,
    CURAND_STATUS_INTERNAL_ERROR = 999,
}

#[derive(Clone, Copy)]
struct GeneratorState {
    _rng_type: c_int,
    seed: u64,
    offset: u64,
    stream: *mut c_void,
}

unsafe impl Send for GeneratorState {}

static NEXT_GEN: AtomicUsize = AtomicUsize::new(0xA100);
static GENS: OnceLock<Mutex<HashMap<usize, GeneratorState>>> = OnceLock::new();

fn gens() -> &'static Mutex<HashMap<usize, GeneratorState>> {
    GENS.get_or_init(|| Mutex::new(HashMap::new()))
}

const PHILOX_M0: u64 = 0xD251_1F53;
const PHILOX_M1: u64 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

fn philox4x32_10(ctr: [u32; 4], key: u64) -> [u32; 4] {
    let mut c = ctr;
    let mut k0 = (key & 0xFFFF_FFFF) as u32;
    let mut k1 = (key >> 32) as u32;
    for _ in 0..10 {
        let p0 = u64::from(c[0]) * PHILOX_M0;
        let p1 = u64::from(c[2]) * PHILOX_M1;
        let hi0 = (p0 >> 32) as u32;
        let lo0 = (p0 & 0xFFFF_FFFF) as u32;
        let hi1 = (p1 >> 32) as u32;
        let lo1 = (p1 & 0xFFFF_FFFF) as u32;
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0];
        k0 = k0.wrapping_add(PHILOX_W0);
        k1 = k1.wrapping_add(PHILOX_W1);
    }
    c
}

fn fill_output_ptr<T: Copy>(dst: *mut T, data: &[T]) -> CurandStatusT {
    if data.is_empty() {
        return CurandStatusT::CURAND_STATUS_SUCCESS;
    }
    let bytes = core::mem::size_of_val(data);
    unsafe {
        if let Some(cu_pga) =
            resolve_dyn_symbol::<extern "C" fn(*mut c_void, c_int, u64) -> c_int>(
                c"cuPointerGetAttribute",
            )
        {
            let mut mem_type: c_uint = 0;
            if cu_pga(
                (&mut mem_type as *mut c_uint).cast(),
                2,
                dst as u64,
            ) == 0
                && mem_type == 2
            {
                if let Some(cu_htod) =
                    resolve_dyn_symbol::<extern "C" fn(u64, *const c_void, usize) -> c_int>(
                        c"cuMemcpyHtoD_v2",
                    )
                {
                    if cu_htod(dst as u64, data.as_ptr().cast(), bytes) == 0 {
                        return CurandStatusT::CURAND_STATUS_SUCCESS;
                    }
                    return CurandStatusT::CURAND_STATUS_LAUNCH_FAILURE;
                }
            }
        }
        core::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
    }
    CurandStatusT::CURAND_STATUS_SUCCESS
}

fn next_words(generator: CurandGeneratorT, count: usize) -> Result<Vec<u32>, CurandStatusT> {
    if generator.is_null() {
        return Err(CurandStatusT::CURAND_STATUS_NOT_INITIALIZED);
    }
    let mut map = gens().lock().expect("curand gens lock");
    let st = map
        .get_mut(&(generator as usize))
        .ok_or(CurandStatusT::CURAND_STATUS_NOT_INITIALIZED)?;
    let seed = st.seed;
    let base = st.offset;
    let blocks = count.div_ceil(4);
    st.offset = st.offset.wrapping_add(blocks as u64);
    let _ = st.stream;
    drop(map);

    let mut out = Vec::with_capacity(blocks * 4);
    for i in 0..blocks {
        let seq = base.wrapping_add(i as u64);
        let ctr = [
            (seq & 0xFFFF_FFFF) as u32,
            (seq >> 32) as u32,
            0x243F_6A88,
            0x85A3_08D3,
        ];
        out.extend_from_slice(&philox4x32_10(ctr, seed));
    }
    out.truncate(count);
    Ok(out)
}

#[inline]
fn u32_to_uniform_f32(w: u32) -> f32 {
    // `(0, 1]` open-left interval consistent with cuRAND uniform convention.
    let v = (w as f64 + 1.0) / (u32::MAX as f64 + 2.0);
    v as f32
}

#[inline]
fn u64_to_uniform_f64(w0: u32, w1: u32) -> f64 {
    let bits = (u64::from(w1) << 32) | u64::from(w0);
    let top53 = bits >> 11;
    (top53 as f64 + 0.5) / ((1u64 << 53) as f64)
}

#[no_mangle]
pub extern "C" fn curandGetVersion(version: *mut c_int) -> CurandStatusT {
    if version.is_null() {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    unsafe {
        *version = 10307;
    }
    CurandStatusT::CURAND_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn curandCreateGenerator(
    generator: *mut CurandGeneratorT,
    rng_type: c_int,
) -> CurandStatusT {
    if generator.is_null() {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    }
    let id = NEXT_GEN.fetch_add(1, Ordering::Relaxed);
    gens().lock().expect("curand gens lock").insert(
        id,
        GeneratorState {
            _rng_type: rng_type,
            seed: 0,
            offset: 0,
            stream: core::ptr::null_mut(),
        },
    );
    unsafe {
        *generator = id as CurandGeneratorT;
    }
    CurandStatusT::CURAND_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn curandCreateGeneratorHost(
    generator: *mut CurandGeneratorT,
    rng_type: c_int,
) -> CurandStatusT {
    curandCreateGenerator(generator, rng_type)
}

#[no_mangle]
pub extern "C" fn curandDestroyGenerator(generator: CurandGeneratorT) -> CurandStatusT {
    if generator.is_null() {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    }
    if gens()
        .lock()
        .expect("curand gens lock")
        .remove(&(generator as usize))
        .is_none()
    {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    }
    CurandStatusT::CURAND_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn curandSetPseudoRandomGeneratorSeed(
    generator: CurandGeneratorT,
    seed: c_ulonglong,
) -> CurandStatusT {
    if generator.is_null() {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    }
    let mut map = gens().lock().expect("curand gens lock");
    let Some(st) = map.get_mut(&(generator as usize)) else {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    };
    st.seed = seed;
    CurandStatusT::CURAND_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn curandSetGeneratorOffset(
    generator: CurandGeneratorT,
    offset: c_ulonglong,
) -> CurandStatusT {
    if generator.is_null() {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    }
    let mut map = gens().lock().expect("curand gens lock");
    let Some(st) = map.get_mut(&(generator as usize)) else {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    };
    st.offset = offset;
    CurandStatusT::CURAND_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn curandSetStream(
    generator: CurandGeneratorT,
    stream: *mut c_void,
) -> CurandStatusT {
    if generator.is_null() {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    }
    let mut map = gens().lock().expect("curand gens lock");
    let Some(st) = map.get_mut(&(generator as usize)) else {
        return CurandStatusT::CURAND_STATUS_NOT_INITIALIZED;
    };
    st.stream = stream;
    CurandStatusT::CURAND_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn curandGenerate(
    generator: CurandGeneratorT,
    outputPtr: *mut c_uint,
    num: usize,
) -> CurandStatusT {
    if outputPtr.is_null() && num > 0 {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    match next_words(generator, num) {
        Ok(words) => fill_output_ptr(outputPtr, &words),
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn curandGenerateLongLong(
    generator: CurandGeneratorT,
    outputPtr: *mut c_ulonglong,
    num: usize,
) -> CurandStatusT {
    if outputPtr.is_null() && num > 0 {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    match next_words(generator, num * 2) {
        Ok(words) => {
            let out: Vec<u64> = words
                .chunks_exact(2)
                .map(|c| (u64::from(c[1]) << 32) | u64::from(c[0]))
                .collect();
            fill_output_ptr(outputPtr, &out)
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn curandGenerateUniform(
    generator: CurandGeneratorT,
    outputPtr: *mut c_float,
    num: usize,
) -> CurandStatusT {
    if outputPtr.is_null() && num > 0 {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    match next_words(generator, num) {
        Ok(words) => {
            let vals: Vec<f32> = words.into_iter().map(u32_to_uniform_f32).collect();
            fill_output_ptr(outputPtr, &vals)
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn curandGenerateUniformDouble(
    generator: CurandGeneratorT,
    outputPtr: *mut c_double,
    num: usize,
) -> CurandStatusT {
    if outputPtr.is_null() && num > 0 {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    match next_words(generator, num * 2) {
        Ok(words) => {
            let vals: Vec<f64> = words
                .chunks_exact(2)
                .map(|c| u64_to_uniform_f64(c[0], c[1]))
                .collect();
            fill_output_ptr(outputPtr, &vals)
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn curandGenerateNormal(
    generator: CurandGeneratorT,
    outputPtr: *mut c_float,
    n: usize,
    mean: c_float,
    stddev: c_float,
) -> CurandStatusT {
    if !n.is_multiple_of(2) {
        return CurandStatusT::CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    }
    if outputPtr.is_null() && n > 0 {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    match next_words(generator, n) {
        Ok(words) => {
            let mut vals = Vec::with_capacity(n);
            for pair in words.chunks_exact(2) {
                let u1 = (u32_to_uniform_f32(pair[0]) as f64).max(1e-12);
                let u2 = u32_to_uniform_f32(pair[1]) as f64;
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = TAU * u2;
                vals.push((mean as f64 + stddev as f64 * r * theta.cos()) as f32);
                vals.push((mean as f64 + stddev as f64 * r * theta.sin()) as f32);
            }
            fill_output_ptr(outputPtr, &vals)
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn curandGenerateNormalDouble(
    generator: CurandGeneratorT,
    outputPtr: *mut c_double,
    n: usize,
    mean: c_double,
    stddev: c_double,
) -> CurandStatusT {
    if !n.is_multiple_of(2) {
        return CurandStatusT::CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    }
    if outputPtr.is_null() && n > 0 {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    match next_words(generator, n * 2) {
        Ok(words) => {
            let mut vals = Vec::with_capacity(n);
            for quad in words.chunks_exact(4) {
                let u1 = u64_to_uniform_f64(quad[0], quad[1]).max(1e-15);
                let u2 = u64_to_uniform_f64(quad[2], quad[3]);
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = TAU * u2;
                vals.push(mean + stddev * r * theta.cos());
                vals.push(mean + stddev * r * theta.sin());
            }
            fill_output_ptr(outputPtr, &vals)
        }
        Err(e) => e,
    }
}

#[no_mangle]
pub extern "C" fn curandGenerateLogNormal(
    generator: CurandGeneratorT,
    outputPtr: *mut c_float,
    n: usize,
    mean: c_float,
    stddev: c_float,
) -> CurandStatusT {
    if !n.is_multiple_of(2) {
        return CurandStatusT::CURAND_STATUS_LENGTH_NOT_MULTIPLE;
    }
    if outputPtr.is_null() && n > 0 {
        return CurandStatusT::CURAND_STATUS_OUT_OF_RANGE;
    }
    match next_words(generator, n) {
        Ok(words) => {
            let mut vals = Vec::with_capacity(n);
            for pair in words.chunks_exact(2) {
                let u1 = (u32_to_uniform_f32(pair[0]) as f64).max(1e-12);
                let u2 = u32_to_uniform_f32(pair[1]) as f64;
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = TAU * u2;
                vals.push((mean as f64 + stddev as f64 * r * theta.cos()).exp() as f32);
                vals.push((mean as f64 + stddev as f64 * r * theta.sin()).exp() as f32);
            }
            fill_output_ptr(outputPtr, &vals)
        }
        Err(e) => e,
    }
}
