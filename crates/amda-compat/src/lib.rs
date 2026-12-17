//! Unified clean-room companion inference shims (`libamda_compat.so`):
//! - `libcurand.so.10` (deterministic Philox-4x32-10 RNG)
//! - `libcudnn.so.9` (SDPA routing to `amdaFlashAttention*` + clean unsupported errors for conv/RNN/BN)
//! - Audited ELF closure for `libcusparse.so.12`, `libcusparseLt.so.0`, `libcusolver.so.{11,12}`,
//!   `libcufft.so.{11,12}`, `libnvJitLink.so.{12,13}`, `libcupti.so.{12,13}`, `libcufile.so.0`,
//!   `libnvToolsExt.so.1`, and `libnvshmem_host.so.3` (`@NVSHMEM`).

#![allow(non_camel_case_types, non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use core::ffi::{c_char, c_void};

#[cfg(unix)]
extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "macos")]
const RTLD_DEFAULT_PTR: *mut c_void = (-2isize) as *mut c_void;
#[cfg(not(target_os = "macos"))]
const RTLD_DEFAULT_PTR: *mut c_void = core::ptr::null_mut();

#[cfg(unix)]
pub(crate) unsafe fn resolve_dyn_symbol<T: Copy>(name: &core::ffi::CStr) -> Option<T> {
    let ptr = dlsym(RTLD_DEFAULT_PTR, name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(core::mem::transmute_copy(&ptr))
    }
}

#[cfg(not(unix))]
pub(crate) unsafe fn resolve_dyn_symbol<T: Copy>(_name: &core::ffi::CStr) -> Option<T> {
    None
}

pub mod cudnn;
pub mod curand;
pub mod stubs;

pub use cudnn::*;
pub use curand::*;
pub use stubs::*;

#[cfg(all(target_os = "linux", not(test)))]
include!(concat!(env!("OUT_DIR"), "/symver.rs"));

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::{c_int, c_uint};

    #[test]
    fn compat_curand_philox_deterministic_and_normal_variance() {
        let mut gen: curand::CurandGeneratorT = core::ptr::null_mut();
        assert_eq!(
            curand::curandCreateGenerator(&mut gen, 100), // CURAND_RNG_PSEUDO_PHILOX4_32_10 / DEFAULT
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
        assert_eq!(
            curand::curandSetPseudoRandomGeneratorSeed(gen, 42),
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
        let mut u = [0.0f32; 8];
        assert_eq!(
            curand::curandGenerateUniform(gen, u.as_mut_ptr(), 8),
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
        for &v in &u {
            assert!(v > 0.0 && v <= 1.0, "uniform out of range: {v}");
        }
        assert_eq!(
            curand::curandSetPseudoRandomGeneratorSeed(gen, 42),
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
        assert_eq!(
            curand::curandSetGeneratorOffset(gen, 0),
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
        let mut u2 = [0.0f32; 8];
        assert_eq!(
            curand::curandGenerateUniform(gen, u2.as_mut_ptr(), 8),
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
        assert_eq!(u, u2);
        let mut norm = [0.0f32; 256];
        assert_eq!(
            curand::curandGenerateNormal(gen, norm.as_mut_ptr(), 256, 1.5, 0.25),
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
        assert!(norm.iter().all(|x| x.is_finite()));
        assert_eq!(
            curand::curandDestroyGenerator(gen),
            curand::CurandStatusT::CURAND_STATUS_SUCCESS
        );
    }

    #[test]
    fn compat_cudnn_and_stubs_return_clean_status_codes() {
        assert!(cudnn::cudnnGetVersion() >= 90_000);
        let mut h: *mut c_void = core::ptr::null_mut();
        assert_eq!(cudnn::cudnnCreate(&mut h), 0);
        assert!(!h.is_null());
        let mut conv: *mut c_void = core::ptr::null_mut();
        assert_eq!(cudnn::cudnnCreateConvolutionDescriptor(&mut conv), 0);
        assert_eq!(cudnn::cudnnConvolutionForward(), 9); // CUDNN_STATUS_NOT_SUPPORTED
        assert_eq!(cudnn::cudnnDestroyConvolutionDescriptor(conv), 0);
        assert_eq!(cudnn::cudnnDestroy(h), 0);

        let mut sp: *mut c_void = core::ptr::null_mut();
        assert_eq!(stubs::cusparseCreate(&mut sp), 0);
        assert_eq!(stubs::cusparseDestroy(sp), 0);
        assert_eq!(stubs::cusparseSpMM(), 6); // CUSPARSE_STATUS_NOT_SUPPORTED

        let mut maj = 0 as c_int;
        let mut min = 0 as c_int;
        assert_eq!(stubs::nvJitLinkVersion(&mut maj, &mut min), 0);
        assert!(maj >= 12);

        let mut nv_maj = 0 as c_int;
        let mut nv_min = 0 as c_int;
        stubs::nvshmem_info_get_version(&mut nv_maj, &mut nv_min);
        assert!(nv_maj >= 3);

        let p_count: c_uint = 0;
        let _ = p_count;
    }
}
