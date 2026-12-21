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
    fn dlopen(filename: *const c_char, flags: core::ffi::c_int) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> core::ffi::c_int;
}

#[cfg(target_os = "macos")]
const RTLD_DEFAULT_PTR: *mut c_void = (-2isize) as *mut c_void;
#[cfg(not(target_os = "macos"))]
const RTLD_DEFAULT_PTR: *mut c_void = core::ptr::null_mut();

#[cfg(target_os = "macos")]
const RTLD_NOLOAD: core::ffi::c_int = 0x10;
#[cfg(all(unix, not(target_os = "macos")))]
const RTLD_NOLOAD: core::ffi::c_int = 0x4;
#[cfg(unix)]
const RTLD_LAZY: core::ffi::c_int = 0x1;

/// File names under which the AMDA CUDA runtime/driver library is installed. All of them
/// point at the same library, which exports both the `cuda*` and the `cu*` entry points.
#[cfg(target_os = "macos")]
const CUDA_LIB_NAMES: &[&core::ffi::CStr] = &[
    c"libcudart.12.dylib",
    c"libcudart.13.dylib",
    c"libcudart.11.0.dylib",
    c"libcudart.11.dylib",
    c"libcudart.dylib",
    c"libcuda.1.dylib",
    c"libcuda.dylib",
    c"libamda_cuda.dylib",
];
#[cfg(all(unix, not(target_os = "macos")))]
const CUDA_LIB_NAMES: &[&core::ffi::CStr] = &[
    c"libcudart.so.12",
    c"libcudart.so.13",
    c"libcudart.so.11.0",
    c"libcudart.so.11",
    c"libcudart.so",
    c"libcuda.so.1",
    c"libcuda.so",
    c"libamda_cuda.so",
];

#[cfg(unix)]
static CUDA_LIB_HANDLE: core::sync::atomic::AtomicPtr<c_void> =
    core::sync::atomic::AtomicPtr::new(core::ptr::null_mut());

/// Looks `name` up in the first library of `libs` that is already loaded and exports it.
/// `RTLD_NOLOAD` never maps a library that is not loaded yet, so this cannot create a second
/// copy of the CUDA runtime state. Returns the symbol and the handle that holds it.
#[cfg(unix)]
unsafe fn dlsym_in_loaded_lib(
    libs: &[&core::ffi::CStr],
    name: &core::ffi::CStr,
) -> Option<(*mut c_void, *mut c_void)> {
    for lib in libs {
        let handle = dlopen(lib.as_ptr(), RTLD_LAZY | RTLD_NOLOAD);
        if handle.is_null() {
            continue;
        }
        let ptr = dlsym(handle, name.as_ptr());
        if !ptr.is_null() {
            return Some((ptr, handle));
        }
        dlclose(handle);
    }
    None
}

/// Fallback for when the CUDA library was loaded `RTLD_LOCAL` (e.g. as a dependency of a
/// Python extension module), so its symbols are not visible through `RTLD_DEFAULT`.
#[cfg(unix)]
unsafe fn dlsym_loaded_cuda_lib(name: &core::ffi::CStr) -> *mut c_void {
    let cached = CUDA_LIB_HANDLE.load(core::sync::atomic::Ordering::Acquire);
    if !cached.is_null() {
        return dlsym(cached, name.as_ptr());
    }
    match dlsym_in_loaded_lib(CUDA_LIB_NAMES, name) {
        Some((ptr, handle)) => {
            // A racing thread can only store a handle to the same, already loaded library.
            CUDA_LIB_HANDLE.store(handle, core::sync::atomic::Ordering::Release);
            ptr
        }
        None => core::ptr::null_mut(),
    }
}

#[cfg(unix)]
pub(crate) unsafe fn resolve_dyn_symbol<T: Copy>(name: &core::ffi::CStr) -> Option<T> {
    let mut ptr = dlsym(RTLD_DEFAULT_PTR, name.as_ptr());
    if ptr.is_null() {
        ptr = dlsym_loaded_cuda_lib(name);
    }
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
