//! Drop-in cuBLAS (`cublas*`) C ABI library backed by real AMDA GPU GEMM kernels.

#![allow(non_camel_case_types, non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

pub mod fast_kernels;
pub mod kernels;

use crate::kernels::GEMM_KERNELS_PTX;
use core::ffi::{c_char, c_int, c_longlong, c_uint, c_void};
use std::collections::HashMap;
use std::ffi::CString;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, OnceLock};

pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CudaStreamT = *mut c_void;
pub type CUdeviceptr = u64;

const CUDA_SUCCESS: c_int = 0;

/// Explicit CUDA Driver/Runtime dispatch table for static Rust linkers without `-rdynamic`.
#[derive(Clone, Copy)]
pub struct CudaDispatchTable {
    pub cuda_set_device: extern "C" fn(c_int) -> c_int,
    pub cu_ctx_get_current: extern "C" fn(*mut CUcontext) -> c_int,
    pub cu_module_load_data: extern "C" fn(*mut CUmodule, *const c_void) -> c_int,
    pub cu_module_get_function:
        extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> c_int,
    pub cu_module_unload: extern "C" fn(CUmodule) -> c_int,
    pub cu_launch_kernel: extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int,
}

static CUDA_DISPATCH: OnceLock<CudaDispatchTable> = OnceLock::new();

/// Registers host CUDA symbols when linking statically inside Rust binaries.
pub fn register_cuda_dispatch(table: CudaDispatchTable) {
    let _ = CUDA_DISPATCH.set(table);
}

#[cfg(unix)]
extern "C" {
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(target_os = "macos")]
const RTLD_DEFAULT_PTR: *mut c_void = (-2isize) as *mut c_void;
#[cfg(not(target_os = "macos"))]
const RTLD_DEFAULT_PTR: *mut c_void = core::ptr::null_mut();

#[cfg(unix)]
unsafe fn resolve_dyn_symbol<T: Copy>(name: &core::ffi::CStr) -> Option<T> {
    let ptr = dlsym(RTLD_DEFAULT_PTR, name.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(core::mem::transmute_copy(&ptr))
    }
}

#[cfg(not(unix))]
unsafe fn resolve_dyn_symbol<T: Copy>(_name: &core::ffi::CStr) -> Option<T> {
    None
}

fn resolve_cuda_api() -> Result<&'static CudaDispatchTable, CublasStatusT> {
    if let Some(tbl) = CUDA_DISPATCH.get() {
        return Ok(tbl);
    }

    unsafe {
        if let (Some(sdev), Some(gcur), Some(load), Some(gfn), Some(unld), Some(lnch)) = (
            resolve_dyn_symbol::<extern "C" fn(c_int) -> c_int>(c"cudaSetDevice"),
            resolve_dyn_symbol::<extern "C" fn(*mut CUcontext) -> c_int>(c"cuCtxGetCurrent"),
            resolve_dyn_symbol::<extern "C" fn(*mut CUmodule, *const c_void) -> c_int>(
                c"cuModuleLoadData",
            ),
            resolve_dyn_symbol::<
                extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> c_int,
            >(c"cuModuleGetFunction"),
            resolve_dyn_symbol::<extern "C" fn(CUmodule) -> c_int>(c"cuModuleUnload"),
            resolve_dyn_symbol::<
                extern "C" fn(
                    CUfunction,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    CUstream,
                    *mut *mut c_void,
                    *mut *mut c_void,
                ) -> c_int,
            >(c"cuLaunchKernel"),
        ) {
            let _ = CUDA_DISPATCH.set(CudaDispatchTable {
                cuda_set_device: sdev,
                cu_ctx_get_current: gcur,
                cu_module_load_data: load,
                cu_module_get_function: gfn,
                cu_module_unload: unld,
                cu_launch_kernel: lnch,
            });
            return CUDA_DISPATCH
                .get()
                .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
    }

    #[cfg(test)]
    {
        extern "C" fn wrap_cuda_set_device(d: c_int) -> c_int {
            amda_cuda::cudaSetDevice(d) as c_int
        }
        extern "C" fn wrap_cu_ctx_get_current(p: *mut CUcontext) -> c_int {
            amda_cuda::cuCtxGetCurrent(p) as c_int
        }
        extern "C" fn wrap_cu_module_load_data(m: *mut CUmodule, i: *const c_void) -> c_int {
            amda_cuda::cuModuleLoadData(m, i) as c_int
        }
        extern "C" fn wrap_cu_module_get_function(
            f: *mut CUfunction,
            m: CUmodule,
            n: *const c_char,
        ) -> c_int {
            amda_cuda::cuModuleGetFunction(f, m, n) as c_int
        }
        extern "C" fn wrap_cu_module_unload(m: CUmodule) -> c_int {
            amda_cuda::cuModuleUnload(m) as c_int
        }
        extern "C" fn wrap_cu_launch_kernel(
            f: CUfunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            sm: c_uint,
            st: CUstream,
            kp: *mut *mut c_void,
            ex: *mut *mut c_void,
        ) -> c_int {
            amda_cuda::cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sm, st, kp, ex) as c_int
        }
        let _ = CUDA_DISPATCH.set(CudaDispatchTable {
            cuda_set_device: wrap_cuda_set_device,
            cu_ctx_get_current: wrap_cu_ctx_get_current,
            cu_module_load_data: wrap_cu_module_load_data,
            cu_module_get_function: wrap_cu_module_get_function,
            cu_module_unload: wrap_cu_module_unload,
            cu_launch_kernel: wrap_cu_launch_kernel,
        });
        CUDA_DISPATCH
            .get()
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)
    }

    #[cfg(not(test))]
    Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)
}

const CUBLAS_VERSION: c_int = 13050;

pub type CublasHandleT = *mut c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasStatusT {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_MAPPING_ERROR = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasOperationT {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasFillModeT {
    CUBLAS_FILL_MODE_LOWER = 0,
    CUBLAS_FILL_MODE_UPPER = 1,
    CUBLAS_FILL_MODE_FULL = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasDiagTypeT {
    CUBLAS_DIAG_NON_UNIT = 0,
    CUBLAS_DIAG_UNIT = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasSideModeT {
    CUBLAS_SIDE_LEFT = 0,
    CUBLAS_SIDE_RIGHT = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasMathT {
    CUBLAS_DEFAULT_MATH = 0,
    CUBLAS_TENSOR_OP_MATH = 1,
    CUBLAS_PEDANTIC_MATH = 2,
    CUBLAS_TF32_TENSOR_OP_MATH = 3,
    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CudaDataTypeT {
    CUDA_R_32F = 0,
    CUDA_R_64F = 1,
    CUDA_R_16F = 2,
    CUDA_R_8I = 3,
    CUDA_R_16BF = 14,
    CUDA_R_8F_E4M3 = 28,
    CUDA_R_8F_E5M2 = 29,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasComputeTypeT {
    CUBLAS_COMPUTE_16F = 64,
    CUBLAS_COMPUTE_16F_PEDANTIC = 65,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC = 69,
    CUBLAS_COMPUTE_32F_FAST_16F = 74,
    CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasGemmAlgoT {
    CUBLAS_GEMM_DEFAULT = -1,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasPointerModeT {
    CUBLAS_POINTER_MODE_HOST = 0,
    CUBLAS_POINTER_MODE_DEVICE = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasAtomicsModeT {
    CUBLAS_ATOMICS_NOT_ALLOWED = 0,
    CUBLAS_ATOMICS_ALLOWED = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasLtOrderT {
    CUBLASLT_ORDER_COL = 0,
    CUBLASLT_ORDER_ROW = 1,
    CUBLASLT_ORDER_COL32 = 2,
    CUBLASLT_ORDER_COL4_4R2_8C = 3,
    CUBLASLT_ORDER_COL32_2R_4R4 = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasLtMatmulDescAttributesT {
    CUBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0,
    CUBLASLT_MATMUL_DESC_SCALE_TYPE = 1,
    CUBLASLT_MATMUL_DESC_POINTER_MODE = 2,
    CUBLASLT_MATMUL_DESC_TRANSA = 3,
    CUBLASLT_MATMUL_DESC_TRANSB = 4,
    CUBLASLT_MATMUL_DESC_TRANSC = 5,
    CUBLASLT_MATMUL_DESC_FILL_MODE = 6,
    CUBLASLT_MATMUL_DESC_EPILOGUE = 7,
    CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8,
    CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 9,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasLtMatrixLayoutAttributeT {
    CUBLASLT_MATRIX_LAYOUT_TYPE = 0,
    CUBLASLT_MATRIX_LAYOUT_ORDER = 1,
    CUBLASLT_MATRIX_LAYOUT_ROWS = 2,
    CUBLASLT_MATRIX_LAYOUT_COLS = 3,
    CUBLASLT_MATRIX_LAYOUT_LD = 4,
    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,
    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum CublasLtMatmulPreferenceAttributesT {
    CUBLASLT_MATMUL_PREF_SEARCH_MODE = 0,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1,
    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK = 2,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES = 3,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES = 4,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES = 5,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES = 6,
    CUBLASLT_MATMUL_PREF_MAX_WAVES_COUNT = 7,
    CUBLASLT_MATMUL_PREF_IMPL_MASK = 8,
}

pub type CublasLtHandleT = *mut c_void;
pub type CublasLtMatmulDescT = *mut c_void;
pub type CublasLtMatrixLayoutT = *mut c_void;
pub type CublasLtMatmulPreferenceT = *mut c_void;

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct CublasLtMatmulAlgoT {
    pub data: [u64; 8],
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct CublasLtMatmulHeuristicResultT {
    pub algo: CublasLtMatmulAlgoT,
    pub workspaceSize: usize,
    pub state: CublasStatusT,
    pub wavesCount: f32,
    pub reserved: [c_int; 4],
}

#[derive(Clone, Copy)]
struct LtMatmulDesc {
    compute_type: c_int,
    scale_type: c_int,
    pointer_mode: c_int,
    transa: CublasOperationT,
    transb: CublasOperationT,
    transc: CublasOperationT,
    /// `cublasLtEpilogue_t` (`1` = default, `2` = ReLU, `4` = bias, `6` = ReLU+bias,
    /// `32` = GELU, `36` = GELU+bias).
    epilogue: c_int,
    bias_ptr: u64,
    /// Bias `cudaDataType_t`, or `-1` to follow the D matrix type.
    bias_type: c_int,
    a_scale_ptr: u64,
    b_scale_ptr: u64,
    d_scale_ptr: u64,
    amax_d_ptr: u64,
}

#[derive(Clone, Copy)]
struct LtMatrixLayout {
    data_type: c_int,
    order: CublasLtOrderT,
    rows: u64,
    cols: u64,
    ld: i64,
    batch_count: i32,
    strided_batch_offset: i64,
}

#[derive(Clone, Copy)]
struct LtPreference {
    max_workspace_bytes: u64,
    search_mode: u32,
}

#[derive(Clone, Copy)]
struct CachedKernels {
    module: usize,
    fn_f32: usize,
    fn_f16: usize,
    fn_bf16: usize,
    fn_f32_batched_indirect: usize,
    fn_f16_batched_indirect: usize,
    fn_bf16_batched_indirect: usize,
    fn_sgemv_strided: usize,
    fn_strsm_f32: usize,
    /// Optional fast kernel module (`0` when unavailable; dispatch then uses baseline kernels).
    fast: FastKernels,
}

#[derive(Clone, Copy, Default)]
struct FastKernels {
    module: usize,
    tiled_f32: usize,
    tiled_f16: usize,
    tiled_bf16: usize,
    gemv_tn_f32: usize,
    gemv_tn_f16: usize,
    gemv_tn_bf16: usize,
    flash_ptx_f16: usize,
    /// CDNA Matrix-Core + Wave64 tile module (`0` when unavailable).
    tile_module: usize,
    tile_f16: usize,
    tile_bf16: usize,
    tile128_f16: usize,
    tile128_bf16: usize,
    tile_gemv_tn_f16: usize,
    tile_gemv_tn_bf16: usize,
    /// CDNA FlashAttention-2 MFMA + Wave64 split-KV module (`0` when unavailable).
    flash_module: usize,
    flash_mfma_f16: usize,
    flash_decode_f16: usize,
    /// Native Wave64/Wave32 + portable PTX Q4_0 GEMV modules.
    q4_native_module: usize,
    q4_native_fn: usize,
    q4_ptx_module: usize,
    q4_ptx_fn: usize,
}

/// NUL-terminated request understood by the AMDA driver's module loader.
const TILE_GEMM_MODULE_REQUEST: &str = "; AMDA_TILE_GEMM_MODULE v5\0";
const FLASH_ATTN_MODULE_REQUEST: &str = "; AMDA_FLASH_ATTN_MODULE v2\0";
const Q4_GEMV_MODULE_REQUEST: &str = "; AMDA_Q4_GEMV_MODULE v1\0";
const TILE128_MN: u32 = 128;
const TILE_GEMV_ROWS: u32 = 4;

fn use_tile128(m: u32, n: u32, batch: u32) -> bool {
    match std::env::var("AMDA_CUBLAS_TILE128").as_deref() {
        Ok("0") => return false,
        Ok("1") => return true,
        _ => {}
    }
    if m < TILE128_MN || n < TILE128_MN {
        return false;
    }
    let tiles = u64::from(m.div_ceil(TILE128_MN))
        * u64::from(n.div_ceil(TILE128_MN))
        * u64::from(batch.max(1));
    tiles >= 256
}

#[derive(Clone, Copy, Default)]
struct LoadedTileKernels {
    module: usize,
    f16: usize,
    bf16: usize,
    f16_128: usize,
    bf16_128: usize,
    gemv_f16: usize,
    gemv_bf16: usize,
}

impl FastKernels {
    fn load(api: &CudaDispatchTable) -> Self {
        if std::env::var("AMDA_CUBLAS_NAIVE").as_deref() == Ok("1") {
            return Self::default();
        }
        let mut module: CUmodule = core::ptr::null_mut();
        let src = fast_kernels::fast_gemm_kernels_ptx();
        if (api.cu_module_load_data)(&mut module, src.as_ptr() as *const c_void) != CUDA_SUCCESS {
            return Self::default();
        }
        let get = |name: &str| -> Option<usize> {
            let cname = CString::new(name).ok()?;
            let mut func: CUfunction = core::ptr::null_mut();
            ((api.cu_module_get_function)(&mut func, module, cname.as_ptr()) == CUDA_SUCCESS)
                .then_some(func as usize)
        };
        match (
            get(fast_kernels::TILED_F32),
            get(fast_kernels::TILED_F16),
            get(fast_kernels::TILED_BF16),
            get(fast_kernels::GEMV_TN_F32),
            get(fast_kernels::GEMV_TN_F16),
            get(fast_kernels::GEMV_TN_BF16),
            get(fast_kernels::FLASH_ATTN_PTX_F16),
        ) {
            (
                Some(tiled_f32),
                Some(tiled_f16),
                Some(tiled_bf16),
                Some(gemv_tn_f32),
                Some(gemv_tn_f16),
                Some(gemv_tn_bf16),
                Some(flash_ptx_f16),
            ) => {
                let tk = Self::load_tile(api);
                let (flash_module, flash_mfma_f16, flash_decode_f16) = Self::load_flash_attn(api);
                let (q4_native_module, q4_native_fn, q4_ptx_module, q4_ptx_fn) =
                    Self::load_q4_gemv(api);
                Self {
                    module: module as usize,
                    tiled_f32,
                    tiled_f16,
                    tiled_bf16,
                    gemv_tn_f32,
                    gemv_tn_f16,
                    gemv_tn_bf16,
                    flash_ptx_f16,
                    tile_module: tk.module,
                    tile_f16: tk.f16,
                    tile_bf16: tk.bf16,
                    tile128_f16: tk.f16_128,
                    tile128_bf16: tk.bf16_128,
                    tile_gemv_tn_f16: tk.gemv_f16,
                    tile_gemv_tn_bf16: tk.gemv_bf16,
                    flash_module,
                    flash_mfma_f16,
                    flash_decode_f16,
                    q4_native_module,
                    q4_native_fn,
                    q4_ptx_module,
                    q4_ptx_fn,
                }
            }
            _ => {
                let _ = (api.cu_module_unload)(module);
                Self::default()
            }
        }
    }

    /// Requests the MFMA tile module; returns zeros on non-CDNA targets, the virtual GPU, or
    /// hosts without an external LLVM toolchain.
    fn load_tile(api: &CudaDispatchTable) -> LoadedTileKernels {
        if std::env::var("AMDA_CUBLAS_NO_MFMA").as_deref() == Ok("1") {
            return LoadedTileKernels::default();
        }
        let mut module: CUmodule = core::ptr::null_mut();
        if (api.cu_module_load_data)(&mut module, TILE_GEMM_MODULE_REQUEST.as_ptr() as *const c_void)
            != CUDA_SUCCESS
        {
            return LoadedTileKernels::default();
        }
        let get = |name: &core::ffi::CStr| -> usize {
            let mut func: CUfunction = core::ptr::null_mut();
            if (api.cu_module_get_function)(&mut func, module, name.as_ptr()) == CUDA_SUCCESS {
                func as usize
            } else {
                0
            }
        };
        let f16 = get(c"amda_tile_gemm_f16");
        if f16 == 0 {
            let _ = (api.cu_module_unload)(module);
            return LoadedTileKernels::default();
        }
        LoadedTileKernels {
            module: module as usize,
            f16,
            bf16: get(c"amda_tile_gemm_bf16"),
            f16_128: get(c"amda_tile128_gemm_f16"),
            bf16_128: get(c"amda_tile128_gemm_bf16"),
            gemv_f16: get(c"amda_tile_gemv_tn_f16"),
            gemv_bf16: get(c"amda_tile_gemv_tn_bf16"),
        }
    }

    fn load_flash_attn(api: &CudaDispatchTable) -> (usize, usize, usize) {
        if std::env::var("AMDA_CUBLAS_NO_MFMA").as_deref() == Ok("1") {
            return (0, 0, 0);
        }
        let mut module: CUmodule = core::ptr::null_mut();
        if (api.cu_module_load_data)(
            &mut module,
            FLASH_ATTN_MODULE_REQUEST.as_ptr() as *const c_void,
        ) != CUDA_SUCCESS
        {
            return (0, 0, 0);
        }
        let get = |name: &core::ffi::CStr| -> usize {
            let mut func: CUfunction = core::ptr::null_mut();
            if (api.cu_module_get_function)(&mut func, module, name.as_ptr()) == CUDA_SUCCESS {
                func as usize
            } else {
                0
            }
        };
        let mfma = get(c"amda_flash_attn_mfma_f16");
        let dec = get(c"amda_flash_attn_decode_f16");
        if mfma == 0 || dec == 0 {
            let _ = (api.cu_module_unload)(module);
            return (0, 0, 0);
        }
        (module as usize, mfma, dec)
    }

    fn load_q4_gemv(api: &CudaDispatchTable) -> (usize, usize, usize, usize) {
        let mut ptx_mod: CUmodule = core::ptr::null_mut();
        let mut ptx_fn_addr = 0usize;
        if (api.cu_module_load_data)(
            &mut ptx_mod,
            fast_kernels::Q4_GEMV_PTX_MODULE.as_ptr() as *const c_void,
        ) == CUDA_SUCCESS
        {
            let mut f: CUfunction = core::ptr::null_mut();
            if (api.cu_module_get_function)(&mut f, ptx_mod, c"amda_gemv_q4_0_f32_ptx".as_ptr())
                == CUDA_SUCCESS
            {
                ptx_fn_addr = f as usize;
            } else {
                let _ = (api.cu_module_unload)(ptx_mod);
                ptx_mod = core::ptr::null_mut();
            }
        }

        let mut nat_mod: CUmodule = core::ptr::null_mut();
        let mut nat_fn_addr = 0usize;
        if std::env::var("AMDA_CUBLAS_NO_MFMA").as_deref() != Ok("1")
            && (api.cu_module_load_data)(
                &mut nat_mod,
                Q4_GEMV_MODULE_REQUEST.as_ptr() as *const c_void,
            ) == CUDA_SUCCESS
        {
            let mut f: CUfunction = core::ptr::null_mut();
            if (api.cu_module_get_function)(&mut f, nat_mod, c"amda_q4_gemv_f32".as_ptr())
                == CUDA_SUCCESS
            {
                nat_fn_addr = f as usize;
            } else {
                let _ = (api.cu_module_unload)(nat_mod);
                nat_mod = core::ptr::null_mut();
            }
        }
        (
            nat_mod as usize,
            nat_fn_addr,
            ptx_mod as usize,
            ptx_fn_addr,
        )
    }

    fn unload(&self, api: &CudaDispatchTable) {
        if self.module != 0 {
            let _ = (api.cu_module_unload)(self.module as CUmodule);
        }
        if self.tile_module != 0 {
            let _ = (api.cu_module_unload)(self.tile_module as CUmodule);
        }
        if self.flash_module != 0 {
            let _ = (api.cu_module_unload)(self.flash_module as CUmodule);
        }
        if self.q4_native_module != 0 {
            let _ = (api.cu_module_unload)(self.q4_native_module as CUmodule);
        }
        if self.q4_ptx_module != 0 {
            let _ = (api.cu_module_unload)(self.q4_ptx_module as CUmodule);
        }
    }
}

struct HandleEntry {
    stream: usize,
    math_mode: CublasMathT,
    atomics_mode: CublasAtomicsModeT,
    pointer_mode: CublasPointerModeT,
    workspace_ptr: usize,
    workspace_bytes: usize,
    kernels: Option<CachedKernels>,
}

struct CublasState {
    next_id: usize,
    handles: HashMap<usize, HandleEntry>,
    lt_handles: HashMap<usize, (usize, std::sync::Arc<Mutex<()>>)>,
    lt_descs: HashMap<usize, LtMatmulDesc>,
    lt_layouts: HashMap<usize, LtMatrixLayout>,
    lt_prefs: HashMap<usize, LtPreference>,
}

impl CublasState {
    fn new() -> Self {
        Self {
            next_id: 0x7001,
            handles: HashMap::new(),
            lt_handles: HashMap::new(),
            lt_descs: HashMap::new(),
            lt_layouts: HashMap::new(),
            lt_prefs: HashMap::new(),
        }
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(0x7001);
        id
    }
}

static CUBLAS_STATE: OnceLock<Mutex<CublasState>> = OnceLock::new();

struct ExtraCudaOps {
    cu_pointer_get_attribute:
        Option<extern "C" fn(*mut c_void, c_int, CUdeviceptr) -> c_int>,
    cu_memcpy_dtod_async:
        Option<extern "C" fn(CUdeviceptr, CUdeviceptr, usize, CUstream) -> c_int>,
}

static EXTRA_CUDA_OPS: OnceLock<ExtraCudaOps> = OnceLock::new();

fn extra_cuda_ops() -> &'static ExtraCudaOps {
    EXTRA_CUDA_OPS.get_or_init(|| unsafe {
        #[allow(unused_mut)]
        let mut ops = ExtraCudaOps {
            cu_pointer_get_attribute: resolve_dyn_symbol(c"cuPointerGetAttribute"),
            cu_memcpy_dtod_async: resolve_dyn_symbol(c"cuMemcpyDtoDAsync_v2"),
        };
        #[cfg(test)]
        {
            if ops.cu_pointer_get_attribute.is_none() {
                extern "C" fn wrap_pga(d: *mut c_void, a: c_int, p: CUdeviceptr) -> c_int {
                    amda_cuda::cuPointerGetAttribute(d, a, p) as c_int
                }
                ops.cu_pointer_get_attribute = Some(wrap_pga);
            }
            if ops.cu_memcpy_dtod_async.is_none() {
                extern "C" fn wrap_dtod_async(
                    d: CUdeviceptr,
                    s: CUdeviceptr,
                    n: usize,
                    st: CUstream,
                ) -> c_int {
                    amda_cuda::cuMemcpyDtoDAsync_v2(d, s, n, st) as c_int
                }
                ops.cu_memcpy_dtod_async = Some(wrap_dtod_async);
            }
        }
        ops
    })
}

fn state() -> &'static Mutex<CublasState> {
    CUBLAS_STATE.get_or_init(|| Mutex::new(CublasState::new()))
}

fn blas_try<F>(f: F) -> CublasStatusT
where
    F: FnOnce() -> Result<(), CublasStatusT>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => CublasStatusT::CUBLAS_STATUS_SUCCESS,
        Ok(Err(e)) => e,
        Err(_) => CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR,
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3FF;
        let exp32 = u32::try_from(e + 127).unwrap_or(0);
        return f32::from_bits(sign | (exp32 << 23) | (m << 13));
    }
    if exp == 31 {
        let nan_bit = if mant != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | nan_bit | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

fn load_gemm_kernels_if_needed(handle_id: usize) -> Result<(CachedKernels, CudaStreamT), CublasStatusT> {
    let (cached, stream) = {
        let st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get(&handle_id)
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        (entry.kernels, entry.stream as CudaStreamT)
    };
    if let Some(k) = cached {
        return Ok((k, stream));
    }

    let api = resolve_cuda_api()?;
    let mut module: CUmodule = core::ptr::null_mut();
    let rc = (api.cu_module_load_data)(&mut module, GEMM_KERNELS_PTX.as_ptr() as *const c_void);
    if rc != CUDA_SUCCESS {
        return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
    }

    let get_fn = |name: &str| -> Result<usize, CublasStatusT> {
        let cname = CString::new(name).map_err(|_| CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR)?;
        let mut func: CUfunction = core::ptr::null_mut();
        if (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR);
        }
        Ok(func as usize)
    };

    let loaded = match (
        get_fn("amda_gemm_f32"),
        get_fn("amda_gemm_f16"),
        get_fn("amda_gemm_bf16"),
        get_fn("amda_gemm_f32_batched_indirect"),
        get_fn("amda_gemm_f16_batched_indirect"),
        get_fn("amda_gemm_bf16_batched_indirect"),
        get_fn("amda_sgemv_strided"),
        get_fn("amda_strsm_f32"),
    ) {
        (
            Ok(fn_f32),
            Ok(fn_f16),
            Ok(fn_bf16),
            Ok(fn_f32_batched_indirect),
            Ok(fn_f16_batched_indirect),
            Ok(fn_bf16_batched_indirect),
            Ok(fn_sgemv_strided),
            Ok(fn_strsm_f32),
        ) => CachedKernels {
            module: module as usize,
            fn_f32,
            fn_f16,
            fn_bf16,
            fn_f32_batched_indirect,
            fn_f16_batched_indirect,
            fn_bf16_batched_indirect,
            fn_sgemv_strided,
            fn_strsm_f32,
            fast: FastKernels::load(api),
        },
        _ => {
            let _ = (api.cu_module_unload)(module);
            return Err(CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR);
        }
    };

    let mut duplicate = false;
    let chosen = {
        let mut st = state().lock().expect("cublas state lock");
        let Some(entry) = st.handles.get_mut(&handle_id) else {
            let _ = (api.cu_module_unload)(module);
            loaded.fast.unload(api);
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        };
        if let Some(existing) = entry.kernels {
            duplicate = true;
            existing
        } else {
            entry.kernels = Some(loaded);
            loaded
        }
    };
    if duplicate {
        let _ = (api.cu_module_unload)(module);
        loaded.fast.unload(api);
    }
    Ok((chosen, stream))
}

#[derive(Clone, Copy)]
enum GemmPrecision {
    F32,
    F16 { out_is_f32: u32 },
    Bf16 { out_is_f32: u32 },
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gemm(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a_ptr: *const c_void,
    lda: c_int,
    stride_a: c_longlong,
    b_ptr: *const c_void,
    ldb: c_int,
    stride_b: c_longlong,
    beta: f32,
    c_ptr: *mut c_void,
    ldc: c_int,
    stride_c: c_longlong,
    batch_count: c_int,
    prec: GemmPrecision,
) -> Result<(), CublasStatusT> {
    if handle.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    if m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 || batch_count <= 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if stride_a < 0 || stride_b < 0 || stride_c < 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k > 0 && (a_ptr.is_null() || b_ptr.is_null()) {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if c_ptr.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }

    let (kernels, stream) = load_gemm_kernels_if_needed(handle as usize)?;
    let ta_flag: u32 = u32::from(!matches!(transa, CublasOperationT::CUBLAS_OP_N));
    let tb_flag: u32 = u32::from(!matches!(transb, CublasOperationT::CUBLAS_OP_N));

    let mut d_a = a_ptr as CUdeviceptr;
    let mut d_b = b_ptr as CUdeviceptr;
    let mut d_c = c_ptr as CUdeviceptr;
    let mut arg_m = m as u32;
    let mut arg_n = n as u32;
    let mut arg_k = k as u32;
    let mut arg_lda = lda as u32;
    let mut arg_ldb = ldb as u32;
    let mut arg_ldc = ldc as u32;
    let mut arg_sa = stride_a as u64;
    let mut arg_sb = stride_b as u64;
    let mut arg_sc = stride_c as u64;
    let mut arg_ta = ta_flag;
    let mut arg_tb = tb_flag;
    let mut arg_alpha = alpha;
    let mut arg_beta = beta;
    let mut arg_out_f32 = match prec {
        GemmPrecision::F16 { out_is_f32 } | GemmPrecision::Bf16 { out_is_f32 } => out_is_f32,
        GemmPrecision::F32 => 1,
    };

    let (func, use_out_flag) = match prec {
        GemmPrecision::F32 => (kernels.fn_f32 as CUfunction, false),
        GemmPrecision::F16 { .. } => (kernels.fn_f16 as CUfunction, true),
        GemmPrecision::Bf16 { .. } => (kernels.fn_bf16 as CUfunction, true),
    };

    let mut params_16: [*mut c_void; 16] = [
        (&mut d_a as *mut CUdeviceptr) as *mut c_void,
        (&mut d_b as *mut CUdeviceptr) as *mut c_void,
        (&mut d_c as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_m as *mut u32) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
        (&mut arg_k as *mut u32) as *mut c_void,
        (&mut arg_lda as *mut u32) as *mut c_void,
        (&mut arg_ldb as *mut u32) as *mut c_void,
        (&mut arg_ldc as *mut u32) as *mut c_void,
        (&mut arg_sa as *mut u64) as *mut c_void,
        (&mut arg_sb as *mut u64) as *mut c_void,
        (&mut arg_sc as *mut u64) as *mut c_void,
        (&mut arg_ta as *mut u32) as *mut c_void,
        (&mut arg_tb as *mut u32) as *mut c_void,
        (&mut arg_alpha as *mut f32) as *mut c_void,
        (&mut arg_beta as *mut f32) as *mut c_void,
    ];
    let mut params_17: [*mut c_void; 17] = [
        params_16[0],
        params_16[1],
        params_16[2],
        params_16[3],
        params_16[4],
        params_16[5],
        params_16[6],
        params_16[7],
        params_16[8],
        params_16[9],
        params_16[10],
        params_16[11],
        params_16[12],
        params_16[13],
        params_16[14],
        params_16[15],
        (&mut arg_out_f32 as *mut u32) as *mut c_void,
    ];

    let param_ptr = if use_out_flag {
        params_17.as_mut_ptr()
    } else {
        params_16.as_mut_ptr()
    };

    let api = resolve_cuda_api()?;
    let gz = batch_count as u32;
    let fast = kernels.fast;
    let (func, gx, gy, bx, by) = if fast.module == 0 {
        (func, (m as u32).div_ceil(16), (n as u32).div_ceil(16), 16, 16)
    } else if ta_flag == 1 && tb_flag == 0 && (n as u32) <= fast_kernels::GEMV_MAX_N {
        let tile_gv = match prec {
            GemmPrecision::F32 => 0,
            GemmPrecision::F16 { .. } => fast.tile_gemv_tn_f16,
            GemmPrecision::Bf16 { .. } => fast.tile_gemv_tn_bf16,
        };
        if tile_gv != 0 {
            (
                tile_gv as CUfunction,
                (m as u32).div_ceil(TILE_GEMV_ROWS),
                1,
                fast_kernels::FAST_BLOCK_THREADS,
                1,
            )
        } else {
            let f = match prec {
                GemmPrecision::F32 => fast.gemv_tn_f32,
                GemmPrecision::F16 { .. } => fast.gemv_tn_f16,
                GemmPrecision::Bf16 { .. } => fast.gemv_tn_bf16,
            };
            (
                f as CUfunction,
                (m as u32).div_ceil(fast_kernels::GEMV_ROWS_PER_BLOCK),
                1,
                fast_kernels::FAST_BLOCK_THREADS,
                1,
            )
        }
    } else {
        let want_128 = use_tile128(m as u32, n as u32, gz);
        let mfma128 = if want_128 {
            match prec {
                GemmPrecision::F32 => 0,
                GemmPrecision::F16 { .. } => fast.tile128_f16,
                GemmPrecision::Bf16 { .. } => fast.tile128_bf16,
            }
        } else {
            0
        };
        let mfma64 = match prec {
            GemmPrecision::F32 => 0,
            GemmPrecision::F16 { .. } => fast.tile_f16,
            GemmPrecision::Bf16 { .. } => fast.tile_bf16,
        };
        let (f, tile_edge) = if mfma128 != 0 {
            (mfma128, TILE128_MN)
        } else if mfma64 != 0 {
            (mfma64, fast_kernels::TILE_MN)
        } else {
            let simt = match prec {
                GemmPrecision::F32 => fast.tiled_f32,
                GemmPrecision::F16 { .. } => fast.tiled_f16,
                GemmPrecision::Bf16 { .. } => fast.tiled_bf16,
            };
            (simt, fast_kernels::TILE_MN)
        };
        (
            f as CUfunction,
            (m as u32).div_ceil(tile_edge),
            (n as u32).div_ceil(tile_edge),
            fast_kernels::FAST_BLOCK_THREADS,
            1,
        )
    };
    let rc = (api.cu_launch_kernel)(
        func,
        gx,
        gy,
        gz,
        bx,
        by,
        1,
        0,
        stream as CUstream,
        param_ptr,
        core::ptr::null_mut(),
    );
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
    }
}

#[no_mangle]
pub extern "C" fn cublasCreate_v2(handle: *mut CublasHandleT) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let mut cur: CUcontext = core::ptr::null_mut();
        if ((api.cu_ctx_get_current)(&mut cur) != CUDA_SUCCESS || cur.is_null())
            && (api.cuda_set_device)(0) != CUDA_SUCCESS
        {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let mut st = state().lock().expect("cublas state lock");
        let id = st.alloc_id();
        st.handles.insert(
            id,
            HandleEntry {
                stream: 0,
                math_mode: CublasMathT::CUBLAS_DEFAULT_MATH,
                atomics_mode: CublasAtomicsModeT::CUBLAS_ATOMICS_NOT_ALLOWED,
                pointer_mode: CublasPointerModeT::CUBLAS_POINTER_MODE_HOST,
                workspace_ptr: 0,
                workspace_bytes: 0,
                kernels: None,
            },
        );
        unsafe {
            *handle = id as CublasHandleT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasDestroy_v2(handle: CublasHandleT) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let entry = {
            let mut st = state().lock().expect("cublas state lock");
            st.handles
                .remove(&(handle as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?
        };
        if let Some(k) = entry.kernels {
            if let Ok(api) = resolve_cuda_api() {
                let _ = (api.cu_module_unload)(k.module as CUmodule);
                k.fast.unload(api);
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSetStream_v2(
    handle: CublasHandleT,
    streamId: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let mut st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get_mut(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        entry.stream = streamId as usize;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasGetStream_v2(
    handle: CublasHandleT,
    streamId: *mut CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if streamId.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        unsafe {
            *streamId = entry.stream as CudaStreamT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSetMathMode(handle: CublasHandleT, mode: CublasMathT) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let mut st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get_mut(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        entry.math_mode = mode;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasGetMathMode(handle: CublasHandleT, mode: *mut CublasMathT) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if mode.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        unsafe {
            *mode = entry.math_mode;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasGetVersion_v2(handle: CublasHandleT, version: *mut c_int) -> CublasStatusT {
    blas_try(|| {
        if version.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if !handle.is_null() {
            let st = state().lock().expect("cublas state lock");
            if !st.handles.contains_key(&(handle as usize)) {
                return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
            }
        }
        unsafe {
            *version = CUBLAS_VERSION;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSetWorkspace_v2(
    handle: CublasHandleT,
    workspace: *mut c_void,
    workspaceSizeInBytes: usize,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if workspaceSizeInBytes > 0 && workspace.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get_mut(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        entry.workspace_ptr = workspace as usize;
        entry.workspace_bytes = workspaceSizeInBytes;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSetAtomicsMode(
    handle: CublasHandleT,
    mode: CublasAtomicsModeT,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let raw = mode as c_int;
        if raw != 0 && raw != 1 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get_mut(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        entry.atomics_mode = mode;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasGetAtomicsMode(
    handle: CublasHandleT,
    mode: *mut CublasAtomicsModeT,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if mode.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        unsafe {
            *mode = entry.atomics_mode;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSetPointerMode_v2(
    handle: CublasHandleT,
    mode: CublasPointerModeT,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let raw = mode as c_int;
        if raw != 0 && raw != 1 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get_mut(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        entry.pointer_mode = mode;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasGetPointerMode_v2(
    handle: CublasHandleT,
    mode: *mut CublasPointerModeT,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if mode.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        let entry = st
            .handles
            .get(&(handle as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
        unsafe {
            *mode = entry.pointer_mode;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLoggerConfigure(
    logIsOn: c_int,
    logToStdOut: c_int,
    logToStdErr: c_int,
    _logFileName: *const c_char,
) -> CublasStatusT {
    blas_try(|| {
        if logIsOn < 0 || logToStdOut < 0 || logToStdErr < 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasGetStatusName(status: CublasStatusT) -> *const c_char {
    let name: &'static [u8] = match status {
        CublasStatusT::CUBLAS_STATUS_SUCCESS => b"CUBLAS_STATUS_SUCCESS\0",
        CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED => b"CUBLAS_STATUS_NOT_INITIALIZED\0",
        CublasStatusT::CUBLAS_STATUS_ALLOC_FAILED => b"CUBLAS_STATUS_ALLOC_FAILED\0",
        CublasStatusT::CUBLAS_STATUS_INVALID_VALUE => b"CUBLAS_STATUS_INVALID_VALUE\0",
        CublasStatusT::CUBLAS_STATUS_ARCH_MISMATCH => b"CUBLAS_STATUS_ARCH_MISMATCH\0",
        CublasStatusT::CUBLAS_STATUS_MAPPING_ERROR => b"CUBLAS_STATUS_MAPPING_ERROR\0",
        CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED => b"CUBLAS_STATUS_EXECUTION_FAILED\0",
        CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR => b"CUBLAS_STATUS_INTERNAL_ERROR\0",
        CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED => b"CUBLAS_STATUS_NOT_SUPPORTED\0",
    };
    name.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn cublasGetStatusString(status: CublasStatusT) -> *const c_char {
    let desc: &'static [u8] = match status {
        CublasStatusT::CUBLAS_STATUS_SUCCESS => b"the operation completed successfully\0",
        CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED => b"the library was not initialized\0",
        CublasStatusT::CUBLAS_STATUS_ALLOC_FAILED => b"the resource allocation failed\0",
        CublasStatusT::CUBLAS_STATUS_INVALID_VALUE => {
            b"an unsupported value or parameter was passed to the function\0"
        }
        CublasStatusT::CUBLAS_STATUS_ARCH_MISMATCH => {
            b"the function requires a feature absent from the device architecture\0"
        }
        CublasStatusT::CUBLAS_STATUS_MAPPING_ERROR => {
            b"an access to GPU memory space failed\0"
        }
        CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED => {
            b"the GPU program failed to execute\0"
        }
        CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR => b"an internal cuBLAS operation failed\0",
        CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED => {
            b"the functionality requested is not supported\0"
        }
    };
    desc.as_ptr() as *const c_char
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn cublasSgemv_v2(
    handle: CublasHandleT,
    trans: CublasOperationT,
    m: c_int,
    n: c_int,
    alpha: *const f32,
    A: *const f32,
    lda: c_int,
    x: *const f32,
    incx: c_int,
    beta: *const f32,
    y: *mut f32,
    incy: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let raw_op = trans as c_int;
        if !(0..=2).contains(&raw_op) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m < 0
            || n < 0
            || lda < m.max(1)
            || incx == 0
            || incy == 0
            || alpha.is_null()
            || beta.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let is_trans = !matches!(trans, CublasOperationT::CUBLAS_OP_N);
        let (out_len, in_len) = if is_trans { (n, m) } else { (m, n) };
        if out_len == 0 {
            return Ok(());
        }
        if y.is_null() || (in_len > 0 && (A.is_null() || x.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let a_val = unsafe { *alpha };
        let b_val = unsafe { *beta };

        // Fast path: unit-strided vectors route directly through `amda_gemm_f32` with `n = 1`.
        if incx == 1 && incy == 1 {
            return dispatch_gemm(
                handle,
                trans,
                CublasOperationT::CUBLAS_OP_N,
                out_len,
                1,
                in_len,
                a_val,
                A as *const c_void,
                lda,
                0,
                x as *const c_void,
                in_len.max(1),
                0,
                b_val,
                y as *mut c_void,
                out_len.max(1),
                0,
                1,
                GemmPrecision::F32,
            );
        }

        let (kernels, stream) = load_gemm_kernels_if_needed(handle as usize)?;
        let start_x_bytes: u64 = if incx > 0 || in_len <= 1 {
            0
        } else {
            ((in_len - 1) as u64).saturating_mul(((-i64::from(incx)) as u64).saturating_mul(4))
        };
        let step_x_bytes: u64 = (i64::from(incx) * 4) as u64;

        let start_y_bytes: u64 = if incy > 0 || out_len <= 1 {
            0
        } else {
            ((out_len - 1) as u64).saturating_mul(((-i64::from(incy)) as u64).saturating_mul(4))
        };
        let step_y_bytes: u64 = (i64::from(incy) * 4) as u64;

        let mut d_a = A as CUdeviceptr;
        let mut d_x = x as CUdeviceptr;
        let mut d_y = y as CUdeviceptr;
        let mut arg_out = out_len as u32;
        let mut arg_in = in_len as u32;
        let mut arg_lda = lda as u32;
        let mut arg_ta = u32::from(is_trans);
        let mut arg_sx = start_x_bytes;
        let mut arg_dx = step_x_bytes;
        let mut arg_sy = start_y_bytes;
        let mut arg_dy = step_y_bytes;
        let mut arg_alpha = a_val;
        let mut arg_beta = b_val;

        let mut params: [*mut c_void; 13] = [
            (&mut d_a as *mut CUdeviceptr) as *mut c_void,
            (&mut d_x as *mut CUdeviceptr) as *mut c_void,
            (&mut d_y as *mut CUdeviceptr) as *mut c_void,
            (&mut arg_out as *mut u32) as *mut c_void,
            (&mut arg_in as *mut u32) as *mut c_void,
            (&mut arg_lda as *mut u32) as *mut c_void,
            (&mut arg_ta as *mut u32) as *mut c_void,
            (&mut arg_sx as *mut u64) as *mut c_void,
            (&mut arg_dx as *mut u64) as *mut c_void,
            (&mut arg_sy as *mut u64) as *mut c_void,
            (&mut arg_dy as *mut u64) as *mut c_void,
            (&mut arg_alpha as *mut f32) as *mut c_void,
            (&mut arg_beta as *mut f32) as *mut c_void,
        ];

        let api = resolve_cuda_api()?;
        let gx = (out_len as u32).div_ceil(256);
        let rc = (api.cu_launch_kernel)(
            kernels.fn_sgemv_strided as CUfunction,
            gx,
            1,
            1,
            256,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

#[no_mangle]
pub extern "C" fn cublasSgemm_v2(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    A: *const f32,
    lda: c_int,
    B: *const f32,
    ldb: c_int,
    beta: *const f32,
    C: *mut f32,
    ldc: c_int,
) -> CublasStatusT {
    cublasSgemmStridedBatched(
        handle, transa, transb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1,
    )
}

#[no_mangle]
pub extern "C" fn cublasSgemmStridedBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    A: *const f32,
    lda: c_int,
    strideA: c_longlong,
    B: *const f32,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const f32,
    C: *mut f32,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if alpha.is_null() || beta.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let a_val = unsafe { *alpha };
        let b_val = unsafe { *beta };
        dispatch_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            a_val,
            A as *const c_void,
            lda,
            strideA,
            B as *const c_void,
            ldb,
            strideB,
            b_val,
            C as *mut c_void,
            ldc,
            strideC,
            batchCount,
            GemmPrecision::F32,
        )
    })
}

#[no_mangle]
pub extern "C" fn cublasHgemm(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    A: *const c_void,
    lda: c_int,
    B: *const c_void,
    ldb: c_int,
    beta: *const c_void,
    C: *mut c_void,
    ldc: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if alpha.is_null() || beta.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let a_bits = unsafe { *(alpha as *const u16) };
        let b_bits = unsafe { *(beta as *const u16) };
        dispatch_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            f16_bits_to_f32(a_bits),
            A,
            lda,
            0,
            B,
            ldb,
            0,
            f16_bits_to_f32(b_bits),
            C,
            ldc,
            0,
            1,
            GemmPrecision::F16 { out_is_f32: 0 },
        )
    })
}

#[no_mangle]
pub extern "C" fn cublasGemmEx(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    A: *const c_void,
    Atype: CudaDataTypeT,
    lda: c_int,
    B: *const c_void,
    Btype: CudaDataTypeT,
    ldb: c_int,
    beta: *const c_void,
    C: *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: c_int,
    computeType: CublasComputeTypeT,
    algo: CublasGemmAlgoT,
) -> CublasStatusT {
    cublasGemmStridedBatchedEx(
        handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        A,
        Atype,
        lda,
        0,
        B,
        Btype,
        ldb,
        0,
        beta,
        C,
        Ctype,
        ldc,
        0,
        1,
        computeType,
        algo,
    )
}

fn resolve_gemm_ex_precision_and_scalars(
    alpha: *const c_void,
    Atype: CudaDataTypeT,
    Btype: CudaDataTypeT,
    beta: *const c_void,
    Ctype: CudaDataTypeT,
    computeType: CublasComputeTypeT,
) -> Result<(f32, f32, GemmPrecision), CublasStatusT> {
    if alpha.is_null() || beta.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let (alpha_f32, beta_f32) = match computeType {
        CublasComputeTypeT::CUBLAS_COMPUTE_16F | CublasComputeTypeT::CUBLAS_COMPUTE_16F_PEDANTIC => unsafe {
            (
                f16_bits_to_f32(*(alpha as *const u16)),
                f16_bits_to_f32(*(beta as *const u16)),
            )
        },
        _ => unsafe { (*(alpha as *const f32), *(beta as *const f32)) },
    };

    let prec = match (Atype, Btype, Ctype) {
        (
            CudaDataTypeT::CUDA_R_32F,
            CudaDataTypeT::CUDA_R_32F,
            CudaDataTypeT::CUDA_R_32F,
        ) => GemmPrecision::F32,
        (
            CudaDataTypeT::CUDA_R_16F,
            CudaDataTypeT::CUDA_R_16F,
            CudaDataTypeT::CUDA_R_16F,
        ) => GemmPrecision::F16 { out_is_f32: 0 },
        (
            CudaDataTypeT::CUDA_R_16F,
            CudaDataTypeT::CUDA_R_16F,
            CudaDataTypeT::CUDA_R_32F,
        ) => GemmPrecision::F16 { out_is_f32: 1 },
        (
            CudaDataTypeT::CUDA_R_16BF,
            CudaDataTypeT::CUDA_R_16BF,
            CudaDataTypeT::CUDA_R_16BF,
        ) => GemmPrecision::Bf16 { out_is_f32: 0 },
        (
            CudaDataTypeT::CUDA_R_16BF,
            CudaDataTypeT::CUDA_R_16BF,
            CudaDataTypeT::CUDA_R_32F,
        ) => GemmPrecision::Bf16 { out_is_f32: 1 },
        _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
    };
    Ok((alpha_f32, beta_f32, prec))
}

#[allow(clippy::too_many_arguments)]
fn dispatch_indirect_batched_gemm(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a_array: *const *const c_void,
    lda: c_int,
    b_array: *const *const c_void,
    ldb: c_int,
    beta: f32,
    c_array: *const *mut c_void,
    ldc: c_int,
    batch_count: c_int,
    prec: GemmPrecision,
) -> Result<(), CublasStatusT> {
    let (kernels, stream) = load_gemm_kernels_if_needed(handle as usize)?;
    let ta_flag: u32 = u32::from(!matches!(transa, CublasOperationT::CUBLAS_OP_N));
    let tb_flag: u32 = u32::from(!matches!(transb, CublasOperationT::CUBLAS_OP_N));

    let mut d_a_arr = a_array as CUdeviceptr;
    let mut d_b_arr = b_array as CUdeviceptr;
    let mut d_c_arr = c_array as CUdeviceptr;
    let mut arg_m = m as u32;
    let mut arg_n = n as u32;
    let mut arg_k = k as u32;
    let mut arg_lda = lda as u32;
    let mut arg_ldb = ldb as u32;
    let mut arg_ldc = ldc as u32;
    let mut arg_ta = ta_flag;
    let mut arg_tb = tb_flag;
    let mut arg_alpha = alpha;
    let mut arg_beta = beta;
    let mut arg_out_f32 = match prec {
        GemmPrecision::F16 { out_is_f32 } | GemmPrecision::Bf16 { out_is_f32 } => out_is_f32,
        GemmPrecision::F32 => 1,
    };

    let (func, use_out_flag) = match prec {
        GemmPrecision::F32 => (kernels.fn_f32_batched_indirect as CUfunction, false),
        GemmPrecision::F16 { .. } => (kernels.fn_f16_batched_indirect as CUfunction, true),
        GemmPrecision::Bf16 { .. } => (kernels.fn_bf16_batched_indirect as CUfunction, true),
    };

    let mut params_13: [*mut c_void; 13] = [
        (&mut d_a_arr as *mut CUdeviceptr) as *mut c_void,
        (&mut d_b_arr as *mut CUdeviceptr) as *mut c_void,
        (&mut d_c_arr as *mut CUdeviceptr) as *mut c_void,
        (&mut arg_m as *mut u32) as *mut c_void,
        (&mut arg_n as *mut u32) as *mut c_void,
        (&mut arg_k as *mut u32) as *mut c_void,
        (&mut arg_lda as *mut u32) as *mut c_void,
        (&mut arg_ldb as *mut u32) as *mut c_void,
        (&mut arg_ldc as *mut u32) as *mut c_void,
        (&mut arg_ta as *mut u32) as *mut c_void,
        (&mut arg_tb as *mut u32) as *mut c_void,
        (&mut arg_alpha as *mut f32) as *mut c_void,
        (&mut arg_beta as *mut f32) as *mut c_void,
    ];
    let mut params_14: [*mut c_void; 14] = [
        params_13[0],
        params_13[1],
        params_13[2],
        params_13[3],
        params_13[4],
        params_13[5],
        params_13[6],
        params_13[7],
        params_13[8],
        params_13[9],
        params_13[10],
        params_13[11],
        params_13[12],
        (&mut arg_out_f32 as *mut u32) as *mut c_void,
    ];
    let param_ptr = if use_out_flag {
        params_14.as_mut_ptr()
    } else {
        params_13.as_mut_ptr()
    };

    let api = resolve_cuda_api()?;
    let gx = (m as u32).div_ceil(16);
    let gy = (n as u32).div_ceil(16);
    let gz = batch_count as u32;
    let rc = (api.cu_launch_kernel)(
        func,
        gx,
        gy,
        gz,
        16,
        16,
        1,
        0,
        stream as CUstream,
        param_ptr,
        core::ptr::null_mut(),
    );
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
    }
}

fn read_verified_host_pointer_array(
    array_ptr: *const *const c_void,
    count: usize,
) -> Result<Vec<*const c_void>, CublasStatusT> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if array_ptr.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let byte_len = count
        .checked_mul(core::mem::size_of::<*const c_void>())
        .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
    if byte_len > isize::MAX as usize {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let slice = unsafe { std::slice::from_raw_parts(array_ptr, count) };
    Ok(slice.to_vec())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_batched_gemm(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a_array: *const *const c_void,
    lda: c_int,
    b_array: *const *const c_void,
    ldb: c_int,
    beta: f32,
    c_array: *const *mut c_void,
    ldc: c_int,
    batch_count: c_int,
    prec: GemmPrecision,
) -> Result<(), CublasStatusT> {
    if handle.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    if batch_count <= 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if m < 0 || n < 0 || k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if c_array.is_null() || (k > 0 && (a_array.is_null() || b_array.is_null())) {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }

    // Under static dispatch (where `cuPointerGetAttribute` is unavailable), NEVER dereference
    // pointer arrays on the CPU because standard cuBLAS `*Batched` arrays live in GPU VRAM!
    let Some(pga) = extra_cuda_ops().cu_pointer_get_attribute else {
        return dispatch_indirect_batched_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            a_array,
            lda,
            b_array,
            ldb,
            beta,
            c_array,
            ldc,
            batch_count,
            prec,
        );
    };

    let is_dev_ptr = |ptr: CUdeviceptr| -> bool {
        let mut mem_type: c_int = 0;
        pga(
            (&mut mem_type as *mut c_int) as *mut c_void,
            2, // CU_POINTER_ATTRIBUTE_MEMORY_TYPE
            ptr,
        ) == CUDA_SUCCESS
            && mem_type == 2 // CU_MEMORYTYPE_DEVICE
    };

    let c_is_dev = is_dev_ptr(c_array as CUdeviceptr);
    let (a_is_dev, b_is_dev) = if k > 0 {
        (
            is_dev_ptr(a_array as CUdeviceptr),
            is_dev_ptr(b_array as CUdeviceptr),
        )
    } else {
        (c_is_dev, c_is_dev)
    };

    if c_is_dev && a_is_dev && b_is_dev {
        return dispatch_indirect_batched_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            a_array,
            lda,
            b_array,
            ldb,
            beta,
            c_array,
            ldc,
            batch_count,
            prec,
        );
    }
    if c_is_dev || a_is_dev || b_is_dev {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }

    let count = batch_count as usize;
    let a_ptrs = if k > 0 {
        read_verified_host_pointer_array(a_array, count)?
    } else {
        vec![core::ptr::null(); count]
    };
    let b_ptrs = if k > 0 {
        read_verified_host_pointer_array(b_array, count)?
    } else {
        vec![core::ptr::null(); count]
    };
    let c_ptrs = read_verified_host_pointer_array(c_array as *const *const c_void, count)?;
    for i in 0..count {
        dispatch_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha,
            a_ptrs[i],
            lda,
            0,
            b_ptrs[i],
            ldb,
            0,
            beta,
            c_ptrs[i] as *mut c_void,
            ldc,
            0,
            1,
            prec,
        )?;
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn cublasSgemmBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    Aarray: *const *const f32,
    lda: c_int,
    Barray: *const *const f32,
    ldb: c_int,
    beta: *const f32,
    Carray: *const *mut f32,
    ldc: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if alpha.is_null() || beta.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let (a_val, b_val) = unsafe { (*alpha, *beta) };
        dispatch_batched_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            a_val,
            Aarray as *const *const c_void,
            lda,
            Barray as *const *const c_void,
            ldb,
            b_val,
            Carray as *const *mut c_void,
            ldc,
            batchCount,
            GemmPrecision::F32,
        )
    })
}

#[no_mangle]
pub extern "C" fn cublasHgemmBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    Aarray: *const *const c_void,
    lda: c_int,
    Barray: *const *const c_void,
    ldb: c_int,
    beta: *const c_void,
    Carray: *const *mut c_void,
    ldc: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if alpha.is_null() || beta.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let a_bits = unsafe { *(alpha as *const u16) };
        let b_bits = unsafe { *(beta as *const u16) };
        dispatch_batched_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            f16_bits_to_f32(a_bits),
            Aarray,
            lda,
            Barray,
            ldb,
            f16_bits_to_f32(b_bits),
            Carray,
            ldc,
            batchCount,
            GemmPrecision::F16 { out_is_f32: 0 },
        )
    })
}

#[no_mangle]
pub extern "C" fn cublasHgemmStridedBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    A: *const c_void,
    lda: c_int,
    strideA: c_longlong,
    B: *const c_void,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const c_void,
    C: *mut c_void,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if alpha.is_null() || beta.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let a_bits = unsafe { *(alpha as *const u16) };
        let b_bits = unsafe { *(beta as *const u16) };
        dispatch_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            f16_bits_to_f32(a_bits),
            A,
            lda,
            strideA,
            B,
            ldb,
            strideB,
            f16_bits_to_f32(b_bits),
            C,
            ldc,
            strideC,
            batchCount,
            GemmPrecision::F16 { out_is_f32: 0 },
        )
    })
}

#[no_mangle]
pub extern "C" fn cublasGemmBatchedEx(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    Aarray: *const *const c_void,
    Atype: CudaDataTypeT,
    lda: c_int,
    Barray: *const *const c_void,
    Btype: CudaDataTypeT,
    ldb: c_int,
    beta: *const c_void,
    Carray: *const *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: c_int,
    batchCount: c_int,
    computeType: CublasComputeTypeT,
    _algo: CublasGemmAlgoT,
) -> CublasStatusT {
    blas_try(|| {
        let (alpha_f32, beta_f32, prec) =
            resolve_gemm_ex_precision_and_scalars(alpha, Atype, Btype, beta, Ctype, computeType)?;
        dispatch_batched_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha_f32,
            Aarray,
            lda,
            Barray,
            ldb,
            beta_f32,
            Carray,
            ldc,
            batchCount,
            prec,
        )
    })
}

#[no_mangle]
pub extern "C" fn cublasGemmStridedBatchedEx(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    A: *const c_void,
    Atype: CudaDataTypeT,
    lda: c_int,
    strideA: c_longlong,
    B: *const c_void,
    Btype: CudaDataTypeT,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const c_void,
    C: *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
    computeType: CublasComputeTypeT,
    _algo: CublasGemmAlgoT,
) -> CublasStatusT {
    blas_try(|| {
        let (alpha_f32, beta_f32, prec) =
            resolve_gemm_ex_precision_and_scalars(alpha, Atype, Btype, beta, Ctype, computeType)?;
        dispatch_gemm(
            handle,
            transa,
            transb,
            m,
            n,
            k,
            alpha_f32,
            A,
            lda,
            strideA,
            B,
            ldb,
            strideB,
            beta_f32,
            C,
            ldc,
            strideC,
            batchCount,
            prec,
        )
    })
}

#[no_mangle]
pub extern "C" fn cublasStrsmBatched(
    handle: CublasHandleT,
    side: CublasSideModeT,
    uplo: CublasFillModeT,
    trans: CublasOperationT,
    diag: CublasDiagTypeT,
    m: c_int,
    n: c_int,
    alpha: *const f32,
    A: *const *const f32,
    lda: c_int,
    B: *const *mut f32,
    ldb: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if alpha.is_null() || m < 0 || n < 0 || batchCount < 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if !matches!(
            uplo,
            CublasFillModeT::CUBLAS_FILL_MODE_LOWER | CublasFillModeT::CUBLAS_FILL_MODE_UPPER
        ) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let k_dim = match side {
            CublasSideModeT::CUBLAS_SIDE_LEFT => m,
            CublasSideModeT::CUBLAS_SIDE_RIGHT => n,
        };
        if lda < k_dim.max(1) || ldb < m.max(1) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 || batchCount == 0 {
            let st = state().lock().expect("cublas state lock");
            if !st.handles.contains_key(&(handle as usize)) {
                return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
            }
            return Ok(());
        }
        if B.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let alpha_val = unsafe { *alpha };
        if alpha_val != 0.0 && A.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let (kernels, stream) = load_gemm_kernels_if_needed(handle as usize)?;
        let api = resolve_cuda_api()?;
        let pga = extra_cuda_ops()
            .cu_pointer_get_attribute
            .ok_or(CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR)?;
        let is_dev_ptr = |ptr: CUdeviceptr| -> bool {
            if ptr == 0 {
                return false;
            }
            let mut mem_type: c_uint = 0;
            pga((&mut mem_type as *mut c_uint) as *mut c_void, 2, ptr) == CUDA_SUCCESS
                && mem_type == 2
        };

        let b_is_dev = is_dev_ptr(B as CUdeviceptr);
        let a_is_dev = if alpha_val != 0.0 {
            is_dev_ptr(A as CUdeviceptr)
        } else {
            b_is_dev
        };
        if b_is_dev != a_is_dev {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let orig_trans = !matches!(trans, CublasOperationT::CUBLAS_OP_N);
        let orig_upper = matches!(uplo, CublasFillModeT::CUBLAS_FILL_MODE_UPPER);
        // `op(A)` upper-ness before optional RIGHT transpose:
        let op_a_upper = orig_upper ^ orig_trans;

        let (num_vecs, vec_len, b_vec_stride, b_elem_stride, a_trans_u32, backward_u32) = match side
        {
            CublasSideModeT::CUBLAS_SIDE_LEFT => (
                n as u32,
                m as u32,
                ldb as u32,
                1u32,
                u32::from(orig_trans),
                u32::from(op_a_upper),
            ),
            CublasSideModeT::CUBLAS_SIDE_RIGHT => (
                m as u32,
                n as u32,
                1u32,
                ldb as u32,
                u32::from(!orig_trans),
                u32::from(!op_a_upper),
            ),
        };
        let unit_diag_u32 = u32::from(matches!(diag, CublasDiagTypeT::CUBLAS_DIAG_UNIT));
        let mut arg_num_vecs = num_vecs;
        let mut arg_vec_len = vec_len;
        let mut arg_lda = lda as u32;
        let mut arg_b_vec_stride = b_vec_stride;
        let mut arg_b_elem_stride = b_elem_stride;
        let mut arg_a_trans = a_trans_u32;
        let mut arg_backward = backward_u32;
        let mut arg_unit_diag = unit_diag_u32;
        let mut arg_alpha = alpha_val;

        let gx = num_vecs.div_ceil(64);
        let func = kernels.fn_strsm_f32 as CUfunction;

        if b_is_dev {
            let mut arg_a = A as u64;
            let mut arg_b = B as u64;
            let mut arg_indirect = 1u32;
            let mut params: [*mut c_void; 12] = [
                (&mut arg_a as *mut u64) as *mut c_void,
                (&mut arg_b as *mut u64) as *mut c_void,
                (&mut arg_num_vecs as *mut u32) as *mut c_void,
                (&mut arg_vec_len as *mut u32) as *mut c_void,
                (&mut arg_lda as *mut u32) as *mut c_void,
                (&mut arg_b_vec_stride as *mut u32) as *mut c_void,
                (&mut arg_b_elem_stride as *mut u32) as *mut c_void,
                (&mut arg_a_trans as *mut u32) as *mut c_void,
                (&mut arg_backward as *mut u32) as *mut c_void,
                (&mut arg_unit_diag as *mut u32) as *mut c_void,
                (&mut arg_indirect as *mut u32) as *mut c_void,
                (&mut arg_alpha as *mut f32) as *mut c_void,
            ];
            let rc = (api.cu_launch_kernel)(
                func,
                gx,
                1,
                batchCount as u32,
                64,
                1,
                1,
                0,
                stream as CUstream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != CUDA_SUCCESS {
                return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
            }
            return Ok(());
        }

        let count = batchCount as usize;
        let a_ptrs = if alpha_val != 0.0 {
            read_verified_host_pointer_array(A as *const *const c_void, count)?
        } else {
            vec![core::ptr::null(); count]
        };
        let b_ptrs = read_verified_host_pointer_array(B as *const *const c_void, count)?;
        let mut arg_indirect = 0u32;
        for i in 0..count {
            let mut arg_a = a_ptrs[i] as u64;
            let mut arg_b = b_ptrs[i] as u64;
            let mut params: [*mut c_void; 12] = [
                (&mut arg_a as *mut u64) as *mut c_void,
                (&mut arg_b as *mut u64) as *mut c_void,
                (&mut arg_num_vecs as *mut u32) as *mut c_void,
                (&mut arg_vec_len as *mut u32) as *mut c_void,
                (&mut arg_lda as *mut u32) as *mut c_void,
                (&mut arg_b_vec_stride as *mut u32) as *mut c_void,
                (&mut arg_b_elem_stride as *mut u32) as *mut c_void,
                (&mut arg_a_trans as *mut u32) as *mut c_void,
                (&mut arg_backward as *mut u32) as *mut c_void,
                (&mut arg_unit_diag as *mut u32) as *mut c_void,
                (&mut arg_indirect as *mut u32) as *mut c_void,
                (&mut arg_alpha as *mut f32) as *mut c_void,
            ];
            let rc = (api.cu_launch_kernel)(
                func,
                gx,
                1,
                1,
                64,
                1,
                1,
                0,
                stream as CUstream,
                params.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            if rc != CUDA_SUCCESS {
                return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
            }
        }
        Ok(())
    })
}

fn c_int_to_op(v: c_int) -> Result<CublasOperationT, CublasStatusT> {
    match v {
        0 => Ok(CublasOperationT::CUBLAS_OP_N),
        1 => Ok(CublasOperationT::CUBLAS_OP_T),
        2 => Ok(CublasOperationT::CUBLAS_OP_C),
        _ => Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE),
    }
}

fn c_int_to_dtype(v: c_int) -> Result<CudaDataTypeT, CublasStatusT> {
    match v {
        0 => Ok(CudaDataTypeT::CUDA_R_32F),
        1 => Ok(CudaDataTypeT::CUDA_R_64F),
        2 => Ok(CudaDataTypeT::CUDA_R_16F),
        3 => Ok(CudaDataTypeT::CUDA_R_8I),
        14 => Ok(CudaDataTypeT::CUDA_R_16BF),
        28 => Ok(CudaDataTypeT::CUDA_R_8F_E4M3),
        29 => Ok(CudaDataTypeT::CUDA_R_8F_E5M2),
        _ => Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
    }
}

fn c_int_to_compute(v: c_int) -> Result<CublasComputeTypeT, CublasStatusT> {
    match v {
        64 => Ok(CublasComputeTypeT::CUBLAS_COMPUTE_16F),
        65 => Ok(CublasComputeTypeT::CUBLAS_COMPUTE_16F_PEDANTIC),
        68 => Ok(CublasComputeTypeT::CUBLAS_COMPUTE_32F),
        69 => Ok(CublasComputeTypeT::CUBLAS_COMPUTE_32F_PEDANTIC),
        74 => Ok(CublasComputeTypeT::CUBLAS_COMPUTE_32F_FAST_16F),
        75 => Ok(CublasComputeTypeT::CUBLAS_COMPUTE_32F_FAST_16BF),
        77 => Ok(CublasComputeTypeT::CUBLAS_COMPUTE_32F_FAST_TF32),
        _ => Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
    }
}

fn write_attr<T: Copy>(
    buf: *mut c_void,
    size_in_bytes: usize,
    size_written: *mut usize,
    val: T,
) -> Result<(), CublasStatusT> {
    let needed = core::mem::size_of::<T>();
    if !size_written.is_null() {
        unsafe {
            *size_written = needed;
        }
    }
    if buf.is_null() {
        if size_in_bytes == 0 && !size_written.is_null() {
            return Ok(());
        }
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if size_in_bytes < needed {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    unsafe {
        core::ptr::write_unaligned(buf as *mut T, val);
    }
    Ok(())
}

fn read_attr<T: Copy>(buf: *const c_void, size_in_bytes: usize) -> Result<T, CublasStatusT> {
    if buf.is_null() || size_in_bytes < core::mem::size_of::<T>() {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    Ok(unsafe { core::ptr::read_unaligned(buf as *const T) })
}

#[no_mangle]
pub extern "C" fn cublasLtCreate(lightHandle: *mut CublasLtHandleT) -> CublasStatusT {
    blas_try(|| {
        if lightHandle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut inner: CublasHandleT = core::ptr::null_mut();
        let rc = cublasCreate_v2(&mut inner);
        if rc != CublasStatusT::CUBLAS_STATUS_SUCCESS {
            return Err(rc);
        }
        let mut st = state().lock().expect("cublas state lock");
        let lt_id = st.alloc_id();
        st.lt_handles.insert(
            lt_id,
            (inner as usize, std::sync::Arc::new(Mutex::new(()))),
        );
        unsafe {
            *lightHandle = lt_id as CublasLtHandleT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtDestroy(lightHandle: CublasLtHandleT) -> CublasStatusT {
    blas_try(|| {
        if lightHandle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let inner = {
            let mut st = state().lock().expect("cublas state lock");
            st.lt_handles
                .remove(&(lightHandle as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?
                .0
        };
        let rc = cublasDestroy_v2(inner as CublasHandleT);
        if rc != CublasStatusT::CUBLAS_STATUS_SUCCESS {
            return Err(rc);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescCreate(
    matmulDesc: *mut CublasLtMatmulDescT,
    computeType: CublasComputeTypeT,
    scaleType: CudaDataTypeT,
) -> CublasStatusT {
    blas_try(|| {
        if matmulDesc.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let id = st.alloc_id();
        st.lt_descs.insert(
            id,
            LtMatmulDesc {
                compute_type: computeType as c_int,
                scale_type: scaleType as c_int,
                pointer_mode: CublasPointerModeT::CUBLAS_POINTER_MODE_HOST as c_int,
                transa: CublasOperationT::CUBLAS_OP_N,
                transb: CublasOperationT::CUBLAS_OP_N,
                transc: CublasOperationT::CUBLAS_OP_N,
                epilogue: LT_EPILOGUE_DEFAULT,
                bias_ptr: 0,
                bias_type: -1,
                a_scale_ptr: 0,
                b_scale_ptr: 0,
                d_scale_ptr: 0,
                amax_d_ptr: 0,
            },
        );
        unsafe {
            *matmulDesc = id as CublasLtMatmulDescT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescDestroy(matmulDesc: CublasLtMatmulDescT) -> CublasStatusT {
    blas_try(|| {
        if matmulDesc.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        st.lt_descs
            .remove(&(matmulDesc as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescSetAttribute(
    matmulDesc: CublasLtMatmulDescT,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> CublasStatusT {
    blas_try(|| {
        if matmulDesc.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let is_ptr_attr = matches!(
            attr,
            LT_DESC_BIAS_POINTER
                | LT_DESC_A_SCALE_POINTER
                | LT_DESC_B_SCALE_POINTER
                | LT_DESC_D_SCALE_POINTER
                | LT_DESC_AMAX_D_POINTER
        );
        let ptr_val = if is_ptr_attr {
            read_attr::<u64>(buf, sizeInBytes)?
        } else {
            0
        };
        let val = if is_ptr_attr {
            0
        } else {
            read_attr::<c_int>(buf, sizeInBytes)?
        };
        let mut st = state().lock().expect("cublas state lock");
        let desc = st
            .lt_descs
            .get_mut(&(matmulDesc as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        match attr {
            LT_DESC_EPILOGUE => {
                lt_epilogue_flags(val)?;
                desc.epilogue = val;
            }
            LT_DESC_BIAS_POINTER => desc.bias_ptr = ptr_val,
            LT_DESC_BIAS_DATA_TYPE => {
                if val != -1 {
                    let _ = c_int_to_dtype(val)?;
                }
                desc.bias_type = val;
            }
            LT_DESC_A_SCALE_POINTER => desc.a_scale_ptr = ptr_val,
            LT_DESC_B_SCALE_POINTER => desc.b_scale_ptr = ptr_val,
            LT_DESC_D_SCALE_POINTER => desc.d_scale_ptr = ptr_val,
            LT_DESC_AMAX_D_POINTER => desc.amax_d_ptr = ptr_val,
            0 => {
                let _ = c_int_to_compute(val)?;
                desc.compute_type = val;
            }
            1 => {
                let _ = c_int_to_dtype(val)?;
                desc.scale_type = val;
            }
            2 => {
                if val != 0 && val != 1 {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                if val == 1 {
                    return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
                }
                desc.pointer_mode = val;
            }
            3 => desc.transa = c_int_to_op(val)?,
            4 => desc.transb = c_int_to_op(val)?,
            5 => desc.transc = c_int_to_op(val)?,
            _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulDescGetAttribute(
    matmulDesc: CublasLtMatmulDescT,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatusT {
    blas_try(|| {
        if matmulDesc.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        let desc = *st
            .lt_descs
            .get(&(matmulDesc as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        match attr {
            0 => write_attr(buf, sizeInBytes, sizeWritten, desc.compute_type),
            1 => write_attr(buf, sizeInBytes, sizeWritten, desc.scale_type),
            2 => write_attr(buf, sizeInBytes, sizeWritten, desc.pointer_mode),
            3 => write_attr(buf, sizeInBytes, sizeWritten, desc.transa as c_int),
            4 => write_attr(buf, sizeInBytes, sizeWritten, desc.transb as c_int),
            5 => write_attr(buf, sizeInBytes, sizeWritten, desc.transc as c_int),
            LT_DESC_EPILOGUE => write_attr(buf, sizeInBytes, sizeWritten, desc.epilogue),
            LT_DESC_BIAS_POINTER => write_attr(buf, sizeInBytes, sizeWritten, desc.bias_ptr),
            LT_DESC_BIAS_DATA_TYPE => write_attr(buf, sizeInBytes, sizeWritten, desc.bias_type),
            LT_DESC_A_SCALE_POINTER => write_attr(buf, sizeInBytes, sizeWritten, desc.a_scale_ptr),
            LT_DESC_B_SCALE_POINTER => write_attr(buf, sizeInBytes, sizeWritten, desc.b_scale_ptr),
            LT_DESC_D_SCALE_POINTER => write_attr(buf, sizeInBytes, sizeWritten, desc.d_scale_ptr),
            LT_DESC_AMAX_D_POINTER => write_attr(buf, sizeInBytes, sizeWritten, desc.amax_d_ptr),
            _ => Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
        }
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutCreate(
    matLayout: *mut CublasLtMatrixLayoutT,
    dataType: CudaDataTypeT,
    rows: u64,
    cols: u64,
    ld: i64,
) -> CublasStatusT {
    blas_try(|| {
        if matLayout.is_null() || ld <= 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let id = st.alloc_id();
        st.lt_layouts.insert(
            id,
            LtMatrixLayout {
                data_type: dataType as c_int,
                order: CublasLtOrderT::CUBLASLT_ORDER_COL,
                rows,
                cols,
                ld,
                batch_count: 1,
                strided_batch_offset: 0,
            },
        );
        unsafe {
            *matLayout = id as CublasLtMatrixLayoutT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutDestroy(matLayout: CublasLtMatrixLayoutT) -> CublasStatusT {
    blas_try(|| {
        if matLayout.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        st.lt_layouts
            .remove(&(matLayout as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutSetAttribute(
    matLayout: CublasLtMatrixLayoutT,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> CublasStatusT {
    blas_try(|| {
        if matLayout.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let layout = st
            .lt_layouts
            .get_mut(&(matLayout as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        match attr {
            0 => {
                let v = read_attr::<c_int>(buf, sizeInBytes)?;
                let _ = c_int_to_dtype(v)?;
                layout.data_type = v;
            }
            1 => {
                let v = read_attr::<c_int>(buf, sizeInBytes)?;
                layout.order = match v {
                    0 => CublasLtOrderT::CUBLASLT_ORDER_COL,
                    1 => CublasLtOrderT::CUBLASLT_ORDER_ROW,
                    _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
                };
            }
            2 => layout.rows = read_attr::<u64>(buf, sizeInBytes)?,
            3 => layout.cols = read_attr::<u64>(buf, sizeInBytes)?,
            4 => {
                let v = read_attr::<i64>(buf, sizeInBytes)?;
                if v <= 0 {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                layout.ld = v;
            }
            5 => {
                let v = read_attr::<i32>(buf, sizeInBytes)?;
                if v <= 0 {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                layout.batch_count = v;
            }
            6 => {
                let v = read_attr::<i64>(buf, sizeInBytes)?;
                if v < 0 {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
                layout.strided_batch_offset = v;
            }
            _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatrixLayoutGetAttribute(
    matLayout: CublasLtMatrixLayoutT,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatusT {
    blas_try(|| {
        if matLayout.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        let layout = *st
            .lt_layouts
            .get(&(matLayout as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        match attr {
            0 => write_attr(buf, sizeInBytes, sizeWritten, layout.data_type),
            1 => write_attr(buf, sizeInBytes, sizeWritten, layout.order as c_int),
            2 => write_attr(buf, sizeInBytes, sizeWritten, layout.rows),
            3 => write_attr(buf, sizeInBytes, sizeWritten, layout.cols),
            4 => write_attr(buf, sizeInBytes, sizeWritten, layout.ld),
            5 => write_attr(buf, sizeInBytes, sizeWritten, layout.batch_count),
            6 => write_attr(buf, sizeInBytes, sizeWritten, layout.strided_batch_offset),
            _ => Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
        }
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceCreate(
    pref: *mut CublasLtMatmulPreferenceT,
) -> CublasStatusT {
    blas_try(|| {
        if pref.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let id = st.alloc_id();
        st.lt_prefs.insert(
            id,
            LtPreference {
                max_workspace_bytes: 0,
                search_mode: 0,
            },
        );
        unsafe {
            *pref = id as CublasLtMatmulPreferenceT;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceDestroy(
    pref: CublasLtMatmulPreferenceT,
) -> CublasStatusT {
    blas_try(|| {
        if pref.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        st.lt_prefs
            .remove(&(pref as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceSetAttribute(
    pref: CublasLtMatmulPreferenceT,
    attr: c_int,
    buf: *const c_void,
    sizeInBytes: usize,
) -> CublasStatusT {
    blas_try(|| {
        if pref.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let mut st = state().lock().expect("cublas state lock");
        let entry = st
            .lt_prefs
            .get_mut(&(pref as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        match attr {
            0 => entry.search_mode = read_attr::<u32>(buf, sizeInBytes)?,
            1 => entry.max_workspace_bytes = read_attr::<u64>(buf, sizeInBytes)?,
            2..=12 => {}
            _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulPreferenceGetAttribute(
    pref: CublasLtMatmulPreferenceT,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatusT {
    blas_try(|| {
        if pref.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        let entry = *st
            .lt_prefs
            .get(&(pref as usize))
            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
        match attr {
            0 => write_attr(buf, sizeInBytes, sizeWritten, entry.search_mode),
            1 => write_attr(buf, sizeInBytes, sizeWritten, entry.max_workspace_bytes),
            _ => Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
        }
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoGetHeuristic(
    lightHandle: CublasLtHandleT,
    operationDesc: CublasLtMatmulDescT,
    Adesc: CublasLtMatrixLayoutT,
    Bdesc: CublasLtMatrixLayoutT,
    Cdesc: CublasLtMatrixLayoutT,
    Ddesc: CublasLtMatrixLayoutT,
    preference: CublasLtMatmulPreferenceT,
    requestedAlgoCount: c_int,
    heuristicResultsArray: *mut CublasLtMatmulHeuristicResultT,
    returnAlgoCount: *mut c_int,
) -> CublasStatusT {
    blas_try(|| {
        if lightHandle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if operationDesc.is_null()
            || Adesc.is_null()
            || Bdesc.is_null()
            || Cdesc.is_null()
            || Ddesc.is_null()
            || preference.is_null()
            || requestedAlgoCount <= 0
            || heuristicResultsArray.is_null()
            || returnAlgoCount.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let st = state().lock().expect("cublas state lock");
        if !st.lt_handles.contains_key(&(lightHandle as usize)) {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if !st.lt_descs.contains_key(&(operationDesc as usize))
            || !st.lt_layouts.contains_key(&(Adesc as usize))
            || !st.lt_layouts.contains_key(&(Bdesc as usize))
            || !st.lt_layouts.contains_key(&(Cdesc as usize))
            || !st.lt_layouts.contains_key(&(Ddesc as usize))
            || !st.lt_prefs.contains_key(&(preference as usize))
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        drop(st);

        unsafe {
            *heuristicResultsArray = CublasLtMatmulHeuristicResultT {
                algo: CublasLtMatmulAlgoT { data: [1, 0, 0, 0, 0, 0, 0, 0] },
                workspaceSize: 0,
                state: CublasStatusT::CUBLAS_STATUS_SUCCESS,
                wavesCount: 1.0,
                reserved: [0; 4],
            };
            *returnAlgoCount = 1;
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn cublasLtMatmul(
    lightHandle: CublasLtHandleT,
    computeDesc: CublasLtMatmulDescT,
    alpha: *const c_void,
    A: *const c_void,
    Adesc: CublasLtMatrixLayoutT,
    B: *const c_void,
    Bdesc: CublasLtMatrixLayoutT,
    beta: *const c_void,
    C: *const c_void,
    Cdesc: CublasLtMatrixLayoutT,
    D: *mut c_void,
    Ddesc: CublasLtMatrixLayoutT,
    _algo: *const CublasLtMatmulAlgoT,
    _workspace: *mut c_void,
    _workspaceSizeInBytes: usize,
    stream: CudaStreamT,
) -> CublasStatusT {
    blas_try(|| {
        if lightHandle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if computeDesc.is_null()
            || Adesc.is_null()
            || Bdesc.is_null()
            || Cdesc.is_null()
            || Ddesc.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let ((cublas_id, lt_lock), desc, la, lb, lc, ld_out) = {
            let st = state().lock().expect("cublas state lock");
            let h = st
                .lt_handles
                .get(&(lightHandle as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?
                .clone();
            let desc = *st
                .lt_descs
                .get(&(computeDesc as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            let la = *st
                .lt_layouts
                .get(&(Adesc as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            let lb = *st
                .lt_layouts
                .get(&(Bdesc as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            let lc = *st
                .lt_layouts
                .get(&(Cdesc as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            let ld_out = *st
                .lt_layouts
                .get(&(Ddesc as usize))
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            (h, desc, la, lb, lc, ld_out)
        };

        if lc.rows != ld_out.rows || lc.cols != ld_out.cols || lc.order != ld_out.order {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if la.order != lb.order || la.order != lc.order {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
        }
        if ld_out.batch_count <= 0
            || la.batch_count != ld_out.batch_count
            || lb.batch_count != ld_out.batch_count
            || lc.batch_count != ld_out.batch_count
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let compute_type = c_int_to_compute(desc.compute_type)?;
        let _scale_type = c_int_to_dtype(desc.scale_type)?;
        let a_type = c_int_to_dtype(la.data_type)?;
        let b_type = c_int_to_dtype(lb.data_type)?;
        let c_type = c_int_to_dtype(lc.data_type)?;
        let d_type = c_int_to_dtype(ld_out.data_type)?;
        if c_type != d_type {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let lt_ep_flags = lt_epilogue_flags(desc.epilogue)?;
        let a_elem = lt_elem_of(a_type);
        let b_elem = lt_elem_of(b_type);
        let needs_lt_kernel = lt_ep_flags != 0
            || desc.a_scale_ptr != 0
            || desc.b_scale_ptr != 0
            || matches!(a_elem, Some(fast_kernels::LtElem::E4m3 | fast_kernels::LtElem::E5m2))
            || matches!(b_elem, Some(fast_kernels::LtElem::E4m3 | fast_kernels::LtElem::E5m2));
        let (alpha_f32, beta_f32, prec) = if needs_lt_kernel {
            if alpha.is_null() || beta.is_null() {
                return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
            }
            let scalars = match c_int_to_dtype(desc.scale_type)? {
                CudaDataTypeT::CUDA_R_16F => unsafe {
                    (
                        f16_bits_to_f32(*(alpha as *const u16)),
                        f16_bits_to_f32(*(beta as *const u16)),
                    )
                },
                CudaDataTypeT::CUDA_R_32F => unsafe { (*(alpha as *const f32), *(beta as *const f32)) },
                _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
            };
            (scalars.0, scalars.1, GemmPrecision::F32)
        } else {
            resolve_gemm_ex_precision_and_scalars(alpha, a_type, b_type, beta, d_type, compute_type)?
        };
        if needs_lt_kernel {
            let (Some(ae), Some(be)) = (a_elem, b_elem) else {
                return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
            };
            if !fast_kernels::LT_TYPE_PAIRS.contains(&(ae, be)) {
                return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
            }
            if lt_out_kind(d_type).is_none() {
                return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
            }
            if lt_ep_flags & fast_kernels::LT_FLAG_BIAS != 0 && desc.bias_ptr == 0 {
                return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
            }
        }

        let (a_op_rows, a_op_cols) = if matches!(desc.transa, CublasOperationT::CUBLAS_OP_N) {
            (la.rows, la.cols)
        } else {
            (la.cols, la.rows)
        };
        let (b_op_rows, b_op_cols) = if matches!(desc.transb, CublasOperationT::CUBLAS_OP_N) {
            (lb.rows, lb.cols)
        } else {
            (lb.cols, lb.rows)
        };
        if a_op_rows != ld_out.rows || b_op_cols != ld_out.cols || a_op_cols != b_op_rows {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        match ld_out.order {
            CublasLtOrderT::CUBLASLT_ORDER_COL => {
                if (la.ld as u64) < la.rows
                    || (lb.ld as u64) < lb.rows
                    || (lc.ld as u64) < lc.rows
                    || (ld_out.ld as u64) < ld_out.rows
                {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
            }
            CublasLtOrderT::CUBLASLT_ORDER_ROW => {
                if (la.ld as u64) < la.cols
                    || (lb.ld as u64) < lb.cols
                    || (lc.ld as u64) < lc.cols
                    || (ld_out.ld as u64) < ld_out.cols
                {
                    return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
                }
            }
            _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
        }

        if D.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let batch_count = ld_out.batch_count;
        if core::ptr::eq(C as *mut c_void, D) && beta_f32 != 0.0 {
            if lc.ld != ld_out.ld
                || (batch_count > 1 && lc.strided_batch_offset != ld_out.strided_batch_offset)
            {
                return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
            }
        } else if !core::ptr::eq(C as *mut c_void, D)
            && beta_f32 != 0.0
            && ld_out.rows > 0
            && ld_out.cols > 0
        {
            if C.is_null() {
                return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
            }
            let dtod_async = extra_cuda_ops()
                .cu_memcpy_dtod_async
                .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED)?;
            let elem_bytes = match d_type {
                CudaDataTypeT::CUDA_R_32F => 4usize,
                CudaDataTypeT::CUDA_R_16F | CudaDataTypeT::CUDA_R_16BF => 2usize,
                CudaDataTypeT::CUDA_R_64F => 8usize,
                CudaDataTypeT::CUDA_R_8I
                | CudaDataTypeT::CUDA_R_8F_E4M3
                | CudaDataTypeT::CUDA_R_8F_E5M2 => 1usize,
            };
            let (num_lines, line_elems) = match ld_out.order {
                CublasLtOrderT::CUBLASLT_ORDER_ROW => {
                    (ld_out.rows as usize, ld_out.cols as usize)
                }
                CublasLtOrderT::CUBLASLT_ORDER_COL => {
                    (ld_out.cols as usize, ld_out.rows as usize)
                }
                _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
            };
            let c_ld = lc.ld as usize;
            let d_ld = ld_out.ld as usize;
            let line_bytes = line_elems
                .checked_mul(elem_bytes)
                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            let c_batch_stride = usize::try_from(lc.strided_batch_offset)
                .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            let d_batch_stride = usize::try_from(ld_out.strided_batch_offset)
                .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
            let c_base = C as CUdeviceptr;
            let d_base = D as CUdeviceptr;

            let dense_matrix_elems = num_lines.saturating_mul(line_elems);
            if c_ld == line_elems
                && d_ld == line_elems
                && (batch_count == 1
                    || (c_batch_stride == dense_matrix_elems
                        && d_batch_stride == dense_matrix_elems))
            {
                let total_bytes = (batch_count as usize)
                    .checked_mul(num_lines)
                    .and_then(|v| v.checked_mul(line_bytes))
                    .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                if total_bytes > 0 && dtod_async(d_base, c_base, total_bytes, stream) != CUDA_SUCCESS
                {
                    return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
                }
            } else {
                for b in 0..(batch_count as usize) {
                    let c_batch_off = b
                        .checked_mul(c_batch_stride)
                        .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    let d_batch_off = b
                        .checked_mul(d_batch_stride)
                        .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    if c_ld == line_elems && d_ld == line_elems {
                        let mat_bytes = num_lines
                            .checked_mul(line_bytes)
                            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                        let src_addr = c_base
                            .checked_add((c_batch_off.saturating_mul(elem_bytes)) as u64)
                            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                        let dst_addr = d_base
                            .checked_add((d_batch_off.saturating_mul(elem_bytes)) as u64)
                            .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                        if dtod_async(dst_addr, src_addr, mat_bytes, stream) != CUDA_SUCCESS {
                            return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
                        }
                    } else {
                        for line in 0..num_lines {
                            let src_elem = c_batch_off
                                .checked_add(
                                    line.checked_mul(c_ld)
                                        .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                                )
                                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                            let dst_elem = d_batch_off
                                .checked_add(
                                    line.checked_mul(d_ld)
                                        .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                                )
                                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                            let src_addr = c_base
                                .checked_add(
                                    (src_elem
                                        .checked_mul(elem_bytes)
                                        .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?)
                                        as u64,
                                )
                                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                            let dst_addr = d_base
                                .checked_add(
                                    (dst_elem
                                        .checked_mul(elem_bytes)
                                        .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?)
                                        as u64,
                                )
                                .ok_or(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                            if dtod_async(dst_addr, src_addr, line_bytes, stream) != CUDA_SUCCESS {
                                return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
                            }
                        }
                    }
                }
            }
        }
        let (transa, transb, m, n, k, a_ptr, lda, stride_a, b_ptr, ldb, stride_b, ldc, stride_c) =
            match ld_out.order {
                CublasLtOrderT::CUBLASLT_ORDER_COL => {
                    let m = c_int::try_from(ld_out.rows)
                        .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    let n = c_int::try_from(ld_out.cols)
                        .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    let k_raw = if matches!(desc.transa, CublasOperationT::CUBLAS_OP_N) {
                        la.cols
                    } else {
                        la.rows
                    };
                    let k = c_int::try_from(k_raw)
                        .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    (
                        desc.transa,
                        desc.transb,
                        m,
                        n,
                        k,
                        A,
                        c_int::try_from(la.ld)
                            .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                        la.strided_batch_offset as c_longlong,
                        B,
                        c_int::try_from(lb.ld)
                            .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                        lb.strided_batch_offset as c_longlong,
                        c_int::try_from(ld_out.ld)
                            .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                        ld_out.strided_batch_offset as c_longlong,
                    )
                }
                CublasLtOrderT::CUBLASLT_ORDER_ROW => {
                    let m = c_int::try_from(ld_out.cols)
                        .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    let n = c_int::try_from(ld_out.rows)
                        .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    let k_raw = if matches!(desc.transa, CublasOperationT::CUBLAS_OP_N) {
                        la.cols
                    } else {
                        la.rows
                    };
                    let k = c_int::try_from(k_raw)
                        .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?;
                    (
                        desc.transb,
                        desc.transa,
                        m,
                        n,
                        k,
                        B,
                        c_int::try_from(lb.ld)
                            .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                        lb.strided_batch_offset as c_longlong,
                        A,
                        c_int::try_from(la.ld)
                            .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                        la.strided_batch_offset as c_longlong,
                        c_int::try_from(ld_out.ld)
                            .map_err(|_| CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)?,
                        ld_out.strided_batch_offset as c_longlong,
                    )
                }
                _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
            };

        let _guard = lt_lock.lock().expect("lt launch serializer lock");
        let prev_stream = {
            let mut st = state().lock().expect("cublas state lock");
            let entry = st
                .handles
                .get_mut(&cublas_id)
                .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED)?;
            let prev = entry.stream;
            entry.stream = stream as usize;
            prev
        };
        let res = if needs_lt_kernel {
            let row_major = matches!(ld_out.order, CublasLtOrderT::CUBLASLT_ORDER_ROW);
            // Row-major layouts are computed as the transposed column-major product, which swaps
            // the operand roles (and their scales) and makes the per-D-row bias column-indexed.
            let (ae, be, sa_ptr, sb_ptr) = if row_major {
                (b_elem, a_elem, desc.b_scale_ptr, desc.a_scale_ptr)
            } else {
                (a_elem, b_elem, desc.a_scale_ptr, desc.b_scale_ptr)
            };
            let bias_type = if desc.bias_type == -1 {
                d_type
            } else {
                c_int_to_dtype(desc.bias_type)?
            };
            let mut flags = lt_ep_flags;
            if flags & fast_kernels::LT_FLAG_BIAS != 0 {
                let bt = match bias_type {
                    CudaDataTypeT::CUDA_R_32F => 0,
                    CudaDataTypeT::CUDA_R_16F => 1,
                    CudaDataTypeT::CUDA_R_16BF => 2,
                    _ => return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
                };
                flags |= bt << fast_kernels::LT_FLAG_BIAS_TYPE_SHIFT;
                if row_major {
                    flags |= fast_kernels::LT_FLAG_BIAS_BY_COL;
                }
            }
            dispatch_gemm_lt(
                cublas_id as CublasHandleT,
                LtGemmArgs {
                    transa,
                    transb,
                    m,
                    n,
                    k,
                    alpha: alpha_f32,
                    a_ptr,
                    lda,
                    stride_a,
                    b_ptr,
                    ldb,
                    stride_b,
                    beta: beta_f32,
                    d_ptr: D,
                    ldc,
                    stride_c,
                    batch_count,
                    a_elem: ae.ok_or(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED)?,
                    b_elem: be.ok_or(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED)?,
                    out_kind: lt_out_kind(d_type).ok_or(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED)?,
                    bias_ptr: desc.bias_ptr,
                    a_scale_ptr: sa_ptr,
                    b_scale_ptr: sb_ptr,
                    flags,
                },
            )
        } else {
            dispatch_gemm(
                cublas_id as CublasHandleT,
                transa,
                transb,
                m,
                n,
                k,
                alpha_f32,
                a_ptr,
                lda,
                stride_a,
                b_ptr,
                ldb,
                stride_b,
                beta_f32,
                D,
                ldc,
                stride_c,
                batch_count,
                prec,
            )
        };
        {
            let mut st = state().lock().expect("cublas state lock");
            if let Some(entry) = st.handles.get_mut(&cublas_id) {
                entry.stream = prev_stream;
            }
        }
        res
    })
}

const LT_EPILOGUE_DEFAULT: c_int = 1;
const LT_DESC_EPILOGUE: c_int = 7;
const LT_DESC_BIAS_POINTER: c_int = 8;
const LT_DESC_BIAS_DATA_TYPE: c_int = 9;
const LT_DESC_A_SCALE_POINTER: c_int = 17;
const LT_DESC_B_SCALE_POINTER: c_int = 18;
const LT_DESC_D_SCALE_POINTER: c_int = 20;
const LT_DESC_AMAX_D_POINTER: c_int = 21;

/// Maps a `cublasLtEpilogue_t` value onto the generated kernel's `flags` (activation + bias bit).
fn lt_epilogue_flags(epilogue: c_int) -> Result<u32, CublasStatusT> {
    use fast_kernels::{LT_FLAG_BIAS, LT_FLAG_GELU, LT_FLAG_RELU};
    match epilogue {
        1 => Ok(0),
        2 => Ok(LT_FLAG_RELU),
        4 => Ok(LT_FLAG_BIAS),
        6 => Ok(LT_FLAG_RELU | LT_FLAG_BIAS),
        32 => Ok(LT_FLAG_GELU),
        36 => Ok(LT_FLAG_GELU | LT_FLAG_BIAS),
        _ => Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED),
    }
}

fn lt_elem_of(t: CudaDataTypeT) -> Option<fast_kernels::LtElem> {
    use fast_kernels::LtElem;
    match t {
        CudaDataTypeT::CUDA_R_32F => Some(LtElem::F32),
        CudaDataTypeT::CUDA_R_16F => Some(LtElem::F16),
        CudaDataTypeT::CUDA_R_16BF => Some(LtElem::Bf16),
        CudaDataTypeT::CUDA_R_8F_E4M3 => Some(LtElem::E4m3),
        CudaDataTypeT::CUDA_R_8F_E5M2 => Some(LtElem::E5m2),
        _ => None,
    }
}

fn lt_out_kind(t: CudaDataTypeT) -> Option<u32> {
    match t {
        CudaDataTypeT::CUDA_R_32F => Some(fast_kernels::LT_OUT_F32),
        CudaDataTypeT::CUDA_R_16F => Some(fast_kernels::LT_OUT_F16),
        CudaDataTypeT::CUDA_R_16BF => Some(fast_kernels::LT_OUT_BF16),
        _ => None,
    }
}

/// Arguments of one cuBLASLt kernel launch (column-major view).
struct LtGemmArgs {
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a_ptr: *const c_void,
    lda: c_int,
    stride_a: c_longlong,
    b_ptr: *const c_void,
    ldb: c_int,
    stride_b: c_longlong,
    beta: f32,
    d_ptr: *mut c_void,
    ldc: c_int,
    stride_c: c_longlong,
    batch_count: c_int,
    a_elem: fast_kernels::LtElem,
    b_elem: fast_kernels::LtElem,
    out_kind: u32,
    bias_ptr: u64,
    a_scale_ptr: u64,
    b_scale_ptr: u64,
    flags: u32,
}

/// Launches the generated `amda_gemm_lt_{a}_{b}` kernel (FP8 decode, scales, fused epilogue).
fn dispatch_gemm_lt(handle: CublasHandleT, args: LtGemmArgs) -> Result<(), CublasStatusT> {
    if handle.is_null() {
        return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    if args.m < 0 || args.n < 0 || args.k < 0 || args.batch_count <= 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    if args.m == 0 || args.n == 0 {
        return Ok(());
    }
    let (kernels, stream) = load_gemm_kernels_if_needed(handle as usize)?;
    if kernels.fast.module == 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
    }
    let api = resolve_cuda_api()?;
    let mut func: CUfunction = core::ptr::null_mut();
    let mut tile_edge = fast_kernels::TILE_MN;
    // Prefer CDNA Matrix-Core `amda_tile{128,}_gemm_lt_*` when loaded (FP16, BF16, E4M3, E5M2),
    // falling back to the portable PTX `amda_gemm_lt_*` kernel (e.g. F32, RDNA, or MockBackend).
    if kernels.fast.tile_module != 0 {
        let base_lt = fast_kernels::lt_kernel_name(args.a_elem, args.b_elem);
        if use_tile128(args.m as u32, args.n as u32, args.batch_count as u32) {
            let tile128_name = base_lt.replacen("amda_gemm_lt_", "amda_tile128_gemm_lt_", 1);
            if let Ok(tcname) = CString::new(tile128_name) {
                let _ = (api.cu_module_get_function)(
                    &mut func,
                    kernels.fast.tile_module as CUmodule,
                    tcname.as_ptr(),
                );
                if !func.is_null() {
                    tile_edge = TILE128_MN;
                }
            }
        }
        if func.is_null() {
            let tile_name = base_lt.replacen("amda_gemm_lt_", "amda_tile_gemm_lt_", 1);
            if let Ok(tcname) = CString::new(tile_name) {
                let _ = (api.cu_module_get_function)(
                    &mut func,
                    kernels.fast.tile_module as CUmodule,
                    tcname.as_ptr(),
                );
            }
        }
    }
    if func.is_null() {
        let cname = CString::new(fast_kernels::lt_kernel_name(args.a_elem, args.b_elem))
            .map_err(|_| CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR)?;
        if (api.cu_module_get_function)(&mut func, kernels.fast.module as CUmodule, cname.as_ptr())
            != CUDA_SUCCESS
        {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
        }
    }

    let mut d_a = args.a_ptr as CUdeviceptr;
    let mut d_b = args.b_ptr as CUdeviceptr;
    let mut d_c = args.d_ptr as CUdeviceptr;
    let mut m = args.m as u32;
    let mut n = args.n as u32;
    let mut k = args.k as u32;
    let mut lda = args.lda as u32;
    let mut ldb = args.ldb as u32;
    let mut ldc = args.ldc as u32;
    let mut sa = args.stride_a as u64;
    let mut sb = args.stride_b as u64;
    let mut sc = args.stride_c as u64;
    let mut ta: u32 = u32::from(!matches!(args.transa, CublasOperationT::CUBLAS_OP_N));
    let mut tb: u32 = u32::from(!matches!(args.transb, CublasOperationT::CUBLAS_OP_N));
    let mut alpha = args.alpha;
    let mut beta = args.beta;
    let mut out_kind = args.out_kind;
    let mut bias = args.bias_ptr;
    let mut a_scale = args.a_scale_ptr;
    let mut b_scale = args.b_scale_ptr;
    let mut flags = args.flags;
    let mut params: [*mut c_void; 21] = [
        (&mut d_a as *mut CUdeviceptr).cast(),
        (&mut d_b as *mut CUdeviceptr).cast(),
        (&mut d_c as *mut CUdeviceptr).cast(),
        (&mut m as *mut u32).cast(),
        (&mut n as *mut u32).cast(),
        (&mut k as *mut u32).cast(),
        (&mut lda as *mut u32).cast(),
        (&mut ldb as *mut u32).cast(),
        (&mut ldc as *mut u32).cast(),
        (&mut sa as *mut u64).cast(),
        (&mut sb as *mut u64).cast(),
        (&mut sc as *mut u64).cast(),
        (&mut ta as *mut u32).cast(),
        (&mut tb as *mut u32).cast(),
        (&mut alpha as *mut f32).cast(),
        (&mut beta as *mut f32).cast(),
        (&mut out_kind as *mut u32).cast(),
        (&mut bias as *mut u64).cast(),
        (&mut a_scale as *mut u64).cast(),
        (&mut b_scale as *mut u64).cast(),
        (&mut flags as *mut u32).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        func,
        (args.m as u32).div_ceil(tile_edge),
        (args.n as u32).div_ceil(tile_edge),
        args.batch_count as u32,
        fast_kernels::FAST_BLOCK_THREADS,
        1,
        1,
        0,
        stream as CUstream,
        params.as_mut_ptr(),
        core::ptr::null_mut(),
    );
    if rc == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
    }
}

/// Grouped-Query Scaled Dot-Product FlashAttention-2 (`Q, K, V -> O`, contiguous `[batch, heads, seq, head_dim]`
/// FP16 tensors with FP32 online-softmax accumulation and `head_dim <= 128`).
#[allow(clippy::too_many_arguments)]
#[no_mangle]
pub extern "C" fn amdaFlashAttentionF16(
    handle: CublasHandleT,
    Q: *const c_void,
    K: *const c_void,
    V: *const c_void,
    O: *mut c_void,
    batch_size: c_int,
    num_heads_q: c_int,
    num_heads_kv: c_int,
    seq_q: c_int,
    seq_kv: c_int,
    head_dim: c_int,
    scale: f32,
    causal: c_int,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if batch_size < 0
            || num_heads_q <= 0
            || num_heads_kv <= 0
            || (num_heads_q % num_heads_kv) != 0
            || seq_q < 0
            || seq_kv < 0
            || head_dim <= 0
            || head_dim > 128
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if batch_size == 0 || seq_q == 0 {
            return Ok(());
        }
        if Q.is_null() || O.is_null() || (seq_kv > 0 && (K.is_null() || V.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let (kernels, stream) = load_gemm_kernels_if_needed(handle as usize)?;
        if kernels.fast.flash_ptx_f16 == 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
        }
        let api = resolve_cuda_api()?;

        let mut d_q = Q as CUdeviceptr;
        let mut d_k = K as CUdeviceptr;
        let mut d_v = V as CUdeviceptr;
        let mut d_o = O as CUdeviceptr;
        let mut nh_q = num_heads_q as u32;
        let mut nh_kv = num_heads_kv as u32;
        let mut sq = seq_q as u32;
        let mut skv = seq_kv as u32;
        let mut d = head_dim as u32;
        let mut sc = scale;
        let mut caus: u32 = u32::from(causal != 0);
        let mut q_off: u32 = if caus != 0 {
            skv.saturating_sub(sq)
        } else {
            0
        };
        let mut params: [*mut c_void; 12] = [
            (&mut d_q as *mut CUdeviceptr).cast(),
            (&mut d_k as *mut CUdeviceptr).cast(),
            (&mut d_v as *mut CUdeviceptr).cast(),
            (&mut d_o as *mut CUdeviceptr).cast(),
            (&mut nh_q as *mut u32).cast(),
            (&mut nh_kv as *mut u32).cast(),
            (&mut sq as *mut u32).cast(),
            (&mut skv as *mut u32).cast(),
            (&mut d as *mut u32).cast(),
            (&mut sc as *mut f32).cast(),
            (&mut caus as *mut u32).cast(),
            (&mut q_off as *mut u32).cast(),
        ];

        let (func, gx, bx) = if kernels.fast.flash_module != 0 {
            if sq <= 4 {
                (kernels.fast.flash_decode_f16 as CUfunction, sq, 256u32)
            } else {
                (
                    kernels.fast.flash_mfma_f16 as CUfunction,
                    sq.div_ceil(32),
                    128u32,
                )
            }
        } else {
            (kernels.fast.flash_ptx_f16 as CUfunction, sq, 32u32)
        };

        let rc = (api.cu_launch_kernel)(
            func,
            gx,
            nh_q,
            batch_size as u32,
            bx,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

/// Executes Quantized `Q4_0 × F32 -> F32` GEMV (`y[r] = sum_c dequant(W_q4_0[r, c]) * x_f32[c]`)
/// where each `Q4_0` block packs `32` 4-bit weights into `18` bytes (`f16` scale + `16` nibble bytes).
///
/// Dispatches the native 64-lane Wave64 / Wave32 vectorized `amda_q4_gemv_f32` kernel on hardware
/// (unless `AMDA_FORCE_PTX_Q4_GEMV=1` or `AMDA_CUBLAS_NO_MFMA=1`), and falls back to the 1-warp
/// barrier-free `amda_gemv_q4_0_f32_ptx` PTX kernel on `MockBackend` and Tier 0 zero-LLVM hosts.
#[no_mangle]
pub extern "C" fn amdaGemvQ4_0F32(
    handle: CublasHandleT,
    rows: c_int,
    cols: c_int,
    W_q4_0: *const c_void,
    x_f32: *const f32,
    y_f32: *mut f32,
) -> CublasStatusT {
    blas_try(|| {
        if handle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if rows < 0 || cols < 0 || (cols % 32) != 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if rows == 0 {
            return Ok(());
        }
        if y_f32.is_null() || (cols > 0 && (W_q4_0.is_null() || x_f32.is_null())) {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }

        let (kernels, stream) = load_gemm_kernels_if_needed(handle as usize)?;
        let force_ptx = std::env::var("AMDA_FORCE_PTX_Q4_GEMV").as_deref() == Ok("1");
        let (func, gx, bx) = if !force_ptx && kernels.fast.q4_native_fn != 0 {
            (
                kernels.fast.q4_native_fn as CUfunction,
                (rows as u32).div_ceil(4),
                256u32,
            )
        } else if kernels.fast.q4_ptx_fn != 0 {
            (kernels.fast.q4_ptx_fn as CUfunction, rows as u32, 32u32)
        } else {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED);
        };

        let api = resolve_cuda_api()?;
        let mut d_w = W_q4_0 as CUdeviceptr;
        let mut d_x = x_f32 as CUdeviceptr;
        let mut d_y = y_f32 as CUdeviceptr;
        let mut r_u32 = rows as u32;
        let mut c_u32 = cols as u32;
        let mut params: [*mut c_void; 5] = [
            (&mut d_w as *mut CUdeviceptr).cast(),
            (&mut d_x as *mut CUdeviceptr).cast(),
            (&mut d_y as *mut CUdeviceptr).cast(),
            (&mut r_u32 as *mut u32).cast(),
            (&mut c_u32 as *mut u32).cast(),
        ];

        let rc = (api.cu_launch_kernel)(
            func,
            gx,
            1,
            1,
            bx,
            1,
            1,
            0,
            stream as CUstream,
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        );
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_compiler::{
        compile_llvm_ir_to_hsaco, compile_tier0_native, disassemble_hsaco_with_objdump,
        lower_ptx_to_ir, parse_ptx, validate_llvm_ir, verify_encoded_machine_code, Compiler,
        LlvmToolchain, TierPolicy,
    };
    use amda_cuda::{cudaFree, cudaMalloc, cudaMemcpy, cudaSetDevice, CudaErrorT, CudaMemcpyKind};
    use amda_elf::IsaTarget;

    static BLAS_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127;
        let mant = bits & 0x007F_FFFF;
        if exp > 15 {
            return sign | 0x7C00;
        }
        if exp < -14 {
            return sign;
        }
        let e16 = ((exp + 15) as u16) << 10;
        let m16 = ((mant + 0x1000) >> 13) as u16;
        sign | e16 | (m16 & 0x03FF)
    }

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_col_gemm_batch(
        m: usize,
        n: usize,
        k: usize,
        ta: bool,
        tb: bool,
        alpha: f32,
        a: &[f32],
        lda: usize,
        stride_a: usize,
        b: &[f32],
        ldb: usize,
        stride_b: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
        stride_c: usize,
        batches: usize,
    ) {
        for batch in 0..batches {
            let a_off = batch * stride_a;
            let b_off = batch * stride_b;
            let c_off = batch * stride_c;
            for col in 0..n {
                for row in 0..m {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        let va = if ta {
                            a[a_off + p + row * lda]
                        } else {
                            a[a_off + row + p * lda]
                        };
                        let vb = if tb {
                            b[b_off + col + p * ldb]
                        } else {
                            b[b_off + p + col * ldb]
                        };
                        sum = va.mul_add(vb, sum);
                    }
                    let c_idx = c_off + row + col * ldc;
                    let prev = if beta == 0.0 { 0.0 } else { beta * c[c_idx] };
                    c[c_idx] = alpha * sum + prev;
                }
            }
        }
    }

    #[test]
    fn cublas_gemm_kernels_pass_llvm_and_tier0_verification() {
        let ptx_src = crate::kernels::gemm_kernels_ptx_source();
        let compiler = Compiler::with_cache_dir(None);
        let toolchain = LlvmToolchain::discover();
        let ptx_mod = parse_ptx(ptx_src).expect("gemm PTX parse");
        assert_eq!(ptx_mod.kernels.len(), 8);
        for target in [IsaTarget::Gfx1100, IsaTarget::Gfx942] {
            let art1 = compiler
                .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier1)
                .expect("Tier 1 GEMM compile");
            assert!(!art1.hsaco.is_empty());

            let ir = lower_ptx_to_ir(&ptx_mod, target).expect("GEMM IR lower");
            let llvm_owned;
            let llvm = match art1.llvm_ir.as_deref() {
                Some(s) => s,
                None => {
                    llvm_owned = amda_compiler::emit_llvm_ir(&ir, target);
                    &llvm_owned
                }
            };
            validate_llvm_ir(llvm).expect("GEMM LLVM IR must validate");
            if toolchain.has_codegen_tools() {
                let hsaco = compile_llvm_ir_to_hsaco(llvm, target)
                    .expect("llc/ld.lld GEMM compilation must succeed");
                assert!(!hsaco.is_empty());
            }

            let native = compile_tier0_native(&ir, target).expect("Tier 0 GEMM compile");
            assert_eq!(native.kernels.len(), 8);
            for nk in &native.kernels {
                let decoded =
                    verify_encoded_machine_code(&nk.machine_code, target).expect("ISA verify");
                assert!(!decoded.is_empty());
            }

            let art0 = compiler
                .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier0)
                .expect("Tier 0 HSACO compile");
            if let Some(txt) =
                disassemble_hsaco_with_objdump(&art0.hsaco, target).expect("objdump check")
            {
                assert!(!txt.is_empty());
            }
        }
    }

    #[test]
    fn cublas_fast_kernels_compile_and_match_cpu_across_tiles_and_gemv() {
        let ptx_src = crate::fast_kernels::fast_gemm_kernels_ptx_source();
        let ptx_mod = parse_ptx(ptx_src).expect("fast PTX parse");
        assert_eq!(ptx_mod.kernels.len(), 14);
        let compiler = Compiler::with_cache_dir(None);
        let toolchain = LlvmToolchain::discover();
        for target in [IsaTarget::Gfx942, IsaTarget::Gfx1100] {
            let art = compiler
                .compile_ptx_with_policy(ptx_src, target, TierPolicy::ForceTier1)
                .expect("fast kernels Tier 1 compile");
            assert!(!art.hsaco.is_empty());
            let ir = lower_ptx_to_ir(&ptx_mod, target).expect("fast PTX IR lower");
            let llvm_owned;
            let llvm = match art.llvm_ir.as_deref() {
                Some(s) => s,
                None => {
                    llvm_owned = amda_compiler::emit_llvm_ir(&ir, target);
                    &llvm_owned
                }
            };
            validate_llvm_ir(llvm).expect("fast kernel LLVM IR must validate");
            if toolchain.has_codegen_tools() {
                let hsaco = compile_llvm_ir_to_hsaco(llvm, target).expect("llc fast kernels");
                assert!(!hsaco.is_empty());
            }
        }

        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        let upload = |data: &[u8]| -> *mut c_void {
            let mut d: *mut c_void = core::ptr::null_mut();
            assert_eq!(cudaMalloc(&mut d, data.len().max(4)), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(d, data.as_ptr() as *const c_void, data.len(), CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            d
        };
        let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

        // (m, n, k): GEMV-eligible skinny shapes, ragged multi-tile shapes, and a k < 16 shape.
        let shapes = [(70usize, 5usize, 45usize), (67, 66, 35), (130, 3, 70), (65, 129, 7), (9, 8, 100)];
        for &(m, n, k) in &shapes {
            for (op_a, op_b) in [
                (CublasOperationT::CUBLAS_OP_N, CublasOperationT::CUBLAS_OP_N),
                (CublasOperationT::CUBLAS_OP_T, CublasOperationT::CUBLAS_OP_N),
                (CublasOperationT::CUBLAS_OP_N, CublasOperationT::CUBLAS_OP_T),
                (CublasOperationT::CUBLAS_OP_T, CublasOperationT::CUBLAS_OP_T),
            ] {
                let ta = op_a != CublasOperationT::CUBLAS_OP_N;
                let tb = op_b != CublasOperationT::CUBLAS_OP_N;
                let (lda, a_cols) = if ta { (k + 3, m) } else { (m + 2, k) };
                let (ldb, b_cols) = if tb { (n + 1, k) } else { (k + 5, n) };
                let ldc = m + 4;
                let ha: Vec<f32> = (0..lda * a_cols).map(|i| ((i * 7 % 13) as f32) * 0.125 - 0.75).collect();
                let hb: Vec<f32> = (0..ldb * b_cols).map(|i| ((i * 5 % 11) as f32) * 0.25 - 1.0).collect();
                let hc: Vec<f32> = (0..ldc * n).map(|i| (i % 3) as f32 * 0.5).collect();
                let (alpha, beta) = (1.25f32, 0.5f32);
                let mut cpu = hc.clone();
                cpu_col_gemm_batch(m, n, k, ta, tb, alpha, &ha, lda, 0, &hb, ldb, 0, beta, &mut cpu, ldc, 0, 1);

                let (d_a, d_b, d_c) = (upload(&f32_bytes(&ha)), upload(&f32_bytes(&hb)), upload(&f32_bytes(&hc)));
                assert_eq!(
                    cublasSgemm_v2(
                        handle, op_a, op_b, m as c_int, n as c_int, k as c_int, &alpha,
                        d_a as *const f32, lda as c_int, d_b as *const f32, ldb as c_int, &beta,
                        d_c as *mut f32, ldc as c_int,
                    ),
                    CublasStatusT::CUBLAS_STATUS_SUCCESS
                );
                let mut gpu = vec![0.0f32; hc.len()];
                assert_eq!(
                    cudaMemcpy(gpu.as_mut_ptr() as *mut c_void, d_c, gpu.len() * 4, CudaMemcpyKind::DeviceToHost),
                    CudaErrorT::CudaSuccess
                );
                for (idx, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
                    assert!(
                        (g - c).abs() <= 1e-3 * (1.0 + c.abs()),
                        "sgemm m={m} n={n} k={k} ta={ta} tb={tb} idx={idx}: gpu={g} cpu={c}"
                    );
                }
                for d in [d_a, d_b, d_c] {
                    assert_eq!(cudaFree(d), CudaErrorT::CudaSuccess);
                }
            }
        }

        // FP16 inputs with FP32 output through cublasGemmEx (llama.cpp's OP_T x OP_N layout).
        for &(m, n, k) in &[(72usize, 4usize, 96usize), (96, 40, 48)] {
            let (lda, ldb, ldc) = (k, k, m);
            let ha: Vec<f32> = (0..lda * m).map(|i| ((i * 3 % 17) as f32) * 0.0625 - 0.5).collect();
            let hb: Vec<f32> = (0..ldb * n).map(|i| ((i * 11 % 7) as f32) * 0.125 - 0.375).collect();
            let ha16: Vec<u8> = ha.iter().flat_map(|&v| f32_to_f16_bits(v).to_le_bytes()).collect();
            let hb16: Vec<u8> = hb.iter().flat_map(|&v| f32_to_f16_bits(v).to_le_bytes()).collect();
            let mut cpu = vec![0.0f32; ldc * n];
            cpu_col_gemm_batch(m, n, k, true, false, 1.0, &ha, lda, 0, &hb, ldb, 0, 0.0, &mut cpu, ldc, 0, 1);
            let (d_a, d_b, d_c) = (upload(&ha16), upload(&hb16), upload(&vec![0u8; ldc * n * 4]));
            let (alpha, beta) = (1.0f32, 0.0f32);
            assert_eq!(
                cublasGemmEx(
                    handle,
                    CublasOperationT::CUBLAS_OP_T,
                    CublasOperationT::CUBLAS_OP_N,
                    m as c_int,
                    n as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    d_a,
                    CudaDataTypeT::CUDA_R_16F,
                    lda as c_int,
                    d_b,
                    CudaDataTypeT::CUDA_R_16F,
                    ldb as c_int,
                    &beta as *const f32 as *const c_void,
                    d_c,
                    CudaDataTypeT::CUDA_R_32F,
                    ldc as c_int,
                    CublasComputeTypeT::CUBLAS_COMPUTE_32F,
                    CublasGemmAlgoT::CUBLAS_GEMM_DEFAULT,
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
            let mut gpu = vec![0.0f32; ldc * n];
            assert_eq!(
                cudaMemcpy(gpu.as_mut_ptr() as *mut c_void, d_c, gpu.len() * 4, CudaMemcpyKind::DeviceToHost),
                CudaErrorT::CudaSuccess
            );
            for (g, c) in gpu.iter().zip(&cpu) {
                assert!((g - c).abs() <= 2e-2 * (1.0 + c.abs()), "gemmEx f16 m={m} n={n}: {g} vs {c}");
            }
            for d in [d_a, d_b, d_c] {
                assert_eq!(cudaFree(d), CudaErrorT::CudaSuccess);
            }
        }

        let fast_loaded = state()
            .lock()
            .expect("cublas state lock")
            .handles
            .get(&(handle as usize))
            .and_then(|e| e.kernels)
            .is_some_and(|k| k.fast.module != 0);
        if std::env::var("AMDA_CUBLAS_NAIVE").as_deref() != Ok("1") {
            assert!(fast_loaded, "fast GEMM module must load on the virtual GPU");
        }
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn cublas_sgemm_variants_and_strided_batched() {
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        let mut ver = 0;
        assert_eq!(
            cublasGetVersion_v2(handle, &mut ver),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(ver, CUBLAS_VERSION);

        // Non-square dimensions crossing 16x16 tile boundaries
        let (m, n, k) = (19usize, 17usize, 11usize);
        for (op_a, op_b) in [
            (CublasOperationT::CUBLAS_OP_N, CublasOperationT::CUBLAS_OP_N),
            (CublasOperationT::CUBLAS_OP_T, CublasOperationT::CUBLAS_OP_N),
            (CublasOperationT::CUBLAS_OP_N, CublasOperationT::CUBLAS_OP_T),
            (CublasOperationT::CUBLAS_OP_T, CublasOperationT::CUBLAS_OP_T),
        ] {
            let ta = op_a != CublasOperationT::CUBLAS_OP_N;
            let tb = op_b != CublasOperationT::CUBLAS_OP_N;
            let (lda, a_cols) = if ta { (k, m) } else { (m, k) };
            let (ldb, b_cols) = if tb { (n, k) } else { (k, n) };
            let ldc = m;

            let ha: Vec<f32> = (0..(lda * a_cols))
                .map(|i| ((i % 7) as f32) * 0.25 - 0.5)
                .collect();
            let hb: Vec<f32> = (0..(ldb * b_cols))
                .map(|i| ((i % 5) as f32) * 0.5 - 0.75)
                .collect();
            let hc_init: Vec<f32> = (0..(ldc * n)).map(|i| (i % 3) as f32 * 0.125).collect();
            let mut cpu_c = hc_init.clone();
            let alpha = 1.5f32;
            let beta = 0.5f32;
            cpu_col_gemm_batch(
                m,
                n,
                k,
                ta,
                tb,
                alpha,
                &ha,
                lda,
                0,
                &hb,
                ldb,
                0,
                beta,
                &mut cpu_c,
                ldc,
                0,
                1,
            );

            let (mut d_a, mut d_b, mut d_c) =
                (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
            assert_eq!(cudaMalloc(&mut d_a, ha.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_b, hb.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_c, hc_init.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(d_a, ha.as_ptr() as *const c_void, ha.len() * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(d_b, hb.as_ptr() as *const c_void, hb.len() * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(d_c, hc_init.as_ptr() as *const c_void, hc_init.len() * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );

            assert_eq!(
                cublasSgemm_v2(
                    handle,
                    op_a,
                    op_b,
                    m as c_int,
                    n as c_int,
                    k as c_int,
                    &alpha,
                    d_a as *const f32,
                    lda as c_int,
                    d_b as *const f32,
                    ldb as c_int,
                    &beta,
                    d_c as *mut f32,
                    ldc as c_int,
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );

            let mut gpu_c = vec![0.0f32; hc_init.len()];
            assert_eq!(
                cudaMemcpy(
                    gpu_c.as_mut_ptr() as *mut c_void,
                    d_c,
                    gpu_c.len() * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for i in 0..gpu_c.len() {
                assert!(
                    (gpu_c[i] - cpu_c[i]).abs() < 1e-4,
                    "sgemm ({op_a:?},{op_b:?}) mismatch at {i}: gpu={} cpu={}",
                    gpu_c[i],
                    cpu_c[i]
                );
            }
            assert_eq!(cudaFree(d_a), CudaErrorT::CudaSuccess);
            assert_eq!(cudaFree(d_b), CudaErrorT::CudaSuccess);
            assert_eq!(cudaFree(d_c), CudaErrorT::CudaSuccess);
        }

        // Batched SGEMM
        let (bm, bn, bk, batches) = (5usize, 4usize, 6usize, 3usize);
        let sa = bm * bk;
        let sb = bk * bn;
        let sc = bm * bn;
        let ha: Vec<f32> = (0..(batches * sa)).map(|i| (i as f32) * 0.05).collect();
        let hb: Vec<f32> = (0..(batches * sb)).map(|i| ((i % 9) as f32) * 0.1 - 0.3).collect();
        let mut cpu_c = vec![0.0f32; batches * sc];
        let alpha = 1.0f32;
        let beta = 0.0f32;
        cpu_col_gemm_batch(
            bm,
            bn,
            bk,
            false,
            false,
            alpha,
            &ha,
            bm,
            sa,
            &hb,
            bk,
            sb,
            beta,
            &mut cpu_c,
            bm,
            sc,
            batches,
        );

        let (mut d_a, mut d_b, mut d_c) =
            (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
        assert_eq!(cudaMalloc(&mut d_a, ha.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_b, hb.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_c, cpu_c.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(d_a, ha.as_ptr() as *const c_void, ha.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(d_b, hb.as_ptr() as *const c_void, hb.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cublasSgemmStridedBatched(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                bm as c_int,
                bn as c_int,
                bk as c_int,
                &alpha,
                d_a as *const f32,
                bm as c_int,
                sa as c_longlong,
                d_b as *const f32,
                bk as c_int,
                sb as c_longlong,
                &beta,
                d_c as *mut f32,
                bm as c_int,
                sc as c_longlong,
                batches as c_int,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut gpu_c = vec![0.0f32; cpu_c.len()];
        assert_eq!(
            cudaMemcpy(
                gpu_c.as_mut_ptr() as *mut c_void,
                d_c,
                gpu_c.len() * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for i in 0..gpu_c.len() {
            assert!((gpu_c[i] - cpu_c[i]).abs() < 1e-4);
        }

        assert_eq!(cudaFree(d_a), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_b), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_c), CudaErrorT::CudaSuccess);
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn cublas_hgemm_and_gemm_ex_f16_bf16() {
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(
            cublasSetMathMode(handle, CublasMathT::CUBLAS_TENSOR_OP_MATH),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        let (m, n, k) = (8usize, 6usize, 8usize);
        let ha_f32: Vec<f32> = (0..(m * k)).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
        let hb_f32: Vec<f32> = (0..(k * n)).map(|i| ((i % 4) as f32 - 1.0) * 0.5).collect();
        let ha_f16: Vec<u16> = ha_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let hb_f16: Vec<u16> = hb_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let ha_bf16: Vec<u16> = ha_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let hb_bf16: Vec<u16> = hb_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();

        let mut cpu_f32 = vec![0.0f32; m * n];
        cpu_col_gemm_batch(
            m,
            n,
            k,
            false,
            false,
            1.0,
            &ha_f32,
            m,
            0,
            &hb_f32,
            k,
            0,
            0.0,
            &mut cpu_f32,
            m,
            0,
            1,
        );

        let (mut d_af16, mut d_bf16, mut d_cf16, mut d_cf32) = (
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        assert_eq!(cudaMalloc(&mut d_af16, ha_f16.len() * 2), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_bf16, hb_f16.len() * 2), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_cf16, m * n * 2), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_cf32, m * n * 4), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(
                d_af16,
                ha_f16.as_ptr() as *const c_void,
                ha_f16.len() * 2,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                d_bf16,
                hb_f16.as_ptr() as *const c_void,
                hb_f16.len() * 2,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );

        // 1. cublasHgemm
        let alpha16 = f32_to_f16_bits(1.0);
        let beta16 = f32_to_f16_bits(0.0);
        assert_eq!(
            cublasHgemm(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha16 as *const u16) as *const c_void,
                d_af16,
                m as c_int,
                d_bf16,
                k as c_int,
                (&beta16 as *const u16) as *const c_void,
                d_cf16,
                m as c_int,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut gpu_cf16 = vec![0u16; m * n];
        assert_eq!(
            cudaMemcpy(
                gpu_cf16.as_mut_ptr() as *mut c_void,
                d_cf16,
                gpu_cf16.len() * 2,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for i in 0..cpu_f32.len() {
            let val = f16_bits_to_f32(gpu_cf16[i]);
            assert!((val - cpu_f32[i]).abs() < 1e-2);
        }

        // 2. cublasGemmEx FP16 -> FP32
        let alpha32 = 1.0f32;
        let beta32 = 0.0f32;
        assert_eq!(
            cublasGemmEx(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha32 as *const f32) as *const c_void,
                d_af16,
                CudaDataTypeT::CUDA_R_16F,
                m as c_int,
                d_bf16,
                CudaDataTypeT::CUDA_R_16F,
                k as c_int,
                (&beta32 as *const f32) as *const c_void,
                d_cf32,
                CudaDataTypeT::CUDA_R_32F,
                m as c_int,
                CublasComputeTypeT::CUBLAS_COMPUTE_32F_FAST_16F,
                CublasGemmAlgoT::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut gpu_cf32 = vec![0.0f32; m * n];
        assert_eq!(
            cudaMemcpy(
                gpu_cf32.as_mut_ptr() as *mut c_void,
                d_cf32,
                gpu_cf32.len() * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for i in 0..cpu_f32.len() {
            assert!((gpu_cf32[i] - cpu_f32[i]).abs() < 1e-3);
        }

        // 3. cublasGemmStridedBatchedEx BF16 -> BF16 & BF16 -> FP32
        assert_eq!(
            cudaMemcpy(
                d_af16,
                ha_bf16.as_ptr() as *const c_void,
                ha_bf16.len() * 2,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                d_bf16,
                hb_bf16.as_ptr() as *const c_void,
                hb_bf16.len() * 2,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cublasGemmStridedBatchedEx(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha32 as *const f32) as *const c_void,
                d_af16,
                CudaDataTypeT::CUDA_R_16BF,
                m as c_int,
                0,
                d_bf16,
                CudaDataTypeT::CUDA_R_16BF,
                k as c_int,
                0,
                (&beta32 as *const f32) as *const c_void,
                d_cf16,
                CudaDataTypeT::CUDA_R_16BF,
                m as c_int,
                0,
                1,
                CublasComputeTypeT::CUBLAS_COMPUTE_32F_FAST_16BF,
                CublasGemmAlgoT::CUBLAS_GEMM_DEFAULT,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cudaMemcpy(
                gpu_cf16.as_mut_ptr() as *mut c_void,
                d_cf16,
                gpu_cf16.len() * 2,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for i in 0..cpu_f32.len() {
            let val = bf16_bits_to_f32(gpu_cf16[i]);
            assert!((val - cpu_f32[i]).abs() < 2e-2);
        }

        assert_eq!(cudaFree(d_af16), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_bf16), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_cf16), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_cf32), CudaErrorT::CudaSuccess);
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn cublas_batched_gemm_and_batched_ex() {
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        let (m, n, k, batch) = (4usize, 3usize, 5usize, 3usize);
        let mut ha_all = Vec::new();
        let mut hb_all = Vec::new();
        let mut cpu_all = vec![0.0f32; batch * m * n];
        let mut d_a_vec = Vec::with_capacity(batch);
        let mut d_b_vec = Vec::with_capacity(batch);
        let mut d_c_vec = Vec::with_capacity(batch);

        for b in 0..batch {
            let ha: Vec<f32> = (0..(m * k))
                .map(|i| (((i + b * 3) % 7) as f32) * 0.25 - 0.5)
                .collect();
            let hb: Vec<f32> = (0..(k * n))
                .map(|i| (((i + b * 5) % 5) as f32) * 0.5 - 0.25)
                .collect();
            let (mut da, mut db, mut dc) =
                (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
            assert_eq!(cudaMalloc(&mut da, ha.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut db, hb.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut dc, m * n * 4), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(da, ha.as_ptr() as *const c_void, ha.len() * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(db, hb.as_ptr() as *const c_void, hb.len() * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            cpu_col_gemm_batch(
                m,
                n,
                k,
                false,
                false,
                1.0,
                &ha,
                m,
                0,
                &hb,
                k,
                0,
                0.0,
                &mut cpu_all[b * m * n..(b + 1) * m * n],
                m,
                0,
                1,
            );
            ha_all.push(ha);
            hb_all.push(hb);
            d_a_vec.push(da as *const f32);
            d_b_vec.push(db as *const f32);
            d_c_vec.push(dc as *mut f32);
        }

        // Also mirror pointer arrays in device memory to verify GPU pointer-array resolution!
        let (mut dev_a_arr, mut dev_b_arr, mut dev_c_arr) =
            (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
        assert_eq!(cudaMalloc(&mut dev_a_arr, batch * 8), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut dev_b_arr, batch * 8), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut dev_c_arr, batch * 8), CudaErrorT::CudaSuccess);
        let u64_a: Vec<u64> = d_a_vec.iter().map(|&p| p as u64).collect();
        let u64_b: Vec<u64> = d_b_vec.iter().map(|&p| p as u64).collect();
        let u64_c: Vec<u64> = d_c_vec.iter().map(|&p| p as u64).collect();
        assert_eq!(
            cudaMemcpy(dev_a_arr, u64_a.as_ptr() as *const c_void, batch * 8, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(dev_b_arr, u64_b.as_ptr() as *const c_void, batch * 8, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(dev_c_arr, u64_c.as_ptr() as *const c_void, batch * 8, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );

        let alpha = 1.0f32;
        let beta = 0.0f32;
        assert_eq!(
            cublasSgemmBatched(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                &alpha,
                dev_a_arr as *const *const f32,
                m as c_int,
                dev_b_arr as *const *const f32,
                k as c_int,
                &beta,
                dev_c_arr as *const *mut f32,
                m as c_int,
                batch as c_int,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        for b in 0..batch {
            let mut gpu = vec![0.0f32; m * n];
            assert_eq!(
                cudaMemcpy(
                    gpu.as_mut_ptr() as *mut c_void,
                    d_c_vec[b] as *const c_void,
                    m * n * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for i in 0..(m * n) {
                assert!((gpu[i] - cpu_all[b * m * n + i]).abs() < 1e-4);
            }
        }

        // HgemmStridedBatched + HgemmBatched + GemmBatchedEx
        let sa = m * k;
        let sb = k * n;
        let sc = m * n;
        let ha_f16: Vec<u16> = ha_all.iter().flatten().map(|&v| f32_to_f16_bits(v)).collect();
        let hb_f16: Vec<u16> = hb_all.iter().flatten().map(|&v| f32_to_f16_bits(v)).collect();
        let (mut da_h, mut db_h, mut dc_h) =
            (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
        assert_eq!(cudaMalloc(&mut da_h, ha_f16.len() * 2), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut db_h, hb_f16.len() * 2), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut dc_h, batch * sc * 2), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(da_h, ha_f16.as_ptr() as *const c_void, ha_f16.len() * 2, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(db_h, hb_f16.as_ptr() as *const c_void, hb_f16.len() * 2, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        let alpha16 = f32_to_f16_bits(1.0);
        let beta16 = f32_to_f16_bits(0.0);
        assert_eq!(
            cublasHgemmStridedBatched(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha16 as *const u16) as *const c_void,
                da_h,
                m as c_int,
                sa as c_longlong,
                db_h,
                k as c_int,
                sb as c_longlong,
                (&beta16 as *const u16) as *const c_void,
                dc_h,
                m as c_int,
                sc as c_longlong,
                batch as c_int,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut gpu_h = vec![0u16; batch * sc];
        assert_eq!(
            cudaMemcpy(
                gpu_h.as_mut_ptr() as *mut c_void,
                dc_h,
                gpu_h.len() * 2,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for i in 0..gpu_h.len() {
            assert!((f16_bits_to_f32(gpu_h[i]) - cpu_all[i]).abs() < 2e-2);
        }

        let ha_f16_ptrs: Vec<*const c_void> = (0..batch)
            .map(|b| ((da_h as usize) + b * sa * 2) as *const c_void)
            .collect();
        let hb_f16_ptrs: Vec<*const c_void> = (0..batch)
            .map(|b| ((db_h as usize) + b * sb * 2) as *const c_void)
            .collect();
        let hc_f16_ptrs: Vec<*mut c_void> = (0..batch)
            .map(|b| ((dc_h as usize) + b * sc * 2) as *mut c_void)
            .collect();
        assert_eq!(
            cublasHgemmBatched(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha16 as *const u16) as *const c_void,
                ha_f16_ptrs.as_ptr(),
                m as c_int,
                hb_f16_ptrs.as_ptr(),
                k as c_int,
                (&beta16 as *const u16) as *const c_void,
                hc_f16_ptrs.as_ptr(),
                m as c_int,
                batch as c_int,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasGemmBatchedEx(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                (&alpha as *const f32) as *const c_void,
                ha_f16_ptrs.as_ptr(),
                CudaDataTypeT::CUDA_R_16F,
                m as c_int,
                hb_f16_ptrs.as_ptr(),
                CudaDataTypeT::CUDA_R_16F,
                k as c_int,
                (&beta as *const f32) as *const c_void,
                d_c_vec.as_ptr() as *const *mut c_void,
                CudaDataTypeT::CUDA_R_32F,
                m as c_int,
                batch as c_int,
                CublasComputeTypeT::CUBLAS_COMPUTE_32F,
                CublasGemmAlgoT::CUBLAS_GEMM_DEFAULT,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        for b in 0..batch {
            let mut gpu = vec![0.0f32; m * n];
            assert_eq!(
                cudaMemcpy(
                    gpu.as_mut_ptr() as *mut c_void,
                    d_c_vec[b] as *const c_void,
                    m * n * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for i in 0..(m * n) {
                assert!((gpu[i] - cpu_all[b * m * n + i]).abs() < 2e-2);
            }
        }

        for b in 0..batch {
            assert_eq!(cudaFree(d_a_vec[b] as *mut c_void), CudaErrorT::CudaSuccess);
            assert_eq!(cudaFree(d_b_vec[b] as *mut c_void), CudaErrorT::CudaSuccess);
            assert_eq!(cudaFree(d_c_vec[b] as *mut c_void), CudaErrorT::CudaSuccess);
        }
        assert_eq!(cudaFree(dev_a_arr), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(dev_b_arr), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(dev_c_arr), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(da_h), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(db_h), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(dc_h), CudaErrorT::CudaSuccess);
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn cublas_lt_fp8_scales_bias_and_activation_epilogues_match_cpu() {
        use crate::fast_kernels::{decode_e4m3, decode_e5m2};
        // Exhaustive host decoder sanity (spec anchors for OCP e4m3fn / e5m2).
        assert_eq!(decode_e4m3(0x7E), 448.0);
        assert_eq!(decode_e4m3(0x38), 1.0);
        assert_eq!(decode_e4m3(0x01), 2f32.powi(-9));
        assert_eq!(decode_e5m2(0x3C), 1.0);
        assert_eq!(decode_e5m2(0x7B), 57344.0);
        assert!(decode_e5m2(0x7C).is_infinite());

        let _guard = BLAS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
        let mut lt: CublasLtHandleT = core::ptr::null_mut();
        assert_eq!(cublasLtCreate(&mut lt), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        let upload = |bytes: &[u8]| -> *mut c_void {
            let mut d: *mut c_void = core::ptr::null_mut();
            assert_eq!(cudaMalloc(&mut d, bytes.len().max(4)), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(d, bytes.as_ptr() as *const c_void, bytes.len(), CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            d
        };
        let set_i32 = |desc: CublasLtMatmulDescT, attr: c_int, v: c_int| {
            assert_eq!(
                cublasLtMatmulDescSetAttribute(desc, attr, (&v as *const c_int).cast(), 4),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
        };
        let set_ptr = |desc: CublasLtMatmulDescT, attr: c_int, v: *mut c_void| {
            let p = v as u64;
            assert_eq!(
                cublasLtMatmulDescSetAttribute(desc, attr, (&p as *const u64).cast(), 8),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
        };
        let gelu = |x: f32| 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());

        struct Case {
            a_ty: CudaDataTypeT,
            b_ty: CudaDataTypeT,
            d_ty: CudaDataTypeT,
            epilogue: c_int,
            row_major: bool,
            scales: bool,
        }
        let cases = [
            Case { a_ty: CudaDataTypeT::CUDA_R_8F_E4M3, b_ty: CudaDataTypeT::CUDA_R_8F_E4M3, d_ty: CudaDataTypeT::CUDA_R_16F, epilogue: 6, row_major: false, scales: true },
            Case { a_ty: CudaDataTypeT::CUDA_R_8F_E4M3, b_ty: CudaDataTypeT::CUDA_R_8F_E5M2, d_ty: CudaDataTypeT::CUDA_R_32F, epilogue: 1, row_major: false, scales: true },
            Case { a_ty: CudaDataTypeT::CUDA_R_8F_E5M2, b_ty: CudaDataTypeT::CUDA_R_8F_E4M3, d_ty: CudaDataTypeT::CUDA_R_16BF, epilogue: 4, row_major: true, scales: false },
            Case { a_ty: CudaDataTypeT::CUDA_R_32F, b_ty: CudaDataTypeT::CUDA_R_32F, d_ty: CudaDataTypeT::CUDA_R_32F, epilogue: 36, row_major: true, scales: false },
            Case { a_ty: CudaDataTypeT::CUDA_R_16F, b_ty: CudaDataTypeT::CUDA_R_16F, d_ty: CudaDataTypeT::CUDA_R_16F, epilogue: 32, row_major: false, scales: false },
        ];
        let (m, n, k) = (70usize, 37usize, 45usize);
        for case in &cases {
            // Element generators: exact values representable in every tested type.
            let enc = |ty: CudaDataTypeT, idx: usize, salt: usize| -> (Vec<u8>, f32) {
                let code = ((idx * 7 + salt * 3) % 15) as i32 - 7; // -7..=7
                let v = code as f32 * 0.25;
                let bytes = match ty {
                    CudaDataTypeT::CUDA_R_32F => v.to_le_bytes().to_vec(),
                    CudaDataTypeT::CUDA_R_16F => f32_to_f16_bits(v).to_le_bytes().to_vec(),
                    CudaDataTypeT::CUDA_R_16BF => f32_to_bf16_bits(v).to_le_bytes().to_vec(),
                    CudaDataTypeT::CUDA_R_8F_E4M3 => {
                        let b = (0u8..=0xFE).find(|&b| decode_e4m3(b) == v).expect("e4m3 code");
                        vec![b]
                    }
                    CudaDataTypeT::CUDA_R_8F_E5M2 => {
                        let b = (0u8..=0xFF).find(|&b| decode_e5m2(b) == v).expect("e5m2 code");
                        vec![b]
                    }
                    _ => unreachable!(),
                };
                (bytes, v)
            };
            // Logical (row-major user view) matrices: A is m x k, B is k x n, D is m x n.
            let mut a_bytes = Vec::new();
            let mut a_vals = vec![0.0f32; m * k];
            let mut b_bytes = Vec::new();
            let mut b_vals = vec![0.0f32; k * n];
            // Storage order: column-major unless row_major.
            for s in 0..m * k {
                let (r, c) = if case.row_major { (s / k, s % k) } else { (s % m, s / m) };
                let (bytes, v) = enc(case.a_ty, r * k + c, 1);
                a_bytes.extend_from_slice(&bytes);
                a_vals[r * k + c] = v;
            }
            for s in 0..k * n {
                let (r, c) = if case.row_major { (s / n, s % n) } else { (s % k, s / k) };
                let (bytes, v) = enc(case.b_ty, r * n + c, 2);
                b_bytes.extend_from_slice(&bytes);
                b_vals[r * n + c] = v;
            }
            let bias: Vec<f32> = (0..m).map(|i| (i % 5) as f32 * 0.5 - 1.0).collect();
            let bias_bytes: Vec<u8> = match case.d_ty {
                CudaDataTypeT::CUDA_R_32F => bias.iter().flat_map(|v| v.to_le_bytes()).collect(),
                CudaDataTypeT::CUDA_R_16F => bias.iter().flat_map(|&v| f32_to_f16_bits(v).to_le_bytes()).collect(),
                _ => bias.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect(),
            };
            let (a_scale, b_scale) = if case.scales { (0.5f32, 4.0f32) } else { (1.0, 1.0) };
            let (alpha, beta) = (1.5f32, 0.0f32);
            let has_bias = matches!(case.epilogue, 4 | 6 | 36);
            let mut cpu = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        acc += a_vals[r * k + p] * b_vals[p * n + c];
                    }
                    let mut v = alpha * a_scale * b_scale * acc + beta;
                    if has_bias {
                        v += bias[r];
                    }
                    v = match case.epilogue {
                        2 | 6 => v.max(0.0),
                        32 | 36 => gelu(v),
                        _ => v,
                    };
                    cpu[r * n + c] = v;
                }
            }

            let d_bytes_per = match case.d_ty {
                CudaDataTypeT::CUDA_R_32F => 4,
                _ => 2,
            };
            let d_a = upload(&a_bytes);
            let d_b = upload(&b_bytes);
            let d_d = upload(&vec![0u8; m * n * d_bytes_per]);
            let d_bias = upload(&bias_bytes);
            let d_as = upload(&a_scale.to_le_bytes());
            let d_bs = upload(&b_scale.to_le_bytes());

            let mut desc: CublasLtMatmulDescT = core::ptr::null_mut();
            assert_eq!(
                cublasLtMatmulDescCreate(&mut desc, CublasComputeTypeT::CUBLAS_COMPUTE_32F, CudaDataTypeT::CUDA_R_32F),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
            set_i32(desc, LT_DESC_EPILOGUE, case.epilogue);
            if has_bias {
                set_ptr(desc, LT_DESC_BIAS_POINTER, d_bias);
            }
            if case.scales {
                set_ptr(desc, LT_DESC_A_SCALE_POINTER, d_as);
                set_ptr(desc, LT_DESC_B_SCALE_POINTER, d_bs);
            }
            let mut got_ep: c_int = 0;
            assert_eq!(
                cublasLtMatmulDescGetAttribute(desc, LT_DESC_EPILOGUE, (&mut got_ep as *mut c_int).cast(), 4, core::ptr::null_mut()),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(got_ep, case.epilogue);

            let mk = |ty: CudaDataTypeT, rows: usize, cols: usize| -> CublasLtMatrixLayoutT {
                let mut l: CublasLtMatrixLayoutT = core::ptr::null_mut();
                let ld = if case.row_major { cols } else { rows };
                assert_eq!(
                    cublasLtMatrixLayoutCreate(&mut l, ty, rows as u64, cols as u64, ld as i64),
                    CublasStatusT::CUBLAS_STATUS_SUCCESS
                );
                if case.row_major {
                    let order = CublasLtOrderT::CUBLASLT_ORDER_ROW as c_int;
                    assert_eq!(
                        cublasLtMatrixLayoutSetAttribute(
                            l,
                            CublasLtMatrixLayoutAttributeT::CUBLASLT_MATRIX_LAYOUT_ORDER as c_int,
                            (&order as *const c_int).cast(),
                            4
                        ),
                        CublasStatusT::CUBLAS_STATUS_SUCCESS
                    );
                }
                l
            };
            let la = mk(case.a_ty, m, k);
            let lb = mk(case.b_ty, k, n);
            let lc = mk(case.d_ty, m, n);
            let ld = mk(case.d_ty, m, n);
            assert_eq!(
                cublasLtMatmul(
                    lt,
                    desc,
                    (&alpha as *const f32).cast(),
                    d_a,
                    la,
                    d_b,
                    lb,
                    (&beta as *const f32).cast(),
                    d_d,
                    lc,
                    d_d,
                    ld,
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    0,
                    core::ptr::null_mut(),
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
            let mut raw = vec![0u8; m * n * d_bytes_per];
            assert_eq!(
                cudaMemcpy(raw.as_mut_ptr() as *mut c_void, d_d, raw.len(), CudaMemcpyKind::DeviceToHost),
                CudaErrorT::CudaSuccess
            );
            for r in 0..m {
                for c in 0..n {
                    let s = if case.row_major { r * n + c } else { r + c * m };
                    let got = match case.d_ty {
                        CudaDataTypeT::CUDA_R_32F => f32::from_le_bytes(raw[s * 4..s * 4 + 4].try_into().unwrap()),
                        CudaDataTypeT::CUDA_R_16F => f16_bits_to_f32(u16::from_le_bytes([raw[s * 2], raw[s * 2 + 1]])),
                        _ => bf16_bits_to_f32(u16::from_le_bytes([raw[s * 2], raw[s * 2 + 1]])),
                    };
                    let want = cpu[r * n + c];
                    let tol = match case.d_ty {
                        CudaDataTypeT::CUDA_R_32F => 1e-3,
                        CudaDataTypeT::CUDA_R_16F => 1e-2,
                        _ => 2e-2,
                    } * (1.0 + want.abs());
                    assert!(
                        (got - want).abs() <= tol,
                        "Lt a={:?} b={:?} d={:?} ep={} row_major={} at ({r},{c}): got {got} want {want}",
                        case.a_ty, case.b_ty, case.d_ty, case.epilogue, case.row_major
                    );
                }
            }
            for l in [la, lb, lc, ld] {
                assert_eq!(cublasLtMatrixLayoutDestroy(l), CublasStatusT::CUBLAS_STATUS_SUCCESS);
            }
            assert_eq!(cublasLtMatmulDescDestroy(desc), CublasStatusT::CUBLAS_STATUS_SUCCESS);
            for d in [d_a, d_b, d_d, d_bias, d_as, d_bs] {
                assert_eq!(cudaFree(d), CudaErrorT::CudaSuccess);
            }
        }
        // Unsupported epilogues are rejected up front.
        let mut desc: CublasLtMatmulDescT = core::ptr::null_mut();
        assert_eq!(
            cublasLtMatmulDescCreate(&mut desc, CublasComputeTypeT::CUBLAS_COMPUTE_32F, CudaDataTypeT::CUDA_R_32F),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let bad: c_int = 130; // RELU_AUX
        assert_eq!(
            cublasLtMatmulDescSetAttribute(desc, LT_DESC_EPILOGUE, (&bad as *const c_int).cast(), 4),
            CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
        );
        assert_eq!(cublasLtMatmulDescDestroy(desc), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtDestroy(lt), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn cublas_lt_matmul_col_row_and_captured_stream() {
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(core::mem::size_of::<CublasLtMatmulAlgoT>(), 64);
        assert_eq!(amda_cuda::cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let mut lt: CublasLtHandleT = core::ptr::null_mut();
        assert_eq!(cublasLtCreate(&mut lt), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        // Row-major M=3, N=4, K=5 out-of-place C != D with beta = 0.5, captured inside stream!
        let (m, n, k) = (3usize, 4usize, 5usize);
        let ha_row: Vec<f32> = (0..(m * k)).map(|i| (i as f32) * 0.2 - 0.5).collect();
        let hb_row: Vec<f32> = (0..(k * n)).map(|i| ((i % 7) as f32) * 0.3 - 0.4).collect();
        let hc_row: Vec<f32> = (0..(m * n)).map(|i| (i as f32) * 0.5).collect();
        let alpha = 2.0f32;
        let beta = 0.5f32;
        let mut cpu_row = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += ha_row[r * k + p] * hb_row[p * n + c];
                }
                cpu_row[r * n + c] = alpha * acc + beta * hc_row[r * n + c];
            }
        }

        let (mut d_a, mut d_b, mut d_c, mut d_d) = (
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        assert_eq!(cudaMalloc(&mut d_a, ha_row.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_b, hb_row.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_c, hc_row.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_d, hc_row.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(d_a, ha_row.as_ptr() as *const c_void, ha_row.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(d_b, hb_row.as_ptr() as *const c_void, hb_row.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(d_c, hc_row.as_ptr() as *const c_void, hc_row.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );

        let mut desc: CublasLtMatmulDescT = core::ptr::null_mut();
        assert_eq!(
            cublasLtMatmulDescCreate(
                &mut desc,
                CublasComputeTypeT::CUBLAS_COMPUTE_32F,
                CudaDataTypeT::CUDA_R_32F
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let op_n = CublasOperationT::CUBLAS_OP_N as c_int;
        assert_eq!(
            cublasLtMatmulDescSetAttribute(
                desc,
                CublasLtMatmulDescAttributesT::CUBLASLT_MATMUL_DESC_TRANSA as c_int,
                (&op_n as *const c_int) as *const c_void,
                4
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut got_transa: c_int = -1;
        let mut written: usize = 0;
        assert_eq!(
            cublasLtMatmulDescGetAttribute(
                desc,
                CublasLtMatmulDescAttributesT::CUBLASLT_MATMUL_DESC_TRANSA as c_int,
                (&mut got_transa as *mut c_int) as *mut c_void,
                4,
                &mut written
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!((got_transa, written), (op_n, 4));

        let (mut la, mut lb, mut lc, mut ld) = (
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut la, CudaDataTypeT::CUDA_R_32F, m as u64, k as u64, k as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut lb, CudaDataTypeT::CUDA_R_32F, k as u64, n as u64, n as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut lc, CudaDataTypeT::CUDA_R_32F, m as u64, n as u64, n as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut ld, CudaDataTypeT::CUDA_R_32F, m as u64, n as u64, n as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let row_order = CublasLtOrderT::CUBLASLT_ORDER_ROW as c_int;
        for l in [la, lb, lc, ld] {
            assert_eq!(
                cublasLtMatrixLayoutSetAttribute(
                    l,
                    CublasLtMatrixLayoutAttributeT::CUBLASLT_MATRIX_LAYOUT_ORDER as c_int,
                    (&row_order as *const c_int) as *const c_void,
                    4
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
        }
        let mut got_order: c_int = -1;
        assert_eq!(
            cublasLtMatrixLayoutGetAttribute(
                la,
                CublasLtMatrixLayoutAttributeT::CUBLASLT_MATRIX_LAYOUT_ORDER as c_int,
                (&mut got_order as *mut c_int) as *mut c_void,
                4,
                core::ptr::null_mut()
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(got_order, row_order);

        let mut pref: CublasLtMatmulPreferenceT = core::ptr::null_mut();
        assert_eq!(
            cublasLtMatmulPreferenceCreate(&mut pref),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let max_ws: u64 = 4 * 1024 * 1024;
        assert_eq!(
            cublasLtMatmulPreferenceSetAttribute(
                pref,
                CublasLtMatmulPreferenceAttributesT::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
                    as c_int,
                (&max_ws as *const u64) as *const c_void,
                8
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut got_ws: u64 = 0;
        assert_eq!(
            cublasLtMatmulPreferenceGetAttribute(
                pref,
                CublasLtMatmulPreferenceAttributesT::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
                    as c_int,
                (&mut got_ws as *mut u64) as *mut c_void,
                8,
                core::ptr::null_mut()
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(got_ws, max_ws);

        let mut heur = CublasLtMatmulHeuristicResultT {
            algo: CublasLtMatmulAlgoT::default(),
            workspaceSize: 999,
            state: CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED,
            wavesCount: 0.0,
            reserved: [0; 4],
        };
        let mut ret_algos: c_int = 0;
        assert_eq!(
            cublasLtMatmulAlgoGetHeuristic(
                lt,
                desc,
                la,
                lb,
                lc,
                ld,
                pref,
                1,
                &mut heur,
                &mut ret_algos
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(ret_algos, 1);
        assert_eq!(heur.workspaceSize, 0);
        assert_eq!(heur.state, CublasStatusT::CUBLAS_STATUS_SUCCESS);

        // Execute inside stream capture -> instantiate -> launch
        let mut stream: CudaStreamT = core::ptr::null_mut();
        assert_eq!(amda_cuda::cudaStreamCreate(&mut stream), CudaErrorT::CudaSuccess);
        assert_eq!(
            amda_cuda::cudaStreamBeginCapture(
                stream,
                amda_cuda::CudaStreamCaptureMode::cudaStreamCaptureModeGlobal
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cublasLtMatmul(
                lt,
                desc,
                (&alpha as *const f32) as *const c_void,
                d_a,
                la,
                d_b,
                lb,
                (&beta as *const f32) as *const c_void,
                d_c,
                lc,
                d_d,
                ld,
                &heur.algo,
                core::ptr::null_mut(),
                0,
                stream,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut graph: amda_cuda::CudaGraphT = core::ptr::null_mut();
        assert_eq!(
            amda_cuda::cudaStreamEndCapture(stream, &mut graph),
            CudaErrorT::CudaSuccess
        );
        let mut exec: amda_cuda::CudaGraphExecT = core::ptr::null_mut();
        assert_eq!(
            amda_cuda::cudaGraphInstantiateWithFlags(&mut exec, graph, 0),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(amda_cuda::cudaGraphLaunch(exec, stream), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaStreamSynchronize(stream), CudaErrorT::CudaSuccess);

        let mut gpu_row = vec![0.0f32; m * n];
        assert_eq!(
            cudaMemcpy(
                gpu_row.as_mut_ptr() as *mut c_void,
                d_d,
                gpu_row.len() * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for i in 0..cpu_row.len() {
            assert!(
                (gpu_row[i] - cpu_row[i]).abs() < 1e-4,
                "cublasLt row matmul mismatch at {i}: gpu={} cpu={}",
                gpu_row[i],
                cpu_row[i]
            );
        }

        assert_eq!(amda_cuda::cudaGraphExecDestroy(exec), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaGraphDestroy(graph), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
        assert_eq!(cublasLtMatmulPreferenceDestroy(pref), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(la), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(lb), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(lc), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(ld), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatmulDescDestroy(desc), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtDestroy(lt), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cudaFree(d_a), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_b), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_c), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_d), CudaErrorT::CudaSuccess);
    }

    #[test]
    fn cublas_indirect_batched_gemm_in_stream_capture_and_lt_pitched_validation() {
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        let mut stream: CudaStreamT = core::ptr::null_mut();
        assert_eq!(amda_cuda::cudaStreamCreate(&mut stream), CudaErrorT::CudaSuccess);
        assert_eq!(
            cublasSetStream_v2(handle, stream),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        // 1. Device-pointer batched GEMM inside cudaStreamBeginCapture where pointer arrays
        //    are populated ONLY by an async H2D inside the captured graph (zero eager D2H!).
        let (m, n, k, batches) = (4usize, 3usize, 5usize, 2usize);
        let mut d_a_bufs = Vec::with_capacity(batches);
        let mut d_b_bufs = Vec::with_capacity(batches);
        let mut d_c_bufs = Vec::with_capacity(batches);
        let mut cpu_ref = vec![0.0f32; batches * m * n];
        for b in 0..batches {
            let ha: Vec<f32> = (0..(m * k)).map(|i| ((i + b * 2) as f32) * 0.25).collect();
            let hb: Vec<f32> = (0..(k * n)).map(|i| ((i + b) as f32) * 0.5 - 0.25).collect();
            let (mut da, mut db, mut dc) =
                (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
            assert_eq!(cudaMalloc(&mut da, ha.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut db, hb.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut dc, m * n * 4), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(da, ha.as_ptr() as *const c_void, ha.len() * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(db, hb.as_ptr() as *const c_void, hb.len() * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(amda_cuda::cudaMemset(dc, 0, m * n * 4), CudaErrorT::CudaSuccess);
            cpu_col_gemm_batch(
                m,
                n,
                k,
                false,
                false,
                1.0,
                &ha,
                m,
                0,
                &hb,
                k,
                0,
                0.0,
                &mut cpu_ref[b * m * n..(b + 1) * m * n],
                m,
                0,
                1,
            );
            d_a_bufs.push(da as u64);
            d_b_bufs.push(db as u64);
            d_c_bufs.push(dc as u64);
        }

        // Initialize device pointer arrays to 0 BEFORE capture so any eager D2H would read null pointers!
        let (mut dev_a_arr, mut dev_b_arr, mut dev_c_arr) =
            (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
        assert_eq!(cudaMalloc(&mut dev_a_arr, batches * 8), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut dev_b_arr, batches * 8), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut dev_c_arr, batches * 8), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaMemset(dev_a_arr, 0, batches * 8), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaMemset(dev_b_arr, 0, batches * 8), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaMemset(dev_c_arr, 0, batches * 8), CudaErrorT::CudaSuccess);

        let alpha = 1.0f32;
        let beta = 0.0f32;
        assert_eq!(
            amda_cuda::cudaStreamBeginCapture(
                stream,
                amda_cuda::CudaStreamCaptureMode::cudaStreamCaptureModeGlobal
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            amda_cuda::cudaMemcpyAsync(
                dev_a_arr,
                d_a_bufs.as_ptr() as *const c_void,
                batches * 8,
                CudaMemcpyKind::HostToDevice,
                stream
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            amda_cuda::cudaMemcpyAsync(
                dev_b_arr,
                d_b_bufs.as_ptr() as *const c_void,
                batches * 8,
                CudaMemcpyKind::HostToDevice,
                stream
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            amda_cuda::cudaMemcpyAsync(
                dev_c_arr,
                d_c_bufs.as_ptr() as *const c_void,
                batches * 8,
                CudaMemcpyKind::HostToDevice,
                stream
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cublasSgemmBatched(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                k as c_int,
                &alpha,
                dev_a_arr as *const *const f32,
                m as c_int,
                dev_b_arr as *const *const f32,
                k as c_int,
                &beta,
                dev_c_arr as *const *mut f32,
                m as c_int,
                batches as c_int,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut graph: amda_cuda::CudaGraphT = core::ptr::null_mut();
        assert_eq!(
            amda_cuda::cudaStreamEndCapture(stream, &mut graph),
            CudaErrorT::CudaSuccess
        );
        let mut exec: amda_cuda::CudaGraphExecT = core::ptr::null_mut();
        assert_eq!(
            amda_cuda::cudaGraphInstantiateWithFlags(&mut exec, graph, 0),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(amda_cuda::cudaGraphLaunch(exec, stream), CudaErrorT::CudaSuccess);

        for b in 0..batches {
            let mut got = vec![0.0f32; m * n];
            assert_eq!(
                cudaMemcpy(
                    got.as_mut_ptr() as *mut c_void,
                    d_c_bufs[b] as *const c_void,
                    m * n * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for i in 0..(m * n) {
                assert!((got[i] - cpu_ref[b * m * n + i]).abs() < 1e-4);
            }
        }

        // 2. cublasLtMatmul validation (mismatched C/D data_type, mismatched batch_count)
        //    and pitched C != D copy (lc.ld != ld_out.ld + strided_batch_offset preserving padding!)
        let mut lt: CublasLtHandleT = core::ptr::null_mut();
        assert_eq!(cublasLtCreate(&mut lt), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        let mut desc: CublasLtMatmulDescT = core::ptr::null_mut();
        assert_eq!(
            cublasLtMatmulDescCreate(
                &mut desc,
                CublasComputeTypeT::CUBLAS_COMPUTE_32F,
                CudaDataTypeT::CUDA_R_32F
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        let (lm, ln, lk, lbatches) = (2usize, 3usize, 2usize, 2usize);
        let c_ld = 3usize; // > lm (2)
        let d_ld = 4usize; // != c_ld, with sentinel padding!
        let c_stride = (c_ld * ln + 2) as i64;
        let d_stride = (d_ld * ln + 3) as i64;

        let (mut la, mut lb, mut lc, mut ld, mut lc_bad_dt) = (
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut la, CudaDataTypeT::CUDA_R_32F, lm as u64, lk as u64, lm as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut lb, CudaDataTypeT::CUDA_R_32F, lk as u64, ln as u64, lk as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut lc, CudaDataTypeT::CUDA_R_32F, lm as u64, ln as u64, c_ld as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut ld, CudaDataTypeT::CUDA_R_32F, lm as u64, ln as u64, d_ld as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatrixLayoutCreate(&mut lc_bad_dt, CudaDataTypeT::CUDA_R_16F, lm as u64, ln as u64, c_ld as i64),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        let bc_i32 = lbatches as i32;
        let a_stride = (lm * lk) as i64;
        let b_stride = (lk * ln) as i64;
        for (layout, st_off) in [(la, a_stride), (lb, b_stride), (lc, c_stride), (ld, d_stride)] {
            assert_eq!(
                cublasLtMatrixLayoutSetAttribute(
                    layout,
                    CublasLtMatrixLayoutAttributeT::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT as c_int,
                    (&bc_i32 as *const i32) as *const c_void,
                    4
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasLtMatrixLayoutSetAttribute(
                    layout,
                    CublasLtMatrixLayoutAttributeT::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET as c_int,
                    (&st_off as *const i64) as *const c_void,
                    8
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );
        }

        let ha_lt = vec![1.0f32; lbatches * lm * lk];
        let hb_lt = vec![2.0f32; lbatches * lk * ln];
        let mut hc_lt = vec![-99.0f32; lbatches * (c_stride as usize)];
        for b in 0..lbatches {
            for col in 0..ln {
                for row in 0..lm {
                    hc_lt[b * (c_stride as usize) + col * c_ld + row] =
                        (b * 10 + col * 3 + row + 1) as f32;
                }
            }
        }
        let sentinel = -777.0f32;
        let hd_init = vec![sentinel; lbatches * (d_stride as usize)];

        let (mut d_la, mut d_lb, mut d_lc, mut dev_ld_ptr) = (
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        );
        assert_eq!(cudaMalloc(&mut d_la, ha_lt.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_lb, hb_lt.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_lc, hc_lt.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut dev_ld_ptr, hd_init.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(d_la, ha_lt.as_ptr() as *const c_void, ha_lt.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(d_lb, hb_lt.as_ptr() as *const c_void, hb_lt.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(d_lc, hc_lt.as_ptr() as *const c_void, hc_lt.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(dev_ld_ptr, hd_init.as_ptr() as *const c_void, hd_init.len() * 4, CudaMemcpyKind::HostToDevice),
            CudaErrorT::CudaSuccess
        );

        let lt_alpha = 1.0f32;
        let lt_beta = 0.5f32;
        // Mismatched batch_count (lc_bad_dt still has batch_count=1) and mismatched data_type must fail!
        assert_eq!(
            cublasLtMatmul(
                lt,
                desc,
                (&lt_alpha as *const f32) as *const c_void,
                d_la,
                la,
                d_lb,
                lb,
                (&lt_beta as *const f32) as *const c_void,
                d_lc,
                lc_bad_dt,
                dev_ld_ptr,
                ld,
                core::ptr::null(),
                core::ptr::null_mut(),
                0,
                core::ptr::null_mut(),
            ),
            CublasStatusT::CUBLAS_STATUS_INVALID_VALUE
        );
        assert_eq!(
            cublasLtMatrixLayoutSetAttribute(
                lc_bad_dt,
                CublasLtMatrixLayoutAttributeT::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT as c_int,
                (&bc_i32 as *const i32) as *const c_void,
                4
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasLtMatmul(
                lt,
                desc,
                (&lt_alpha as *const f32) as *const c_void,
                d_la,
                la,
                d_lb,
                lb,
                (&lt_beta as *const f32) as *const c_void,
                d_lc,
                lc_bad_dt,
                dev_ld_ptr,
                ld,
                core::ptr::null(),
                core::ptr::null_mut(),
                0,
                core::ptr::null_mut(),
            ),
            CublasStatusT::CUBLAS_STATUS_INVALID_VALUE
        );

        // Valid pitched C != D batched matmul
        assert_eq!(
            cublasLtMatmul(
                lt,
                desc,
                (&lt_alpha as *const f32) as *const c_void,
                d_la,
                la,
                d_lb,
                lb,
                (&lt_beta as *const f32) as *const c_void,
                d_lc,
                lc,
                dev_ld_ptr,
                ld,
                core::ptr::null(),
                core::ptr::null_mut(),
                0,
                core::ptr::null_mut(),
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        let mut hd_out = vec![0.0f32; hd_init.len()];
        assert_eq!(
            cudaMemcpy(
                hd_out.as_mut_ptr() as *mut c_void,
                dev_ld_ptr,
                hd_out.len() * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for b in 0..lbatches {
            let base = b * (d_stride as usize);
            for col in 0..ln {
                for row in 0..d_ld {
                    let got = hd_out[base + col * d_ld + row];
                    if row < lm {
                        // A*B = 2 * (1.0 * 2.0) = 4.0; D = 4.0 + 0.5 * C
                        let exp = 4.0 + 0.5 * hc_lt[b * (c_stride as usize) + col * c_ld + row];
                        assert!((got - exp).abs() < 1e-4, "b={b} col={col} row={row}: got={got} exp={exp}");
                    } else {
                        // Inter-column pitch padding in D must be untouched!
                        assert_eq!(got, sentinel);
                    }
                }
            }
            // Inter-batch gap in D must also be untouched!
            for tail in (ln * d_ld)..(d_stride as usize) {
                assert_eq!(hd_out[base + tail], sentinel);
            }
        }

        assert_eq!(cublasLtMatrixLayoutDestroy(lc_bad_dt), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(la), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(lb), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(lc), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatrixLayoutDestroy(ld), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtMatmulDescDestroy(desc), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cublasLtDestroy(lt), CublasStatusT::CUBLAS_STATUS_SUCCESS);
        assert_eq!(cudaFree(d_la), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_lb), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_lc), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(dev_ld_ptr), CudaErrorT::CudaSuccess);

        assert_eq!(amda_cuda::cudaGraphExecDestroy(exec), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaGraphDestroy(graph), CudaErrorT::CudaSuccess);
        for b in 0..batches {
            assert_eq!(cudaFree(d_a_bufs[b] as *mut c_void), CudaErrorT::CudaSuccess);
            assert_eq!(cudaFree(d_b_bufs[b] as *mut c_void), CudaErrorT::CudaSuccess);
            assert_eq!(cudaFree(d_c_bufs[b] as *mut c_void), CudaErrorT::CudaSuccess);
        }
        assert_eq!(cudaFree(dev_a_arr), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(dev_b_arr), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(dev_c_arr), CudaErrorT::CudaSuccess);
        assert_eq!(amda_cuda::cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn cublas_sgemv_v2_and_workspace_atomics_logger_status_abi() {
        use core::ffi::CStr;

        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        // 1. Workspace, AtomicsMode, PointerMode, LoggerConfigure, StatusName/String, Version
        let mut d_ws: *mut c_void = core::ptr::null_mut();
        assert_eq!(cudaMalloc(&mut d_ws, 4096), CudaErrorT::CudaSuccess);
        assert_eq!(
            cublasSetWorkspace_v2(handle, core::ptr::null_mut(), 4096),
            CublasStatusT::CUBLAS_STATUS_INVALID_VALUE
        );
        assert_eq!(
            cublasSetWorkspace_v2(handle, d_ws, 4096),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasSetWorkspace_v2(handle, core::ptr::null_mut(), 0),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        let mut atomics = CublasAtomicsModeT::CUBLAS_ATOMICS_ALLOWED;
        assert_eq!(
            cublasGetAtomicsMode(handle, &mut atomics),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(atomics, CublasAtomicsModeT::CUBLAS_ATOMICS_NOT_ALLOWED);
        assert_eq!(
            cublasSetAtomicsMode(handle, CublasAtomicsModeT::CUBLAS_ATOMICS_ALLOWED),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(
            cublasGetAtomicsMode(handle, &mut atomics),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(atomics, CublasAtomicsModeT::CUBLAS_ATOMICS_ALLOWED);

        let mut ptr_mode = CublasPointerModeT::CUBLAS_POINTER_MODE_DEVICE;
        assert_eq!(
            cublasGetPointerMode_v2(handle, &mut ptr_mode),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(ptr_mode, CublasPointerModeT::CUBLAS_POINTER_MODE_HOST);
        assert_eq!(
            cublasSetPointerMode_v2(handle, CublasPointerModeT::CUBLAS_POINTER_MODE_HOST),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        assert_eq!(
            cublasLoggerConfigure(1, 0, 1, core::ptr::null()),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        let ok_name = unsafe {
            CStr::from_ptr(cublasGetStatusName(CublasStatusT::CUBLAS_STATUS_SUCCESS))
                .to_str()
                .unwrap()
        };
        let ok_str = unsafe {
            CStr::from_ptr(cublasGetStatusString(CublasStatusT::CUBLAS_STATUS_SUCCESS))
                .to_str()
                .unwrap()
        };
        assert_eq!(ok_name, "CUBLAS_STATUS_SUCCESS");
        assert!(ok_str.contains("successfully"));

        let mut ver: c_int = 0;
        assert_eq!(
            cublasGetVersion_v2(core::ptr::null_mut(), &mut ver),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(ver, CUBLAS_VERSION);

        // 2. cublasSgemv_v2 unit-strided (OP_N, OP_T, OP_C) routed through amda_gemm_f32 (n = 1)
        let (m, n, lda) = (37usize, 29usize, 41usize);
        let ha: Vec<f32> = (0..(lda * n))
            .map(|i| ((i % 13) as f32) * 0.25 - 1.5)
            .collect();
        let mut d_a: *mut c_void = core::ptr::null_mut();
        assert_eq!(cudaMalloc(&mut d_a, ha.len() * 4), CudaErrorT::CudaSuccess);
        assert_eq!(
            cudaMemcpy(
                d_a,
                ha.as_ptr() as *const c_void,
                ha.len() * 4,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );

        for op in [
            CublasOperationT::CUBLAS_OP_N,
            CublasOperationT::CUBLAS_OP_T,
            CublasOperationT::CUBLAS_OP_C,
        ] {
            let is_trans = op != CublasOperationT::CUBLAS_OP_N;
            let (in_len, out_len) = if is_trans { (m, n) } else { (n, m) };
            let hx: Vec<f32> = (0..in_len).map(|i| (i as f32) * 0.5 - 2.0).collect();
            let hy_init: Vec<f32> = (0..out_len).map(|i| ((i % 7) as f32) + 1.0).collect();
            let alpha = 1.75f32;
            let beta = -0.5f32;

            let mut expected = hy_init.clone();
            for row in 0..out_len {
                let mut dot = 0.0f32;
                for p in 0..in_len {
                    let a_val = if is_trans {
                        ha[p + row * lda]
                    } else {
                        ha[row + p * lda]
                    };
                    dot = a_val.mul_add(hx[p], dot);
                }
                expected[row] = alpha * dot + beta * hy_init[row];
            }

            let (mut d_x, mut d_y) = (core::ptr::null_mut(), core::ptr::null_mut());
            assert_eq!(cudaMalloc(&mut d_x, hx.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_y, hy_init.len() * 4), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(
                    d_x,
                    hx.as_ptr() as *const c_void,
                    hx.len() * 4,
                    CudaMemcpyKind::HostToDevice
                ),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(
                    d_y,
                    hy_init.as_ptr() as *const c_void,
                    hy_init.len() * 4,
                    CudaMemcpyKind::HostToDevice
                ),
                CudaErrorT::CudaSuccess
            );

            assert_eq!(
                cublasSgemv_v2(
                    handle,
                    op,
                    m as c_int,
                    n as c_int,
                    &alpha,
                    d_a as *const f32,
                    lda as c_int,
                    d_x as *const f32,
                    1,
                    &beta,
                    d_y as *mut f32,
                    1,
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );

            let mut got = vec![0.0f32; out_len];
            assert_eq!(
                cudaMemcpy(
                    got.as_mut_ptr() as *mut c_void,
                    d_y,
                    got.len() * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for i in 0..out_len {
                assert!(
                    (got[i] - expected[i]).abs() < 1e-4,
                    "op={op:?} idx={i}: got={} exp={}",
                    got[i],
                    expected[i]
                );
            }
            assert_eq!(cudaFree(d_x), CudaErrorT::CudaSuccess);
            assert_eq!(cudaFree(d_y), CudaErrorT::CudaSuccess);
        }

        // 3. Strided & negative-strided cublasSgemv_v2 (incx = -2, incy = 3)
        let (incx, incy) = (-2i32, 3i32);
        let x_span = (n - 1) * 2 + 1;
        let y_span = (m - 1) * 3 + 1;
        let sentinel = -777.0f32;
        let hx_strided: Vec<f32> = (0..x_span).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let mut hy_strided = vec![sentinel; y_span];
        for i in 0..m {
            hy_strided[i * 3] = (i as f32) * 0.25;
        }
        let alpha = 2.0f32;
        let beta = 0.5f32;

        let mut expected_y = hy_strided.clone();
        for row in 0..m {
            let mut dot = 0.0f32;
            for p in 0..n {
                let x_idx = (n - 1 - p) * 2;
                dot = ha[row + p * lda].mul_add(hx_strided[x_idx], dot);
            }
            expected_y[row * 3] = alpha * dot + beta * hy_strided[row * 3];
        }

        let (mut d_xs, mut d_ys) = (core::ptr::null_mut(), core::ptr::null_mut());
        assert_eq!(
            cudaMalloc(&mut d_xs, hx_strided.len() * 4),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMalloc(&mut d_ys, hy_strided.len() * 4),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                d_xs,
                hx_strided.as_ptr() as *const c_void,
                hx_strided.len() * 4,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                d_ys,
                hy_strided.as_ptr() as *const c_void,
                hy_strided.len() * 4,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );

        assert_eq!(
            cublasSgemv_v2(
                handle,
                CublasOperationT::CUBLAS_OP_N,
                m as c_int,
                n as c_int,
                &alpha,
                d_a as *const f32,
                lda as c_int,
                d_xs as *const f32,
                incx,
                &beta,
                d_ys as *mut f32,
                incy,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        let mut got_ys = vec![0.0f32; y_span];
        assert_eq!(
            cudaMemcpy(
                got_ys.as_mut_ptr() as *mut c_void,
                d_ys,
                got_ys.len() * 4,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for (idx, (&g, &e)) in got_ys.iter().zip(expected_y.iter()).enumerate() {
            if idx % 3 == 0 {
                assert!((g - e).abs() < 1e-4, "idx={idx}: got={g} exp={e}");
            } else {
                assert_eq!(g, sentinel, "inter-stride gap modified at idx={idx}");
            }
        }

        assert_eq!(cudaFree(d_xs), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_ys), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_a), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(d_ws), CudaErrorT::CudaSuccess);
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn cublas_strsm_batched_right_upper_indirect_device_ptrs() {
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);

        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(
            cublasCreate_v2(&mut handle),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        // Exact `llama.cpp` `solve_tri.cu` shape: X * A = alpha * B, with A 3x3 upper triangular,
        // B 2x3 column-major, batchCount = 2, device pointer arrays.
        // A0 = [[2, 1, 3], [0, 4, 2], [0, 0, 5]] (col-major: [2,0,0, 1,4,0, 3,2,5])
        // X0_true = [[1, 2, 3], [4, 5, 6]] (col-major: [1,4, 2,5, 3,6])
        // B0 = X0_true * A0 / alpha (with alpha = 0.5 -> B0 = 2 * X0_true * A0)
        let a0: [f32; 9] = [2.0, 0.0, 0.0, 1.0, 4.0, 0.0, 3.0, 2.0, 5.0];
        let x0_true: [f32; 6] = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
        let alpha = 0.5f32;
        let mut b0 = [0.0f32; 6];
        for r in 0..2 {
            for c in 0..3 {
                let mut s = 0.0f32;
                for p in 0..3 {
                    s += x0_true[r + p * 2] * a0[p + c * 3];
                }
                b0[r + c * 2] = s / alpha;
            }
        }

        let mut d_a0: *mut c_void = core::ptr::null_mut();
        let mut d_a1: *mut c_void = core::ptr::null_mut();
        let mut d_b0: *mut c_void = core::ptr::null_mut();
        let mut d_b1: *mut c_void = core::ptr::null_mut();
        let mut d_a_arr: *mut c_void = core::ptr::null_mut();
        let mut d_b_arr: *mut c_void = core::ptr::null_mut();
        assert_eq!(cudaMalloc(&mut d_a0, 36), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_a1, 36), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_b0, 24), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_b1, 24), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_a_arr, 16), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMalloc(&mut d_b_arr, 16), CudaErrorT::CudaSuccess);

        let b1: Vec<f32> = b0.iter().map(|v| v * 3.0).collect();
        for (dst, src, len) in [
            (d_a0, a0.as_ptr() as *const c_void, 36usize),
            (d_a1, a0.as_ptr() as *const c_void, 36usize),
            (d_b0, b0.as_ptr() as *const c_void, 24usize),
            (d_b1, b1.as_ptr() as *const c_void, 24usize),
        ] {
            assert_eq!(
                cudaMemcpy(dst, src, len, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
        }
        let h_a_ptrs: [u64; 2] = [d_a0 as u64, d_a1 as u64];
        let h_b_ptrs: [u64; 2] = [d_b0 as u64, d_b1 as u64];
        assert_eq!(
            cudaMemcpy(
                d_a_arr,
                h_a_ptrs.as_ptr() as *const c_void,
                16,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                d_b_arr,
                h_b_ptrs.as_ptr() as *const c_void,
                16,
                CudaMemcpyKind::HostToDevice
            ),
            CudaErrorT::CudaSuccess
        );

        assert_eq!(
            cublasStrsmBatched(
                handle,
                CublasSideModeT::CUBLAS_SIDE_RIGHT,
                CublasFillModeT::CUBLAS_FILL_MODE_UPPER,
                CublasOperationT::CUBLAS_OP_N,
                CublasDiagTypeT::CUBLAS_DIAG_NON_UNIT,
                2,
                3,
                &alpha,
                d_a_arr as *const *const f32,
                3,
                d_b_arr as *const *mut f32,
                2,
                2,
            ),
            CublasStatusT::CUBLAS_STATUS_SUCCESS
        );

        let mut got0 = [0.0f32; 6];
        let mut got1 = [0.0f32; 6];
        assert_eq!(
            cudaMemcpy(
                got0.as_mut_ptr() as *mut c_void,
                d_b0,
                24,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaMemcpy(
                got1.as_mut_ptr() as *mut c_void,
                d_b1,
                24,
                CudaMemcpyKind::DeviceToHost
            ),
            CudaErrorT::CudaSuccess
        );
        for i in 0..6 {
            assert!((got0[i] - x0_true[i]).abs() < 1e-4, "b0[{i}]: got={} exp={}", got0[i], x0_true[i]);
            assert!((got1[i] - x0_true[i] * 3.0).abs() < 1e-4, "b1[{i}]: got={} exp={}", got1[i], x0_true[i] * 3.0);
        }

        for p in [d_a0, d_a1, d_b0, d_b1, d_a_arr, d_b_arr] {
            assert_eq!(cudaFree(p), CudaErrorT::CudaSuccess);
        }
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn flash_attention_f16_gqa_causal_decode_and_graph_match_cpu() {
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        // Parameter validation checks
        assert_eq!(
            amdaFlashAttentionF16(
                core::ptr::null_mut(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                1,
                8,
                2,
                16,
                16,
                64,
                0.125,
                1,
            ),
            CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED
        );
        assert_eq!(
            amdaFlashAttentionF16(
                handle,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                1,
                7,
                2, // non-divisible GQA ratio
                16,
                16,
                64,
                0.125,
                1,
            ),
            CublasStatusT::CUBLAS_STATUS_INVALID_VALUE
        );

        let cases = [
            // (batch, nh_q, nh_kv, seq_q, seq_kv, head_dim, causal)
            (1usize, 8usize, 2usize, 19usize, 19usize, 128usize, 1),
            (2usize, 6usize, 2usize, 11usize, 23usize, 80usize, 0),
            (1usize, 8usize, 2usize, 1usize, 37usize, 128usize, 1),
            (1usize, 4usize, 2usize, 5usize, 29usize, 64usize, 1),
        ];

        for (b, nh_q, nh_kv, sq, skv, d, causal) in cases {
            let scale = 1.0f32 / (d as f32).sqrt();
            let q_len = b * nh_q * sq * d;
            let kv_len = b * nh_kv * skv * d;
            let mut h_q = vec![0u16; q_len];
            let mut h_k = vec![0u16; kv_len];
            let mut h_v = vec![0u16; kv_len];
            for (i, slot) in h_q.iter_mut().enumerate() {
                let v = (((i * 13 + 5) % 31) as f32 - 15.0) * 0.0625;
                *slot = f32_to_f16_bits(v);
            }
            for (i, slot) in h_k.iter_mut().enumerate() {
                let v = (((i * 17 + 3) % 29) as f32 - 14.0) * 0.0625;
                *slot = f32_to_f16_bits(v);
            }
            for (i, slot) in h_v.iter_mut().enumerate() {
                let v = (((i * 7 + 11) % 23) as f32 - 11.0) * 0.0625;
                *slot = f32_to_f16_bits(v);
            }

            let mut d_q: *mut c_void = core::ptr::null_mut();
            let mut d_k: *mut c_void = core::ptr::null_mut();
            let mut d_v: *mut c_void = core::ptr::null_mut();
            let mut d_o: *mut c_void = core::ptr::null_mut();
            assert_eq!(cudaMalloc(&mut d_q, q_len * 2), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_k, kv_len * 2), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_v, kv_len * 2), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_o, q_len * 2), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(d_q, h_q.as_ptr().cast(), q_len * 2, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(d_k, h_k.as_ptr().cast(), kv_len * 2, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(d_v, h_v.as_ptr().cast(), kv_len * 2, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );

            assert_eq!(
                amdaFlashAttentionF16(
                    handle,
                    d_q,
                    d_k,
                    d_v,
                    d_o,
                    b as c_int,
                    nh_q as c_int,
                    nh_kv as c_int,
                    sq as c_int,
                    skv as c_int,
                    d as c_int,
                    scale,
                    causal,
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );

            let mut h_o = vec![0u16; q_len];
            assert_eq!(
                cudaMemcpy(h_o.as_mut_ptr().cast(), d_o, q_len * 2, CudaMemcpyKind::DeviceToHost),
                CudaErrorT::CudaSuccess
            );

            let gqa_grp = nh_q / nh_kv;
            let q_off = if causal != 0 { skv.saturating_sub(sq) } else { 0 };
            let mut max_err = 0.0f64;
            for bi in 0..b {
                for hq in 0..nh_q {
                    let hkv = hq / gqa_grp;
                    for qi in 0..sq {
                        let kv_lim = if causal != 0 {
                            skv.min(qi + q_off + 1)
                        } else {
                            skv
                        };
                        let mut scores = vec![0.0f64; kv_lim];
                        let mut m_max = f64::NEG_INFINITY;
                        for (kvi, sc_slot) in scores.iter_mut().enumerate() {
                            let mut dot = 0.0f64;
                            for di in 0..d {
                                let qv = f64::from(f16_bits_to_f32(
                                    h_q[((bi * nh_q + hq) * sq + qi) * d + di],
                                ));
                                let kv = f64::from(f16_bits_to_f32(
                                    h_k[((bi * nh_kv + hkv) * skv + kvi) * d + di],
                                ));
                                dot += qv * kv;
                            }
                            let s = dot * f64::from(scale);
                            *sc_slot = s;
                            if s > m_max {
                                m_max = s;
                            }
                        }
                        let mut denom = 0.0f64;
                        let mut probs = vec![0.0f64; kv_lim];
                        for (kvi, &s) in scores.iter().enumerate() {
                            let p = (s - m_max).exp();
                            probs[kvi] = p;
                            denom += p;
                        }
                        for di in 0..d {
                            let mut acc = 0.0f64;
                            for (kvi, &p) in probs.iter().enumerate() {
                                let vv = f64::from(f16_bits_to_f32(
                                    h_v[((bi * nh_kv + hkv) * skv + kvi) * d + di],
                                ));
                                acc += (p / denom) * vv;
                            }
                            let got = f64::from(f16_bits_to_f32(
                                h_o[((bi * nh_q + hq) * sq + qi) * d + di],
                            ));
                            let err = (got - acc).abs();
                            if err > max_err {
                                max_err = err;
                            }
                        }
                    }
                }
            }
            assert!(
                max_err < 3e-3,
                "FlashAttention mismatch on case ({b},{nh_q},{nh_kv},{sq},{skv},{d},{causal}): max_err={max_err:.3e}"
            );

            for p in [d_q, d_k, d_v, d_o] {
                assert_eq!(cudaFree(p), CudaErrorT::CudaSuccess);
            }
        }

        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }

    #[test]
    fn amda_q4_0_gemv_and_wave64_warp_packing_compile_and_execute() {
        let q4_ptx = fast_kernels::Q4_GEMV_PTX_MODULE.trim_end_matches('\0');
        let compiler = Compiler::with_cache_dir(None);
        let tc = LlvmToolchain::discover();

        // 1. Verify Wave64 `2×32 -> 64-lane` warp-packing emits `@amda_gemv_q4_0_f32_ptx__amda_wp64`
        //    on CDNA3 `gfx942` (and omits it on Wave32 `gfx1100`), plus native `amda_q4_gemv_f32` HSACO!
        let art_942 = compiler
            .compile_ptx_with_policy(q4_ptx, IsaTarget::Gfx942, TierPolicy::ForceTier1)
            .expect("compile Q4 PTX on gfx942");
        assert!(
            amda_compiler::is_wave64_warp_pack_eligible(&art_942.ir.kernels[0], IsaTarget::Gfx942),
            "1-warp barrier-free Q4 PTX kernel must be Wave64 warp-pack eligible"
        );
        if let Some(llvm) = &art_942.llvm_ir {
            assert!(llvm.contains("define amdgpu_kernel void @amda_gemv_q4_0_f32_ptx__amda_wp64("));
            validate_llvm_ir(llvm).expect("warp-packed LLVM IR must validate");
        }
        if tc.has_codegen_tools() {
            let parsed_wp = amda_elf::parse_hsaco(&art_942.hsaco).expect("parse gfx942 Q4 HSACO");
            assert!(
                parsed_wp
                    .kernels
                    .iter()
                    .any(|k| k.name == "amda_gemv_q4_0_f32_ptx__amda_wp64"),
                "gfx942 HSACO must carry warp-packed companion entry"
            );
            let nat_q4 = compiler
                .compile_q4_gemv_module(IsaTarget::Gfx942)
                .expect("native Wave64 Q4 GEMV HSACO");
            let parsed_nat = amda_elf::parse_hsaco(&nat_q4.hsaco).expect("parse native Q4 HSACO");
            assert_eq!(parsed_nat.kernels[0].name, "amda_q4_gemv_f32");
        }

        // 2. End-to-end execution of `amdaGemvQ4_0F32` against CPU reference across ragged row counts!
        let _guard = BLAS_TEST_LOCK.lock().expect("blas lock");
        assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
        let mut handle: CublasHandleT = core::ptr::null_mut();
        assert_eq!(cublasCreate_v2(&mut handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);

        for (rows, cols) in [(17usize, 64usize), (32, 128)] {
            let nblocks_per_row = cols / 32;
            let total_blocks = rows * nblocks_per_row;
            let mut h_w = vec![0u8; total_blocks * 18];
            let mut h_x = vec![0.0f32; cols];
            for (c, slot) in h_x.iter_mut().enumerate() {
                *slot = ((c as i32 % 23) - 11) as f32 * 0.125;
            }
            let mut cpu_y = vec![0.0f32; rows];
            for (r, slot) in cpu_y.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for b in 0..nblocks_per_row {
                    let gblk = r * nblocks_per_row + b;
                    let d_f32 = 0.05f32 * ((gblk % 7) as f32 + 1.0);
                    let d_bits = f32_to_f16_bits(d_f32);
                    let d_exact = f16_bits_to_f32(d_bits);
                    let base = gblk * 18;
                    h_w[base..base + 2].copy_from_slice(&d_bits.to_le_bytes());
                    for j in 0..16 {
                        let lo = ((gblk * 13 + j * 3) % 16) as u8;
                        let hi = ((gblk * 7 + j * 5 + 3) % 16) as u8;
                        h_w[base + 2 + j] = lo | (hi << 4);
                        let w_lo = (lo as i32 - 8) as f32;
                        let w_hi = (hi as i32 - 8) as f32;
                        acc += d_exact * (w_lo * h_x[b * 32 + j] + w_hi * h_x[b * 32 + 16 + j]);
                    }
                }
                *slot = acc;
            }

            let (mut d_w, mut d_x, mut d_y) = (
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            );
            assert_eq!(cudaMalloc(&mut d_w, h_w.len()), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_x, cols * 4), CudaErrorT::CudaSuccess);
            assert_eq!(cudaMalloc(&mut d_y, rows * 4), CudaErrorT::CudaSuccess);
            assert_eq!(
                cudaMemcpy(d_w, h_w.as_ptr().cast(), h_w.len(), CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );
            assert_eq!(
                cudaMemcpy(d_x, h_x.as_ptr().cast(), cols * 4, CudaMemcpyKind::HostToDevice),
                CudaErrorT::CudaSuccess
            );

            assert_eq!(
                amdaGemvQ4_0F32(
                    handle,
                    rows as c_int,
                    cols as c_int,
                    d_w,
                    d_x as *const f32,
                    d_y as *mut f32,
                ),
                CublasStatusT::CUBLAS_STATUS_SUCCESS
            );

            let mut gpu_y = vec![0.0f32; rows];
            assert_eq!(
                cudaMemcpy(
                    gpu_y.as_mut_ptr().cast(),
                    d_y,
                    rows * 4,
                    CudaMemcpyKind::DeviceToHost
                ),
                CudaErrorT::CudaSuccess
            );
            for r in 0..rows {
                let err = (gpu_y[r] - cpu_y[r]).abs();
                assert!(
                    err < 1e-4,
                    "amdaGemvQ4_0F32 mismatch at r={r} ({rows}x{cols}): gpu={} cpu={} err={err}",
                    gpu_y[r],
                    cpu_y[r]
                );
            }

            for p in [d_w, d_x, d_y] {
                assert_eq!(cudaFree(p), CudaErrorT::CudaSuccess);
            }
        }

        // Invalid dimensions must return CUBLAS_STATUS_INVALID_VALUE
        assert_eq!(
            amdaGemvQ4_0F32(handle, 8, 30, core::ptr::null(), core::ptr::null(), core::ptr::null_mut()),
            CublasStatusT::CUBLAS_STATUS_INVALID_VALUE
        );
        assert_eq!(cublasDestroy_v2(handle), CublasStatusT::CUBLAS_STATUS_SUCCESS);
    }
}

#[cfg(all(target_os = "linux", not(test)))]
include!(concat!(env!("OUT_DIR"), "/symver.rs"));

