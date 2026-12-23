//! ATen Level-1/2/3 BLAS, FP8 rowwise post-scaling, `cublasLt` v13 extensions,
//! and complete audited link-safe `libcublas.so.{12,13}` / `libcublasLt.so.{12,13}` exports.

use crate::kernels::EXTRA_BLAS_KERNELS_PTX;
use crate::{
    blas_try, resolve_cuda_api, resolve_extended_cuda_api, ScalarContext, CUcontext, CUdeviceptr,
    CUfunction, CUmodule, CUstream, CudaDataTypeT, CudaDispatchTable, CudaStreamT, CublasHandleT,
    CublasLtMatmulAlgoT, CublasLtMatmulDescT, CublasLtMatrixLayoutT, CublasOperationT,
    CublasStatusT, CUDA_SUCCESS,
};
use core::ffi::{c_double, c_float, c_int, c_longlong, c_void};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct CuDoubleComplex {
    pub x: c_double,
    pub y: c_double,
}

#[derive(Clone, Copy)]
struct ExtraBlasModule {
    fn_reduce_f32: usize,
    _module: usize,
    fn_gemm_f64: usize,
    fn_gemm_z64: usize,
    fn_axpy_f32: usize,
    fn_scal_f32: usize,
    fn_copy_f32: usize,
    fn_lt_rowwise_scale: usize,
}

static EXTRA_BLAS_MOD: OnceLock<Mutex<HashMap<usize, ExtraBlasModule>>> = OnceLock::new();

fn load_extra_blas_module(
    api: &CudaDispatchTable,
) -> Result<ExtraBlasModule, CublasStatusT> {
    let mut cur_ctx: CUcontext = core::ptr::null_mut();
    let _ = (api.cu_ctx_get_current)(&mut cur_ctx);
    let ctx_key = cur_ctx as usize;
    let lock = EXTRA_BLAS_MOD.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = lock.lock().expect("extra blas mod lock");
    if let Some(m) = guard.get(&ctx_key) {
        return Ok(*m);
    }
    let mut module: CUmodule = core::ptr::null_mut();
    if (api.cu_module_load_data)(&mut module, EXTRA_BLAS_KERNELS_PTX.as_ptr().cast())
        != CUDA_SUCCESS
    {
        return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
    }
    let get = |cname: &core::ffi::CStr| -> Result<usize, CublasStatusT> {
        let mut f: CUfunction = core::ptr::null_mut();
        if (api.cu_module_get_function)(&mut f, module, cname.as_ptr()) != CUDA_SUCCESS {
            return Err(CublasStatusT::CUBLAS_STATUS_INTERNAL_ERROR);
        }
        Ok(f as usize)
    };
    let loaded = ExtraBlasModule {
        _module: module as usize,
        fn_reduce_f32: get(c"amda_reduce_f32")?,
        fn_gemm_f64: get(c"amda_gemm_f64")?,
        fn_gemm_z64: get(c"amda_gemm_z64")?,
        fn_axpy_f32: get(c"amda_axpy_f32")?,
        fn_scal_f32: get(c"amda_scal_f32")?,
        fn_copy_f32: get(c"amda_copy_f32")?,
        fn_lt_rowwise_scale: get(c"amda_lt_rowwise_scale")?,
    };
    guard.insert(ctx_key, loaded);
    Ok(loaded)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_lt_rowwise_scale(
    stream: CudaStreamT,
    d_ptr: *mut c_void,
    m: u32,
    n: u32,
    ldc: u32,
    stride_c: u64,
    a_scale_ptr: u64,
    b_scale_ptr: u64,
    a_vec: u32,
    b_vec: u32,
    out_kind: u32,
    bias_ptr: u64,
    flags: u32,
) -> Result<(), CublasStatusT> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let api = resolve_cuda_api()?;
    let fn_rs = load_extra_blas_module(api)?.fn_lt_rowwise_scale;
    let mut d = d_ptr as u64;
    let mut m_v = m;
    let mut n_v = n;
    let mut ldc_v = ldc;
    let mut sc_v = stride_c;
    let mut sa_v = a_scale_ptr;
    let mut sb_v = b_scale_ptr;
    let mut av_v = a_vec;
    let mut bv_v = b_vec;
    let mut ok_v = out_kind;
    let mut bp_v = bias_ptr;
    let mut fl_v = flags;
    let mut params: [*mut c_void; 12] = [
        (&mut d as *mut u64).cast(),
        (&mut m_v as *mut u32).cast(),
        (&mut n_v as *mut u32).cast(),
        (&mut ldc_v as *mut u32).cast(),
        (&mut sc_v as *mut u64).cast(),
        (&mut sa_v as *mut u64).cast(),
        (&mut sb_v as *mut u64).cast(),
        (&mut av_v as *mut u32).cast(),
        (&mut bv_v as *mut u32).cast(),
        (&mut ok_v as *mut u32).cast(),
        (&mut bp_v as *mut u64).cast(),
        (&mut fl_v as *mut u32).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        fn_rs as CUfunction,
        m.div_ceil(16),
        n.div_ceil(16),
        1,
        16,
        16,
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

fn start_and_step_bytes(n: c_int, inc: c_int, elem_bytes: u64) -> (u64, u64) {
    let start = if inc > 0 || n <= 1 {
        0
    } else {
        ((n - 1) as u64).saturating_mul(((-i64::from(inc)) as u64).saturating_mul(elem_bytes))
    };
    let step = (i64::from(inc) * (elem_bytes as i64)) as u64;
    (start, step)
}

// ============================================================================
// Missing `libcublasLt.so.13` exports (vLLM / PyTorch CUDA 13)
// ============================================================================

#[no_mangle]
pub extern "C" fn cublasLtGetVersion() -> usize {
    130_500
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasLtMatmulAlgoInit(
    lightHandle: *mut c_void,
    _computeType: c_int,
    _scaleType: c_int,
    _Atype: c_int,
    _Btype: c_int,
    _Ctype: c_int,
    _Dtype: c_int,
    algoId: c_int,
    algo: *mut CublasLtMatmulAlgoT,
) -> CublasStatusT {
    blas_try(|| {
        if lightHandle.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if algo.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        unsafe {
            *algo = CublasLtMatmulAlgoT {
                data: [algoId.max(1) as u64, 0, 0, 0, 0, 0, 0, 0],
            };
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasLtMatmulAlgoCheck(
    lightHandle: *mut c_void,
    operationDesc: CublasLtMatmulDescT,
    Adesc: CublasLtMatrixLayoutT,
    Bdesc: CublasLtMatrixLayoutT,
    Cdesc: CublasLtMatrixLayoutT,
    Ddesc: CublasLtMatrixLayoutT,
    algo: *const CublasLtMatmulAlgoT,
    result: *mut crate::CublasLtMatmulHeuristicResultT,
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
            || algo.is_null()
            || result.is_null()
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        unsafe {
            *result = crate::CublasLtMatmulHeuristicResultT {
                algo: *algo,
                workspaceSize: 0,
                state: CublasStatusT::CUBLAS_STATUS_SUCCESS,
                wavesCount: 1.0,
                reserved: [0; 4],
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoConfigSetAttribute(
    algo: *mut CublasLtMatmulAlgoT,
    _attr: c_int,
    buf: *const c_void,
    _sizeInBytes: usize,
) -> CublasStatusT {
    if algo.is_null() || buf.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cublasLtMatmulAlgoConfigGetAttribute(
    algo: *const CublasLtMatmulAlgoT,
    attr: c_int,
    buf: *mut c_void,
    sizeInBytes: usize,
    sizeWritten: *mut usize,
) -> CublasStatusT {
    if algo.is_null() {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    }
    let val: u32 = match attr {
        0 => 1,
        1 => 256,
        _ => 0,
    };
    if !sizeWritten.is_null() {
        unsafe {
            *sizeWritten = 4;
        }
    }
    if !buf.is_null() && sizeInBytes >= 4 {
        unsafe {
            *(buf as *mut u32) = val;
        }
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

// ============================================================================
// Missing ATen Level-1/2/3 Real BLAS & Runtime Helpers
// ============================================================================

#[no_mangle]
pub extern "C" fn cublasSetSmCountTarget(
    handle: CublasHandleT,
    _smCountTarget: c_int,
) -> CublasStatusT {
    if handle.is_null() {
        return CublasStatusT::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    CublasStatusT::CUBLAS_STATUS_SUCCESS
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSgemmEx(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_float,
    A: *const c_void,
    Atype: CudaDataTypeT,
    lda: c_int,
    B: *const c_void,
    Btype: CudaDataTypeT,
    ldb: c_int,
    beta: *const c_float,
    C: *mut c_void,
    Ctype: CudaDataTypeT,
    ldc: c_int,
) -> CublasStatusT {
    crate::cublasGemmEx(
        handle,
        transa,
        transb,
        m,
        n,
        k,
        alpha.cast(),
        A,
        Atype,
        lda,
        B,
        Btype,
        ldb,
        beta.cast(),
        C,
        Ctype,
        ldc,
        crate::CublasComputeTypeT::CUBLAS_COMPUTE_32F,
        crate::CublasGemmAlgoT::CUBLAS_GEMM_DEFAULT,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemm_v2(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_double,
    A: *const c_double,
    lda: c_int,
    B: *const c_double,
    ldb: c_int,
    beta: *const c_double,
    C: *mut c_double,
    ldc: c_int,
) -> CublasStatusT {
    cublasDgemmStridedBatched(
        handle, transa, transb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemmStridedBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_double,
    A: *const c_double,
    lda: c_int,
    strideA: c_longlong,
    B: *const c_double,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const c_double,
    C: *mut c_double,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        if A.is_null() || B.is_null() || C.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_dgemm = load_extra_blas_module(api)?.fn_gemm_f64;
        let mut d_a = A as CUdeviceptr;
        let mut d_b = B as CUdeviceptr;
        let mut d_c = C as CUdeviceptr;
        let mut m_v = m as u32;
        let mut n_v = n as u32;
        let mut k_v = k as u32;
        let mut lda_v = lda as u32;
        let mut ldb_v = ldb as u32;
        let mut ldc_v = ldc as u32;
        let mut sa_v = strideA as u64;
        let mut sb_v = strideB as u64;
        let mut sc_v = strideC as u64;
        let mut ta_v = u32::from(!matches!(transa, CublasOperationT::CUBLAS_OP_N));
        let mut tb_v = u32::from(!matches!(transb, CublasOperationT::CUBLAS_OP_N));
        let [mut alpha_v, mut beta_v] = scalars.read([alpha, beta])?;
        let mut params: [*mut c_void; 16] = [
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_c as *mut CUdeviceptr).cast(),
            (&mut m_v as *mut u32).cast(),
            (&mut n_v as *mut u32).cast(),
            (&mut k_v as *mut u32).cast(),
            (&mut lda_v as *mut u32).cast(),
            (&mut ldb_v as *mut u32).cast(),
            (&mut ldc_v as *mut u32).cast(),
            (&mut sa_v as *mut u64).cast(),
            (&mut sb_v as *mut u64).cast(),
            (&mut sc_v as *mut u64).cast(),
            (&mut ta_v as *mut u32).cast(),
            (&mut tb_v as *mut u32).cast(),
            (&mut alpha_v as *mut f64).cast(),
            (&mut beta_v as *mut f64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_dgemm as CUfunction,
            m_v.div_ceil(16),
            n_v.div_ceil(16),
            batchCount as u32,
            16,
            16,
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
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemmBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_double,
    Aarray: *const *const c_double,
    lda: c_int,
    Barray: *const *const c_double,
    ldb: c_int,
    beta: *const c_double,
    Carray: *const *mut c_double,
    ldc: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let _ = ScalarContext::for_handle(handle)?;
        if batchCount <= 0 {
            return if batchCount == 0 {
                Ok(())
            } else {
                Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)
            };
        }
        if Aarray.is_null() || Barray.is_null() || Carray.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        for i in 0..(batchCount as usize) {
            let a = unsafe { *Aarray.add(i) };
            let b = unsafe { *Barray.add(i) };
            let c = unsafe { *Carray.add(i) };
            let rc = cublasDgemm_v2(
                handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            );
            if rc != CublasStatusT::CUBLAS_STATUS_SUCCESS {
                return Err(rc);
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemmBatched_64(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: i64,
    n: i64,
    k: i64,
    alpha: *const c_double,
    Aarray: *const *const c_double,
    lda: i64,
    Barray: *const *const c_double,
    ldb: i64,
    beta: *const c_double,
    Carray: *const *mut c_double,
    ldc: i64,
    batchCount: i64,
) -> CublasStatusT {
    let (Ok(m32), Ok(n32), Ok(k32), Ok(lda32), Ok(ldb32), Ok(ldc32), Ok(b32)) = (
        c_int::try_from(m),
        c_int::try_from(n),
        c_int::try_from(k),
        c_int::try_from(lda),
        c_int::try_from(ldb),
        c_int::try_from(ldc),
        c_int::try_from(batchCount),
    ) else {
        return CublasStatusT::CUBLAS_STATUS_INVALID_VALUE;
    };
    cublasDgemmBatched(
        handle, transa, transb, m32, n32, k32, alpha, Aarray, lda32, Barray, ldb32, beta, Carray,
        ldc32, b32,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemm_v2(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuDoubleComplex,
    A: *const CuDoubleComplex,
    lda: c_int,
    B: *const CuDoubleComplex,
    ldb: c_int,
    beta: *const CuDoubleComplex,
    C: *mut CuDoubleComplex,
    ldc: c_int,
) -> CublasStatusT {
    cublasZgemmStridedBatched(
        handle, transa, transb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemmStridedBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuDoubleComplex,
    A: *const CuDoubleComplex,
    lda: c_int,
    strideA: c_longlong,
    B: *const CuDoubleComplex,
    ldb: c_int,
    strideB: c_longlong,
    beta: *const CuDoubleComplex,
    C: *mut CuDoubleComplex,
    ldc: c_int,
    strideC: c_longlong,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null()
            || beta.is_null()
            || m < 0
            || n < 0
            || k < 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || batchCount < 0
        {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if m == 0 || n == 0 || batchCount == 0 {
            return Ok(());
        }
        if A.is_null() || B.is_null() || C.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_zgemm = load_extra_blas_module(api)?.fn_gemm_z64;
        let mut d_a = A as CUdeviceptr;
        let mut d_b = B as CUdeviceptr;
        let mut d_c = C as CUdeviceptr;
        let mut m_v = m as u32;
        let mut n_v = n as u32;
        let mut k_v = k as u32;
        let mut lda_v = lda as u32;
        let mut ldb_v = ldb as u32;
        let mut ldc_v = ldc as u32;
        let mut sa_v = strideA as u64;
        let mut sb_v = strideB as u64;
        let mut sc_v = strideC as u64;
        let mut ta_v = transa as u32;
        let mut tb_v = transb as u32;
        let [a_val, b_val] = scalars.read([alpha, beta])?;
        let mut ar_v = a_val.x;
        let mut ai_v = a_val.y;
        let mut br_v = b_val.x;
        let mut bi_v = b_val.y;
        let mut params: [*mut c_void; 18] = [
            (&mut d_a as *mut CUdeviceptr).cast(),
            (&mut d_b as *mut CUdeviceptr).cast(),
            (&mut d_c as *mut CUdeviceptr).cast(),
            (&mut m_v as *mut u32).cast(),
            (&mut n_v as *mut u32).cast(),
            (&mut k_v as *mut u32).cast(),
            (&mut lda_v as *mut u32).cast(),
            (&mut ldb_v as *mut u32).cast(),
            (&mut ldc_v as *mut u32).cast(),
            (&mut sa_v as *mut u64).cast(),
            (&mut sb_v as *mut u64).cast(),
            (&mut sc_v as *mut u64).cast(),
            (&mut ta_v as *mut u32).cast(),
            (&mut tb_v as *mut u32).cast(),
            (&mut ar_v as *mut f64).cast(),
            (&mut ai_v as *mut f64).cast(),
            (&mut br_v as *mut f64).cast(),
            (&mut bi_v as *mut f64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_zgemm as CUfunction,
            m_v.div_ceil(16),
            n_v.div_ceil(16),
            batchCount as u32,
            16,
            16,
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
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasZgemmBatched(
    handle: CublasHandleT,
    transa: CublasOperationT,
    transb: CublasOperationT,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const CuDoubleComplex,
    Aarray: *const *const CuDoubleComplex,
    lda: c_int,
    Barray: *const *const CuDoubleComplex,
    ldb: c_int,
    beta: *const CuDoubleComplex,
    Carray: *const *mut CuDoubleComplex,
    ldc: c_int,
    batchCount: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let _ = ScalarContext::for_handle(handle)?;
        if batchCount <= 0 {
            return if batchCount == 0 {
                Ok(())
            } else {
                Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE)
            };
        }
        if Aarray.is_null() || Barray.is_null() || Carray.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        for i in 0..(batchCount as usize) {
            let a = unsafe { *Aarray.add(i) };
            let b = unsafe { *Barray.add(i) };
            let c = unsafe { *Carray.add(i) };
            let rc = cublasZgemm_v2(
                handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            );
            if rc != CublasStatusT::CUBLAS_STATUS_SUCCESS {
                return Err(rc);
            }
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasDgemv_v2(
    handle: CublasHandleT,
    trans: CublasOperationT,
    m: c_int,
    n: c_int,
    alpha: *const c_double,
    A: *const c_double,
    lda: c_int,
    x: *const c_double,
    incx: c_int,
    beta: *const c_double,
    y: *mut c_double,
    incy: c_int,
) -> CublasStatusT {
    if incx == 1 && incy == 1 {
        let (out_len, in_len) = if matches!(trans, CublasOperationT::CUBLAS_OP_N) {
            (m, n)
        } else {
            (n, m)
        };
        return cublasDgemm_v2(
            handle,
            trans,
            CublasOperationT::CUBLAS_OP_N,
            out_len,
            1,
            in_len,
            alpha,
            A,
            lda,
            x,
            in_len.max(1),
            beta,
            y,
            out_len.max(1),
        );
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cublasSaxpy_v2(
    handle: CublasHandleT,
    n: c_int,
    alpha: *const c_float,
    x: *const c_float,
    incx: c_int,
    y: *mut c_float,
    incy: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            return Ok(());
        }
        if x.is_null() || y.is_null() || incx == 0 || incy == 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_axpy = load_extra_blas_module(api)?.fn_axpy_f32;
        let (sx, dx) = start_and_step_bytes(n, incx, 4);
        let (sy, dy) = start_and_step_bytes(n, incy, 4);
        let mut n_v = n as u32;
        let [mut a_v] = scalars.read([alpha])?;
        let mut xp = x as u64;
        let mut sx_v = sx;
        let mut dx_v = dx;
        let mut yp = y as u64;
        let mut sy_v = sy;
        let mut dy_v = dy;
        let mut params: [*mut c_void; 8] = [
            (&mut n_v as *mut u32).cast(),
            (&mut a_v as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut sx_v as *mut u64).cast(),
            (&mut dx_v as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut sy_v as *mut u64).cast(),
            (&mut dy_v as *mut u64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_axpy as CUfunction,
            n_v.div_ceil(256),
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
pub extern "C" fn cublasSscal_v2(
    handle: CublasHandleT,
    n: c_int,
    alpha: *const c_float,
    x: *mut c_float,
    incx: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if alpha.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            return Ok(());
        }
        if x.is_null() || incx == 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_scal = load_extra_blas_module(api)?.fn_scal_f32;
        let (sx, dx) = start_and_step_bytes(n, incx, 4);
        let mut n_v = n as u32;
        let [mut a_v] = scalars.read([alpha])?;
        let mut xp = x as u64;
        let mut sx_v = sx;
        let mut dx_v = dx;
        let mut params: [*mut c_void; 5] = [
            (&mut n_v as *mut u32).cast(),
            (&mut a_v as *mut f32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut sx_v as *mut u64).cast(),
            (&mut dx_v as *mut u64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_scal as CUfunction,
            n_v.div_ceil(256),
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
pub extern "C" fn cublasScopy_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    y: *mut c_float,
    incy: c_int,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        let stream = scalars.stream;
        if n <= 0 {
            return Ok(());
        }
        if x.is_null() || y.is_null() || incx == 0 || incy == 0 {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        let api = resolve_cuda_api()?;
        let fn_copy = load_extra_blas_module(api)?.fn_copy_f32;
        let (sx, dx) = start_and_step_bytes(n, incx, 4);
        let (sy, dy) = start_and_step_bytes(n, incy, 4);
        let mut n_v = n as u32;
        let mut xp = x as u64;
        let mut sx_v = sx;
        let mut dx_v = dx;
        let mut yp = y as u64;
        let mut sy_v = sy;
        let mut dy_v = dy;
        let mut params: [*mut c_void; 7] = [
            (&mut n_v as *mut u32).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut sx_v as *mut u64).cast(),
            (&mut dx_v as *mut u64).cast(),
            (&mut yp as *mut u64).cast(),
            (&mut sy_v as *mut u64).cast(),
            (&mut dy_v as *mut u64).cast(),
        ];
        let rc = (api.cu_launch_kernel)(
            fn_copy as CUfunction,
            n_v.div_ceil(256),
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

#[repr(u32)]
enum Reduction {
    Dot = 0,
    Norm = 1,
    Asum = 2,
}

fn device_reduction(
    stream: CudaStreamT,
    op: Reduction,
    n: c_int,
    (x, incx): (*const f32, c_int),
    (y, incy): (*const f32, c_int),
    result: *mut f32,
) -> Result<(), CublasStatusT> {
    crate::scalar_memory_type(result.cast())?;
    if n > 0 && (x.is_null() || y.is_null() || incx == 0 || incy == 0) {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let api = resolve_cuda_api()?;
    let kernel = load_extra_blas_module(api)?.fn_reduce_f32;
    let (sx, dx) = start_and_step_bytes(n, incx, 4);
    let (sy, dy) = start_and_step_bytes(n, incy, 4);
    let mut args = [x as u64 + sx, dx, y as u64 + sy, dy, result as u64];
    let mut count = n.max(0) as u32;
    let mut kind = op as u32;
    let [xp, xs, yp, ys, out] = args.each_mut().map(|v| std::ptr::from_mut(v).cast());
    let mut params = [
        xp,
        xs,
        yp,
        ys,
        out,
        std::ptr::from_mut(&mut count).cast(),
        std::ptr::from_mut(&mut kind).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        kernel as CUfunction,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        stream,
        params.as_mut_ptr(),
        core::ptr::null_mut(),
    );
    if rc != CUDA_SUCCESS {
        return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
    }
    Ok(())
}

fn read_strided_f32_vec(
    ptr: *const c_float,
    n: c_int,
    inc: c_int,
) -> Result<Vec<f32>, CublasStatusT> {
    if n <= 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() || inc == 0 {
        return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
    }
    let ext = resolve_extended_cuda_api();
    let dtoh = ext
        .cu_memcpy_dtoh
        .ok_or(CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED)?;
    let abs_inc = inc.unsigned_abs() as usize;
    let span = ((n as usize - 1) * abs_inc) + 1;
    let mut raw = vec![0.0f32; span];
    if dtoh(raw.as_mut_ptr().cast(), ptr as CUdeviceptr, span * 4) != CUDA_SUCCESS {
        return Err(CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED);
    }
    if inc == 1 {
        return Ok(raw);
    }
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..(n as usize) {
        let idx = if inc > 0 {
            i * abs_inc
        } else {
            (n as usize - 1 - i) * abs_inc
        };
        out.push(raw[idx]);
    }
    Ok(out)
}

#[no_mangle]
pub extern "C" fn cublasSdot_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    y: *const c_float,
    incy: c_int,
    result: *mut c_float,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        if scalars.device {
            return device_reduction(
                scalars.stream,
                Reduction::Dot,
                n,
                (x, incx),
                (y, incy),
                result,
            );
        }
        if result.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            unsafe {
                *result = 0.0;
            }
            return Ok(());
        }
        let vx = read_strided_f32_vec(x, n, incx)?;
        let vy = read_strided_f32_vec(y, n, incy)?;
        let sum: f64 = vx
            .iter()
            .zip(vy.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        unsafe {
            *result = sum as f32;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSnrm2_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    result: *mut c_float,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        if scalars.device {
            return device_reduction(
                scalars.stream,
                Reduction::Norm,
                n,
                (x, incx),
                (x, incx),
                result,
            );
        }
        if result.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            unsafe {
                *result = 0.0;
            }
            return Ok(());
        }
        let vx = read_strided_f32_vec(x, n, incx)?;
        let ss: f64 = vx.iter().map(|&a| f64::from(a) * f64::from(a)).sum();
        unsafe {
            *result = ss.sqrt() as f32;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn cublasSasum_v2(
    handle: CublasHandleT,
    n: c_int,
    x: *const c_float,
    incx: c_int,
    result: *mut c_float,
) -> CublasStatusT {
    blas_try(|| {
        let scalars = ScalarContext::for_handle(handle)?;
        if scalars.device {
            return device_reduction(
                scalars.stream,
                Reduction::Asum,
                n,
                (x, incx),
                (x, incx),
                result,
            );
        }
        if result.is_null() {
            return Err(CublasStatusT::CUBLAS_STATUS_INVALID_VALUE);
        }
        if n <= 0 {
            unsafe {
                *result = 0.0;
            }
            return Ok(());
        }
        let vx = read_strided_f32_vec(x, n, incx)?;
        let sum: f64 = vx.iter().map(|&a| f64::from(a).abs()).sum();
        unsafe {
            *result = sum as f32;
        }
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSetVectorAsync(
    n: c_int,
    elemSize: c_int,
    from: *const c_void,
    incx: c_int,
    to: *mut c_void,
    incy: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if n <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if incx == 1 && incy == 1 && elemSize > 0 && !from.is_null() && !to.is_null() {
        let Some(htod) = resolve_extended_cuda_api().cu_memcpy_htod else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        if htod(to as CUdeviceptr, from, (n as usize) * (elemSize as usize)) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasGetVectorAsync(
    n: c_int,
    elemSize: c_int,
    from: *const c_void,
    incx: c_int,
    to: *mut c_void,
    incy: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if n <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if incx == 1 && incy == 1 && elemSize > 0 && !from.is_null() && !to.is_null() {
        let Some(dtoh) = resolve_extended_cuda_api().cu_memcpy_dtoh else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        if dtoh(to, from as CUdeviceptr, (n as usize) * (elemSize as usize)) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasSetMatrixAsync(
    rows: c_int,
    cols: c_int,
    elemSize: c_int,
    A: *const c_void,
    lda: c_int,
    B: *mut c_void,
    ldb: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if rows <= 0 || cols <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if lda == rows && ldb == rows && elemSize > 0 && !A.is_null() && !B.is_null() {
        let Some(htod) = resolve_extended_cuda_api().cu_memcpy_htod else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        let bytes = (rows as usize) * (cols as usize) * (elemSize as usize);
        if htod(B as CUdeviceptr, A, bytes) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cublasGetMatrixAsync(
    rows: c_int,
    cols: c_int,
    elemSize: c_int,
    A: *const c_void,
    lda: c_int,
    B: *mut c_void,
    ldb: c_int,
    _stream: CudaStreamT,
) -> CublasStatusT {
    if rows <= 0 || cols <= 0 {
        return CublasStatusT::CUBLAS_STATUS_SUCCESS;
    }
    if lda == rows && ldb == rows && elemSize > 0 && !A.is_null() && !B.is_null() {
        let Some(dtoh) = resolve_extended_cuda_api().cu_memcpy_dtoh else {
            return CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED;
        };
        let bytes = (rows as usize) * (cols as usize) * (elemSize as usize);
        if dtoh(B, A as CUdeviceptr, bytes) == CUDA_SUCCESS {
            return CublasStatusT::CUBLAS_STATUS_SUCCESS;
        }
        return CublasStatusT::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
}

// Remaining audited complex / double / solver / legacy BLAS exports (ELF closure)
macro_rules! cublas_not_supported {
    ($($name:ident),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name() -> CublasStatusT {
                CublasStatusT::CUBLAS_STATUS_NOT_SUPPORTED
            }
        )*
    };
}

cublas_not_supported!(
    cublasCaxpy_v2,
    cublasCcopy_v2,
    cublasCdotc_v2,
    cublasCdotu_v2,
    cublasCgelsBatched,
    cublasCgemmBatched,
    cublasCgemmStridedBatched,
    cublasCgemm_v2,
    cublasCgemv_v2,
    cublasCgeqrfBatched,
    cublasCgerc_v2,
    cublasCgeru_v2,
    cublasCgetrfBatched,
    cublasCgetrsBatched,
    cublasChemm_v2,
    cublasChemv_v2,
    cublasCher2_v2,
    cublasCher2k_v2,
    cublasCher_v2,
    cublasCherk_v2,
    cublasCrot_v2,
    cublasCrotg_v2,
    cublasCscal_v2,
    cublasCsrot_v2,
    cublasCsscal_v2,
    cublasCswap_v2,
    cublasCsymm_v2,
    cublasCsymv_v2,
    cublasCsyr2_v2,
    cublasCsyr2k_v2,
    cublasCsyr_v2,
    cublasCsyrk_v2,
    cublasCtrmm_v2,
    cublasCtrmv_v2,
    cublasCtrsmBatched,
    cublasCtrsm_v2,
    cublasCtrsv_v2,
    cublasDasum_v2,
    cublasDaxpy_v2,
    cublasDcopy_v2,
    cublasDdot_v2,
    cublasDgelsBatched,
    cublasDgeqrfBatched,
    cublasDger_v2,
    cublasDgetrfBatched,
    cublasDgetrsBatched,
    cublasDnrm2_v2,
    cublasDotEx,
    cublasDrot_v2,
    cublasDrotg_v2,
    cublasDrotm_v2,
    cublasDrotmg_v2,
    cublasDscal_v2,
    cublasDswap_v2,
    cublasDsymm_v2,
    cublasDsymv_v2,
    cublasDsyr2_v2,
    cublasDsyr2k_v2,
    cublasDsyr_v2,
    cublasDsyrk_v2,
    cublasDtrmm_v2,
    cublasDtrmv_v2,
    cublasDtrsmBatched,
    cublasDtrsm_v2,
    cublasDtrsv_v2,
    cublasDzasum_v2,
    cublasDznrm2_v2,
    cublasIcamax_v2,
    cublasIcamin_v2,
    cublasIdamax_v2,
    cublasIdamin_v2,
    cublasIsamax_v2,
    cublasIsamin_v2,
    cublasIzamax_v2,
    cublasIzamin_v2,
    cublasScasum_v2,
    cublasScnrm2_v2,
    cublasSgelsBatched,
    cublasSgeqrfBatched,
    cublasSger_v2,
    cublasSgetrfBatched,
    cublasSgetrsBatched,
    cublasSrot_v2,
    cublasSrotg_v2,
    cublasSrotm_v2,
    cublasSrotmg_v2,
    cublasSswap_v2,
    cublasSsymm_v2,
    cublasSsymv_v2,
    cublasSsyr2_v2,
    cublasSsyr2k_v2,
    cublasSsyr_v2,
    cublasSsyrk_v2,
    cublasStrmm_v2,
    cublasStrmv_v2,
    cublasStrsm_v2,
    cublasStrsv_v2,
    cublasZaxpy_v2,
    cublasZcopy_v2,
    cublasZdotc_v2,
    cublasZdotu_v2,
    cublasZdrot_v2,
    cublasZdscal_v2,
    cublasZgelsBatched,
    cublasZgemv_v2,
    cublasZgeqrfBatched,
    cublasZgerc_v2,
    cublasZgeru_v2,
    cublasZgetrfBatched,
    cublasZgetrsBatched,
    cublasZhemm_v2,
    cublasZhemv_v2,
    cublasZher2_v2,
    cublasZher2k_v2,
    cublasZher_v2,
    cublasZherk_v2,
    cublasZrot_v2,
    cublasZrotg_v2,
    cublasZscal_v2,
    cublasZswap_v2,
    cublasZsymm_v2,
    cublasZsymv_v2,
    cublasZsyr2_v2,
    cublasZsyr2k_v2,
    cublasZsyr_v2,
    cublasZsyrk_v2,
    cublasZtrmm_v2,
    cublasZtrmv_v2,
    cublasZtrsmBatched,
    cublasZtrsm_v2,
    cublasZtrsv_v2,
);
