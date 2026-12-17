//! Clean-room link-safe ELF stubs returning standard unsupported/error status codes for
//! `libcusparse.so.12`, `libcusparseLt.so.0`, `libcusolver.so.{11,12}`, `libcufft.so.{11,12}`,
//! `libnvJitLink.so.{12,13}`, `libcupti.so.{12,13}`, `libcufile.so.0`, `libnvToolsExt.so.1`,
//! and `libnvshmem_host.so.3` (`@NVSHMEM`).

use core::ffi::{c_char, c_int, c_void};

// ============================================================================
// Audited real-status / lifecycle stubs
// ============================================================================

#[no_mangle]
pub extern "C" fn cusparseCreate(handle: *mut *mut c_void) -> c_int {
    if handle.is_null() {
        return 3; // CUSPARSE_STATUS_INVALID_VALUE
    }
    unsafe {
        *handle = 0xC100usize as *mut c_void;
    }
    0
}

#[no_mangle]
pub extern "C" fn cusparseDestroy(handle: *mut c_void) -> c_int {
    if handle.is_null() {
        return 1;
    }
    0
}

#[no_mangle]
pub extern "C" fn cusparseSetStream(_handle: *mut c_void, _stream: *mut c_void) -> c_int {
    0
}

#[no_mangle]
pub extern "C" fn cusparseGetErrorString(status: c_int) -> *const c_char {
    if status == 0 {
        c"CUSPARSE_STATUS_SUCCESS".as_ptr() as *const c_char
    } else {
        c"CUSPARSE_STATUS_NOT_SUPPORTED".as_ptr() as *const c_char
    }
}

#[no_mangle]
pub extern "C" fn cusolverDnCreate(handle: *mut *mut c_void) -> c_int {
    if handle.is_null() {
        return 3;
    }
    unsafe {
        *handle = 0xC200usize as *mut c_void;
    }
    0
}

#[no_mangle]
pub extern "C" fn cusolverDnDestroy(handle: *mut c_void) -> c_int {
    if handle.is_null() {
        return 1;
    }
    0
}

#[no_mangle]
pub extern "C" fn cusolverDnSetStream(_handle: *mut c_void, _stream: *mut c_void) -> c_int {
    0
}

#[no_mangle]
pub extern "C" fn nvJitLinkVersion(major: *mut c_int, minor: *mut c_int) -> c_int {
    if major.is_null() || minor.is_null() {
        return 1;
    }
    unsafe {
        *major = 12;
        *minor = 8;
    }
    0
}

#[no_mangle]
pub extern "C" fn nvshmem_init() {}

#[no_mangle]
pub extern "C" fn nvshmem_info_get_version(major: *mut c_int, minor: *mut c_int) {
    if !major.is_null() {
        unsafe {
            *major = 3;
        }
    }
    if !minor.is_null() {
        unsafe {
            *minor = 2;
        }
    }
}

#[no_mangle]
pub extern "C" fn nvshmemid_init_status() -> c_int {
    0 // NVSHMEM_STATUS_NOT_INITIALIZED
}

#[no_mangle]
pub extern "C" fn cuptiGetResultString(_result: c_int, str_out: *mut *const c_char) -> c_int {
    if !str_out.is_null() {
        unsafe {
            *str_out = c"CUPTI_ERROR_NOT_SUPPORTED".as_ptr() as *const c_char;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn cuptiGetVersion(version: *mut u32) -> c_int {
    if !version.is_null() {
        unsafe {
            *version = 24;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn cuptiGetCallbackName(
    _domain: u32,
    _cbid: u32,
    name: *mut *const c_char,
) -> c_int {
    if !name.is_null() {
        unsafe {
            *name = c"CUPTI_CB_UNKNOWN".as_ptr();
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn nvtxRangePushA(_msg: *const c_char) -> c_int {
    0
}
#[no_mangle]
pub extern "C" fn nvtxRangePushEx(_attrib: *const c_void) -> c_int {
    0
}
#[no_mangle]
pub extern "C" fn nvtxRangePop() -> c_int {
    0
}
#[no_mangle]
pub extern "C" fn nvtxMarkA(_msg: *const c_char) {}
#[no_mangle]
pub extern "C" fn nvtxMarkEx(_attrib: *const c_void) {}
#[no_mangle]
pub extern "C" fn nvtxNameOsThreadA(_tid: u32, _name: *const c_char) {}
#[no_mangle]
pub extern "C" fn nvtxDomainCreateA(_name: *const c_char) -> *mut c_void {
    0xC300usize as *mut c_void
}
#[no_mangle]
pub extern "C" fn nvtxDomainDestroy(_domain: *mut c_void) {}
#[no_mangle]
pub extern "C" fn nvtxDomainRangePushEx(_domain: *mut c_void, _attrib: *const c_void) -> c_int {
    0
}
#[no_mangle]
pub extern "C" fn nvtxDomainRangePop(_domain: *mut c_void) -> c_int {
    0
}
#[no_mangle]
pub extern "C" fn nvtxDomainMarkEx(_domain: *mut c_void, _attrib: *const c_void) {}
#[no_mangle]
pub extern "C" fn nvtxDomainRegisterStringA(
    _domain: *mut c_void,
    _str: *const c_char,
) -> *mut c_void {
    core::ptr::null_mut()
}

macro_rules! compat_status_stubs {
    ($ret:expr; $($name:ident),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name() -> c_int {
                $ret
            }
        )*
    };
}

// CUSPARSE_STATUS_NOT_SUPPORTED = 6
compat_status_stubs!(
    6;
    cusparseCbsrmm,
    cusparseCbsrmv,
    cusparseCbsrsm2_analysis,
    cusparseCbsrsm2_bufferSize,
    cusparseCbsrsm2_solve,
    cusparseCbsrsv2_analysis,
    cusparseCbsrsv2_bufferSize,
    cusparseCbsrsv2_solve,
    cusparseCcsrgeam2,
    cusparseCcsrgeam2_bufferSizeExt,
    cusparseCreateBsrsm2Info,
    cusparseCreateBsrsv2Info,
    cusparseCreateCoo,
    cusparseCreateCsr,
    cusparseCreateDnMat,
    cusparseCreateDnVec,
    cusparseCreateIdentityPermutation,
    cusparseCreateMatDescr,
    cusparseCsrSetPointers,
    cusparseCsrSetStridedBatch,
    cusparseDbsrmm,
    cusparseDbsrmv,
    cusparseDbsrsm2_analysis,
    cusparseDbsrsm2_bufferSize,
    cusparseDbsrsm2_solve,
    cusparseDbsrsv2_analysis,
    cusparseDbsrsv2_bufferSize,
    cusparseDbsrsv2_solve,
    cusparseDcsrgeam2,
    cusparseDcsrgeam2_bufferSizeExt,
    cusparseDestroyBsrsm2Info,
    cusparseDestroyBsrsv2Info,
    cusparseDestroyDnMat,
    cusparseDestroyDnVec,
    cusparseDestroyMatDescr,
    cusparseDestroySpMat,
    cusparseDnMatSetStridedBatch,
    cusparseSDDMM,
    cusparseSDDMM_bufferSize,
    cusparseSDDMM_preprocess,
    cusparseSbsrmm,
    cusparseSbsrmv,
    cusparseSbsrsm2_analysis,
    cusparseSbsrsm2_bufferSize,
    cusparseSbsrsm2_solve,
    cusparseSbsrsv2_analysis,
    cusparseSbsrsv2_bufferSize,
    cusparseSbsrsv2_solve,
    cusparseScsrgeam2,
    cusparseScsrgeam2_bufferSizeExt,
    cusparseSetMatDiagType,
    cusparseSetMatFillMode,
    cusparseSetMatIndexBase,
    cusparseSetMatType,
    cusparseSetPointerMode,
    cusparseSpGEMM_compute,
    cusparseSpGEMM_copy,
    cusparseSpGEMM_createDescr,
    cusparseSpGEMM_destroyDescr,
    cusparseSpGEMM_workEstimation,
    cusparseSpMM,
    cusparseSpMM_bufferSize,
    cusparseSpMV,
    cusparseSpMV_bufferSize,
    cusparseSpMatGetSize,
    cusparseSpMatSetAttribute,
    cusparseSpSM_analysis,
    cusparseSpSM_bufferSize,
    cusparseSpSM_createDescr,
    cusparseSpSM_destroyDescr,
    cusparseSpSM_solve,
    cusparseSpSV_analysis,
    cusparseSpSV_bufferSize,
    cusparseSpSV_createDescr,
    cusparseSpSV_destroyDescr,
    cusparseSpSV_solve,
    cusparseXbsrsm2_zeroPivot,
    cusparseXbsrsv2_zeroPivot,
    cusparseXcoo2csr,
    cusparseXcoosortByRow,
    cusparseXcoosort_bufferSizeExt,
    cusparseXcsrgeam2Nnz,
    cusparseXcsrsort,
    cusparseXcsrsort_bufferSizeExt,
    cusparseZbsrmm,
    cusparseZbsrmv,
    cusparseZbsrsm2_analysis,
    cusparseZbsrsm2_bufferSize,
    cusparseZbsrsm2_solve,
    cusparseZbsrsv2_analysis,
    cusparseZbsrsv2_bufferSize,
    cusparseZbsrsv2_solve,
    cusparseZcsrgeam2,
    cusparseZcsrgeam2_bufferSizeExt,
    cusparseLtDenseDescriptorInit,
    cusparseLtInit,
    cusparseLtMatDescriptorDestroy,
    cusparseLtMatmul,
    cusparseLtMatmulAlgGetAttribute,
    cusparseLtMatmulAlgSelectionInit,
    cusparseLtMatmulAlgSetAttribute,
    cusparseLtMatmulDescSetAttribute,
    cusparseLtMatmulDescriptorInit,
    cusparseLtMatmulGetWorkspace,
    cusparseLtMatmulPlanDestroy,
    cusparseLtMatmulPlanInit,
    cusparseLtMatmulSearch,
    cusparseLtSpMMACompress2,
    cusparseLtSpMMACompressedSize2,
    cusparseLtStructuredDescriptorInit,
);

// CUSOLVER_STATUS_NOT_SUPPORTED = 9
compat_status_stubs!(
    9;
    cusolverDnCgeqrf,
    cusolverDnCgeqrf_bufferSize,
    cusolverDnCgesvd,
    cusolverDnCgesvd_bufferSize,
    cusolverDnCgesvdaStridedBatched,
    cusolverDnCgesvdaStridedBatched_bufferSize,
    cusolverDnCgesvdj,
    cusolverDnCgesvdjBatched,
    cusolverDnCgesvdjBatched_bufferSize,
    cusolverDnCgesvdj_bufferSize,
    cusolverDnCgetrf,
    cusolverDnCgetrf_bufferSize,
    cusolverDnCgetrs,
    cusolverDnCheevd,
    cusolverDnCheevd_bufferSize,
    cusolverDnCheevj,
    cusolverDnCheevjBatched,
    cusolverDnCheevjBatched_bufferSize,
    cusolverDnCheevj_bufferSize,
    cusolverDnCpotrf,
    cusolverDnCpotrfBatched,
    cusolverDnCpotrf_bufferSize,
    cusolverDnCpotrs,
    cusolverDnCpotrsBatched,
    cusolverDnCreateGesvdjInfo,
    cusolverDnCreateParams,
    cusolverDnCreateSyevjInfo,
    cusolverDnCsytrf,
    cusolverDnCsytrf_bufferSize,
    cusolverDnCungqr,
    cusolverDnCungqr_bufferSize,
    cusolverDnCunmqr,
    cusolverDnCunmqr_bufferSize,
    cusolverDnDestroyGesvdjInfo,
    cusolverDnDestroyParams,
    cusolverDnDestroySyevjInfo,
    cusolverDnDgeqrf,
    cusolverDnDgeqrf_bufferSize,
    cusolverDnDgesvd,
    cusolverDnDgesvd_bufferSize,
    cusolverDnDgesvdaStridedBatched,
    cusolverDnDgesvdaStridedBatched_bufferSize,
    cusolverDnDgesvdj,
    cusolverDnDgesvdjBatched,
    cusolverDnDgesvdjBatched_bufferSize,
    cusolverDnDgesvdj_bufferSize,
    cusolverDnDgetrf,
    cusolverDnDgetrf_bufferSize,
    cusolverDnDgetrs,
    cusolverDnDorgqr,
    cusolverDnDorgqr_bufferSize,
    cusolverDnDormqr,
    cusolverDnDormqr_bufferSize,
    cusolverDnDpotrf,
    cusolverDnDpotrfBatched,
    cusolverDnDpotrf_bufferSize,
    cusolverDnDpotrs,
    cusolverDnDpotrsBatched,
    cusolverDnDsyevd,
    cusolverDnDsyevd_bufferSize,
    cusolverDnDsyevj,
    cusolverDnDsyevjBatched,
    cusolverDnDsyevjBatched_bufferSize,
    cusolverDnDsyevj_bufferSize,
    cusolverDnDsytrf,
    cusolverDnDsytrf_bufferSize,
    cusolverDnSgeqrf,
    cusolverDnSgeqrf_bufferSize,
    cusolverDnSgesvd,
    cusolverDnSgesvd_bufferSize,
    cusolverDnSgesvdaStridedBatched,
    cusolverDnSgesvdaStridedBatched_bufferSize,
    cusolverDnSgesvdj,
    cusolverDnSgesvdjBatched,
    cusolverDnSgesvdjBatched_bufferSize,
    cusolverDnSgesvdj_bufferSize,
    cusolverDnSgetrf,
    cusolverDnSgetrf_bufferSize,
    cusolverDnSgetrs,
    cusolverDnSorgqr,
    cusolverDnSorgqr_bufferSize,
    cusolverDnSormqr,
    cusolverDnSormqr_bufferSize,
    cusolverDnSpotrf,
    cusolverDnSpotrfBatched,
    cusolverDnSpotrf_bufferSize,
    cusolverDnSpotrs,
    cusolverDnSpotrsBatched,
    cusolverDnSsyevd,
    cusolverDnSsyevd_bufferSize,
    cusolverDnSsyevj,
    cusolverDnSsyevjBatched,
    cusolverDnSsyevjBatched_bufferSize,
    cusolverDnSsyevj_bufferSize,
    cusolverDnSsytrf,
    cusolverDnSsytrf_bufferSize,
    cusolverDnXgeev,
    cusolverDnXgeev_bufferSize,
    cusolverDnXgeqrf,
    cusolverDnXgeqrf_bufferSize,
    cusolverDnXgesvdjSetMaxSweeps,
    cusolverDnXgesvdjSetSortEig,
    cusolverDnXgesvdjSetTolerance,
    cusolverDnXpotrf,
    cusolverDnXpotrf_bufferSize,
    cusolverDnXpotrs,
    cusolverDnXsyevBatched,
    cusolverDnXsyevBatched_bufferSize,
    cusolverDnXsyevd,
    cusolverDnXsyevd_bufferSize,
    cusolverDnXsytrs,
    cusolverDnXsytrs_bufferSize,
    cusolverDnZgeqrf,
    cusolverDnZgeqrf_bufferSize,
    cusolverDnZgesvd,
    cusolverDnZgesvd_bufferSize,
    cusolverDnZgesvdaStridedBatched,
    cusolverDnZgesvdaStridedBatched_bufferSize,
    cusolverDnZgesvdj,
    cusolverDnZgesvdjBatched,
    cusolverDnZgesvdjBatched_bufferSize,
    cusolverDnZgesvdj_bufferSize,
    cusolverDnZgetrf,
    cusolverDnZgetrf_bufferSize,
    cusolverDnZgetrs,
    cusolverDnZheevd,
    cusolverDnZheevd_bufferSize,
    cusolverDnZheevj,
    cusolverDnZheevjBatched,
    cusolverDnZheevjBatched_bufferSize,
    cusolverDnZheevj_bufferSize,
    cusolverDnZpotrf,
    cusolverDnZpotrfBatched,
    cusolverDnZpotrf_bufferSize,
    cusolverDnZpotrs,
    cusolverDnZpotrsBatched,
    cusolverDnZsytrf,
    cusolverDnZsytrf_bufferSize,
    cusolverDnZungqr,
    cusolverDnZungqr_bufferSize,
    cusolverDnZunmqr,
    cusolverDnZunmqr_bufferSize,
);

// CUFFT_NOT_SUPPORTED = 9
compat_status_stubs!(
    9;
    cufftCreate,
    cufftDestroy,
    cufftSetAutoAllocation,
    cufftSetStream,
    cufftSetWorkArea,
    cufftXtExec,
    cufftXtMakePlanMany,
);

// CUPTI_ERROR_NOT_SUPPORTED = 16
compat_status_stubs!(
    16;
    cuptiActivityDisable,
    cuptiActivityEnable,
    cuptiActivityEnableCudaEventDeviceTimestamps,
    cuptiActivityEnableDriverApi,
    cuptiActivityEnableRuntimeApi,
    cuptiActivityFlushAll,
    cuptiActivityGetNextRecord,
    cuptiActivityGetNumDroppedRecords,
    cuptiActivityPopExternalCorrelationId,
    cuptiActivityPushExternalCorrelationId,
    cuptiActivityRegisterCallbacks,
    cuptiActivityRegisterTimestampCallback,
    cuptiActivitySetAttribute,
    cuptiEnableCallback,
    cuptiEnableDomain,
    cuptiFinalize,
    cuptiSubscribe,
    cuptiUnsubscribe,
);

// nvJitLink, cuFile, & NVSHMEM ELF closure
compat_status_stubs!(
    7; // NVJITLINK_ERROR_UNSUPPORTED_OPERATION / non-zero clean status
    nvJitLinkCreate,
    nvJitLinkDestroy,
    nvJitLinkAddData,
    nvJitLinkAddFile,
    nvJitLinkComplete,
    nvJitLinkGetLinkedCubinSize,
    nvJitLinkGetLinkedCubin,
    nvJitLinkGetLinkedPtxSize,
    nvJitLinkGetLinkedPtx,
    nvJitLinkGetErrorLogSize,
    nvJitLinkGetErrorLog,
    nvJitLinkGetInfoLogSize,
    nvJitLinkGetInfoLog,
    cuFileBufDeregister,
    cuFileBufRegister,
    cuFileHandleDeregister,
    cuFileHandleRegister,
    cuFileRead,
    cuFileWrite,
    nvshmem_barrier_all,
    nvshmem_free,
    nvshmem_malloc,
    nvshmem_ptr,
    nvshmem_selected_device_transport,
    nvshmem_team_n_pes,
    nvshmem_team_split_strided,
    nvshmemid_hostlib_finalize,
    nvshmemid_hostlib_init_attr,
    nvshmemx_alltoallmem_on_stream,
    nvshmemx_broadcastmem_on_stream,
    nvshmemx_cumodule_init,
    nvshmemx_get_uniqueid,
    nvshmemx_getmem_on_stream,
    nvshmemx_mc_ptr,
    nvshmemx_putmem_on_stream,
    nvshmemx_putmem_signal_on_stream,
    nvshmemx_set_attr_uniqueid_args,
    nvshmemx_signal_wait_until_on_stream,
);
