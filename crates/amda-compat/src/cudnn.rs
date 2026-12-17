//! Clean-room `libcudnn.so.9` SDPA / descriptor subset covering all audited symbols.

use core::ffi::{c_char, c_int, c_void};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub const CUDNN_STATUS_SUCCESS: c_int = 0;
pub const CUDNN_STATUS_NOT_INITIALIZED: c_int = 1;
pub const CUDNN_STATUS_ALLOC_FAILED: c_int = 2;
pub const CUDNN_STATUS_BAD_PARAM: c_int = 3;
pub const CUDNN_STATUS_NOT_SUPPORTED: c_int = 9;

static NEXT_DESC: AtomicUsize = AtomicUsize::new(0xB100);
static DESCRIPTORS: OnceLock<Mutex<HashMap<usize, c_int>>> = OnceLock::new();

#[derive(Clone, Copy)]
struct HandleStream(*mut c_void);
unsafe impl Send for HandleStream {}

static HANDLE_STREAMS: OnceLock<Mutex<HashMap<usize, HandleStream>>> = OnceLock::new();

fn handles() -> &'static Mutex<HashMap<usize, HandleStream>> {
    HANDLE_STREAMS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn descriptors() -> &'static Mutex<HashMap<usize, c_int>> {
    DESCRIPTORS.get_or_init(|| Mutex::new(HashMap::new()))
}

#[no_mangle]
pub extern "C" fn cudnnGetVersion() -> usize {
    90_500
}

#[no_mangle]
pub extern "C" fn cudnnGetCudartVersion() -> usize {
    12_080
}

#[no_mangle]
pub extern "C" fn cudnnGetProperty(type_: c_int, value: *mut c_int) -> c_int {
    if value.is_null() {
        return CUDNN_STATUS_BAD_PARAM;
    }
    let v = match type_ {
        0 => 9, // MAJOR_VERSION
        1 => 5, // MINOR_VERSION
        2 => 0, // PATCH_LEVEL
        _ => return CUDNN_STATUS_BAD_PARAM,
    };
    unsafe {
        *value = v;
    }
    CUDNN_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cudnnGetErrorString(status: c_int) -> *const c_char {
    let msg: &'static [u8] = match status {
        CUDNN_STATUS_SUCCESS => b"CUDNN_STATUS_SUCCESS\0",
        CUDNN_STATUS_NOT_INITIALIZED => b"CUDNN_STATUS_NOT_INITIALIZED\0",
        CUDNN_STATUS_ALLOC_FAILED => b"CUDNN_STATUS_ALLOC_FAILED\0",
        CUDNN_STATUS_BAD_PARAM => b"CUDNN_STATUS_BAD_PARAM\0",
        CUDNN_STATUS_NOT_SUPPORTED => b"CUDNN_STATUS_NOT_SUPPORTED\0",
        _ => b"CUDNN_STATUS_INTERNAL_ERROR\0",
    };
    msg.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn cudnnGetLastErrorString(message: *mut c_char, max_size: usize) {
    if message.is_null() || max_size == 0 {
        return;
    }
    let s = b"AMDA clean-room cuDNN SDPA shim\0";
    let n = s.len().min(max_size);
    unsafe {
        core::ptr::copy_nonoverlapping(s.as_ptr(), message as *mut u8, n);
        *message.add(n - 1) = 0;
    }
}

#[no_mangle]
pub extern "C" fn cudnnCreate(handle: *mut *mut c_void) -> c_int {
    if handle.is_null() {
        return CUDNN_STATUS_BAD_PARAM;
    }
    let id = NEXT_DESC.fetch_add(1, Ordering::Relaxed);
    handles()
        .lock()
        .expect("cudnn handle lock")
        .insert(id, HandleStream(core::ptr::null_mut()));
    unsafe {
        *handle = id as *mut c_void;
    }
    CUDNN_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cudnnDestroy(handle: *mut c_void) -> c_int {
    if handle.is_null() {
        return CUDNN_STATUS_NOT_INITIALIZED;
    }
    if handles()
        .lock()
        .expect("cudnn handle lock")
        .remove(&(handle as usize))
        .is_none()
    {
        return CUDNN_STATUS_BAD_PARAM;
    }
    CUDNN_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cudnnSetStream(handle: *mut c_void, streamId: *mut c_void) -> c_int {
    let mut map = handles().lock().expect("cudnn handle lock");
    let Some(slot) = map.get_mut(&(handle as usize)) else {
        return CUDNN_STATUS_NOT_INITIALIZED;
    };
    *slot = HandleStream(streamId);
    CUDNN_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cudnnGetStream(handle: *mut c_void, streamId: *mut *mut c_void) -> c_int {
    if streamId.is_null() {
        return CUDNN_STATUS_BAD_PARAM;
    }
    let map = handles().lock().expect("cudnn handle lock");
    let Some(slot) = map.get(&(handle as usize)) else {
        return CUDNN_STATUS_NOT_INITIALIZED;
    };
    unsafe {
        *streamId = slot.0;
    }
    CUDNN_STATUS_SUCCESS
}

fn create_desc(out: *mut *mut c_void, tag: c_int) -> c_int {
    if out.is_null() {
        return CUDNN_STATUS_BAD_PARAM;
    }
    let id = NEXT_DESC.fetch_add(1, Ordering::Relaxed);
    descriptors().lock().expect("cudnn desc lock").insert(id, tag);
    unsafe {
        *out = id as *mut c_void;
    }
    CUDNN_STATUS_SUCCESS
}

fn destroy_desc(desc: *mut c_void) -> c_int {
    if desc.is_null() {
        return CUDNN_STATUS_BAD_PARAM;
    }
    descriptors()
        .lock()
        .expect("cudnn desc lock")
        .remove(&(desc as usize));
    CUDNN_STATUS_SUCCESS
}

#[no_mangle]
pub extern "C" fn cudnnBackendCreateDescriptor(
    descriptorType: c_int,
    descriptor: *mut *mut c_void,
) -> c_int {
    create_desc(descriptor, descriptorType)
}

#[no_mangle]
pub extern "C" fn cudnnBackendDestroyDescriptor(descriptor: *mut c_void) -> c_int {
    destroy_desc(descriptor)
}

#[no_mangle]
pub extern "C" fn cudnnBackendSetAttribute(
    _descriptor: *mut c_void,
    _attributeName: c_int,
    _attributeType: c_int,
    _elementCount: i64,
    _arrayOfElements: *const c_void,
) -> c_int {
    CUDNN_STATUS_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cudnnBackendGetAttribute(
    _descriptor: *mut c_void,
    _attributeName: c_int,
    _attributeType: c_int,
    _requestedElementCount: i64,
    _elementCount: *mut i64,
    _arrayOfElements: *mut c_void,
) -> c_int {
    CUDNN_STATUS_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cudnnBackendFinalize(_descriptor: *mut c_void) -> c_int {
    CUDNN_STATUS_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cudnnBackendExecute(
    _handle: *mut c_void,
    _executionPlan: *mut c_void,
    _variantPack: *mut c_void,
) -> c_int {
    CUDNN_STATUS_NOT_SUPPORTED
}

#[no_mangle]
pub extern "C" fn cudnnCreateActivationDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 1)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyActivationDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateCTCLossDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 2)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyCTCLossDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateConvolutionDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 3)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyConvolutionDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateDropoutDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 4)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyDropoutDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateFilterDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 5)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyFilterDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreatePoolingDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 6)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyPoolingDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateRNNDataDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 7)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyRNNDataDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateRNNDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 8)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyRNNDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateSpatialTransformerDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 9)
}
#[no_mangle]
pub extern "C" fn cudnnDestroySpatialTransformerDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}
#[no_mangle]
pub extern "C" fn cudnnCreateTensorDescriptor(d: *mut *mut c_void) -> c_int {
    create_desc(d, 10)
}
#[no_mangle]
pub extern "C" fn cudnnDestroyTensorDescriptor(d: *mut c_void) -> c_int {
    destroy_desc(d)
}

macro_rules! cudnn_not_supported {
    ($($name:ident),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name() -> c_int {
                CUDNN_STATUS_NOT_SUPPORTED
            }
        )*
    };
}

cudnn_not_supported!(
    cudnnBatchNormalizationBackwardEx,
    cudnnBatchNormalizationForwardInference,
    cudnnBatchNormalizationForwardTrainingEx,
    cudnnCTCLoss,
    cudnnCTCLoss_v8,
    cudnnConvolutionBackwardData,
    cudnnConvolutionBackwardFilter,
    cudnnConvolutionBiasActivationForward,
    cudnnConvolutionForward,
    cudnnDropoutGetStatesSize,
    cudnnFindConvolutionBackwardDataAlgorithmEx,
    cudnnFindConvolutionBackwardFilterAlgorithmEx,
    cudnnFindConvolutionForwardAlgorithmEx,
    cudnnGetBatchNormalizationBackwardExWorkspaceSize,
    cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize,
    cudnnGetBatchNormalizationTrainingExReserveSpaceSize,
    cudnnGetCTCLossWorkspaceSize,
    cudnnGetCTCLossWorkspaceSize_v8,
    cudnnGetConvolutionBackwardDataAlgorithm_v7,
    cudnnGetConvolutionBackwardDataWorkspaceSize,
    cudnnGetConvolutionBackwardFilterAlgorithm_v7,
    cudnnGetConvolutionBackwardFilterWorkspaceSize,
    cudnnGetConvolutionForwardAlgorithm_v7,
    cudnnGetConvolutionForwardWorkspaceSize,
    cudnnGetFilterNdDescriptor,
    cudnnGetRNNTempSpaceSizes,
    cudnnGetRNNWeightParams,
    cudnnGetRNNWeightSpaceSize,
    cudnnGetTensorNdDescriptor,
    cudnnPoolingForward,
    cudnnRNNBackwardData_v8,
    cudnnRNNBackwardWeights_v8,
    cudnnRNNForward,
    cudnnRestoreDropoutDescriptor,
    cudnnSetActivationDescriptor,
    cudnnSetCTCLossDescriptorEx,
    cudnnSetCTCLossDescriptor_v9,
    cudnnSetConvolutionGroupCount,
    cudnnSetConvolutionMathType,
    cudnnSetConvolutionNdDescriptor,
    cudnnSetDropoutDescriptor,
    cudnnSetFilterNdDescriptor,
    cudnnSetPooling2dDescriptor,
    cudnnSetRNNDataDescriptor,
    cudnnSetRNNDescriptor_v8,
    cudnnSetSpatialTransformerNdDescriptor,
    cudnnSetTensorNdDescriptor,
    cudnnSpatialTfGridGeneratorBackward,
    cudnnSpatialTfGridGeneratorForward,
    cudnnSpatialTfSamplerBackward,
    cudnnSpatialTfSamplerForward,
);
