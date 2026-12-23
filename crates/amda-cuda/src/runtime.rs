//! CUDA Runtime API (`cuda*`) C ABI exports layered over AMDA contexts.
//!
//! Includes NVIDIA `nvcc` host-runtime registration entrypoints (`__cudaRegisterFatBinary`,
//! `__cudaRegisterFunction`, `__cudaPushCallConfiguration`, `cudaLaunchKernel`, etc.).

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use crate::driver::{
    cuDeviceGetAttribute, cuDeviceGetCount, cuDriverGetVersion, cuEventCreate, cuEventDestroy_v2,
    cuEventElapsedTime, cuEventQuery, cuEventRecord, cuEventSynchronize, cuGetProcAddress_v2,
    cuGraphCreate, cuGraphDestroy, cuGraphExecDestroy, cuGraphExecUpdate_v2,
    cuGraphInstantiateWithFlags, cuGraphLaunch, cuInit, cuIpcCloseMemHandle,
    cuIpcGetEventHandle, cuIpcGetMemHandle, cuIpcOpenEventHandle, cuIpcOpenMemHandle,
    cuLaunchKernel, cuMemAllocAsync, cuMemAllocManaged, cuMemAlloc_v2, cuMemFreeAsync, cuMemFree_v2,
    cuMemGetInfo_v2, cuMemcpyDtoDAsync_v2, cuMemcpyDtoD_v2, cuMemcpyDtoHAsync_v2, cuMemcpyDtoH_v2,
    cuMemcpyHtoDAsync_v2, cuMemcpyHtoD_v2, cuMemcpyHtoHAsync_internal, cuMemsetD8Async,
    cuModuleGetFunction, cuModuleUnload, cuStreamBeginCapture_v2, cuStreamCreate,
    cuStreamCreateWithPriority, cuStreamDestroy_v2, cuStreamEndCapture, cuStreamIsCapturing,
    cuStreamQuery, cuStreamSynchronize, cuStreamWaitEvent, cuda_warp_size,
    device_get_mem_pool_internal, device_set_mem_pool_internal, driver_func_info, FunctionInfo,
    ensure_initialized_and_context,
    get_device_cache_config_for, get_device_info, get_device_limit_for,
    get_or_init_runtime, graph_add_barrier_node_internal, graph_add_memcpy_node_internal,
    graph_add_memset_node_internal, graph_get_nodes_internal, graph_node_count_for_dot,
    graph_node_get_dependencies_internal, graph_node_get_type_internal, invalidate_device_captures,
    is_device_ptr, isa_hw_metrics, load_module_from_slice, map_runtime_err,
    mem_pool_create_internal, mem_pool_destroy_internal, mem_pool_get_attr_internal,
    mem_pool_get_or_init_default, mem_pool_set_attr_internal,
    read_module_image_bytes, reset_device_contexts, set_device_cache_config_for,
    set_device_limit_for, stream_capture_info_internal, stream_get_priority_internal, validate_stream,
};
use crate::types::{
    cudaOccupancyDisableCachingOverride, CUdeviceptr, CUevent, CUfunction, CUgraph, CUgraphExec,
    CUgraphExecUpdateResult, CUgraphExecUpdateResultInfo, CUgraphNode, CUmemoryPool, CUmodule,
    CUresult, CUstream, CUstreamCaptureMode, CUstreamCaptureStatus, CudaDeviceProp,
    CudaDeviceProp13, CudaErrorT, CudaEventT, CudaFuncAttribute, CudaFuncAttributes, CudaFuncCache,
    CudaGraphExecT, CudaGraphExecUpdateResult, CudaGraphExecUpdateResultInfo, CudaGraphNodeT,
    CudaGraphNodeType, CudaGraphT, CudaIpcEventHandleT, CudaIpcMemHandleT, CudaLaunchConfigT,
    CudaLimit, CudaMemPoolProps, CudaMemPoolT, CudaMemcpy3DParms, CudaMemcpyKind, CudaMemoryType,
    CudaMemsetParams, CudaPointerAttributes, CudaStreamCaptureMode, CudaStreamCaptureStatus,
    CudaStreamT, Dim3, FatBinCWrapper,
};
use amda_compiler::fatbin::FATBIN_WRAPPER_MAGIC;
use amda_runtime::{trace_enabled, trace_log, Context};
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CString;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const PINNED_HOST_ALIGN: usize = 4096;
const CUDA_RUNTIME_VERSION: c_int = 13050;

pub(crate) struct PinnedHostEntry {
    pub req_size: usize,
    pub alloc_size: usize,
    pub mappings: Vec<(Weak<Context>, u64)>,
}

pub(crate) struct RegisteredHostEntry {
    pub size: usize,
    pub mappings: Vec<(Weak<Context>, u64)>,
}

pub(crate) struct ManagedAllocEntry {
    pub req_size: usize,
    pub host_alloc_size: usize,
    pub device_index: usize,
    pub ctx_weak: Weak<Context>,
}

static PINNED_HOST_ALLOCS: OnceLock<Mutex<HashMap<usize, PinnedHostEntry>>> = OnceLock::new();
static REGISTERED_HOST_RANGES: OnceLock<Mutex<HashMap<usize, RegisteredHostEntry>>> =
    OnceLock::new();
static MANAGED_DEVICE_RANGES: OnceLock<Mutex<HashMap<u64, ManagedAllocEntry>>> = OnceLock::new();
static DEVICE_FLAGS: OnceLock<Mutex<HashMap<usize, c_uint>>> = OnceLock::new();

fn pinned_host_allocs() -> &'static Mutex<HashMap<usize, PinnedHostEntry>> {
    PINNED_HOST_ALLOCS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn registered_host_ranges() -> &'static Mutex<HashMap<usize, RegisteredHostEntry>> {
    REGISTERED_HOST_RANGES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn managed_device_ranges() -> &'static Mutex<HashMap<u64, ManagedAllocEntry>> {
    MANAGED_DEVICE_RANGES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn device_flags_map() -> &'static Mutex<HashMap<usize, c_uint>> {
    DEVICE_FLAGS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Resolves an aliased `USERPTR` device pointer (`gpu_va != host_addr`) back to `(host_ptr, gpu_ptr)`.
pub(crate) fn resolve_pinned_host_attributes(
    ctx: Option<&Arc<Context>>,
    addr: usize,
) -> Option<(*mut c_void, *mut c_void)> {
    if addr == 0 {
        return None;
    }
    if let Some(lock) = PINNED_HOST_ALLOCS.get() {
        if let Ok(mut map) = lock.lock() {
            for (&base, entry) in map.iter_mut() {
                if addr >= base && addr < base.saturating_add(entry.req_size) {
                    let off = addr - base;
                    let gpu_base = find_or_map_userptr(ctx, base, entry.alloc_size, &mut entry.mappings)
                        .unwrap_or(base as u64);
                    return Some((addr as *mut c_void, (gpu_base + off as u64) as *mut c_void));
                }
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0 {
                        let u = addr as u64;
                        if u >= *gpu_base && u < gpu_base.saturating_add(entry.req_size as u64) {
                            let off = (u - *gpu_base) as usize;
                            return Some(((base + off) as *mut c_void, addr as *mut c_void));
                        }
                    }
                }
            }
        }
    }
    if let Some(lock) = REGISTERED_HOST_RANGES.get() {
        if let Ok(mut map) = lock.lock() {
            for (&base, entry) in map.iter_mut() {
                if addr >= base && addr < base.saturating_add(entry.size) {
                    let off = addr - base;
                    let gpu_base = find_or_map_userptr(ctx, base, entry.size, &mut entry.mappings)
                        .unwrap_or(base as u64);
                    return Some((addr as *mut c_void, (gpu_base + off as u64) as *mut c_void));
                }
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0 {
                        let u = addr as u64;
                        if u >= *gpu_base && u < gpu_base.saturating_add(entry.size as u64) {
                            let off = (u - *gpu_base) as usize;
                            return Some(((base + off) as *mut c_void, addr as *mut c_void));
                        }
                    }
                }
            }
        }
    }
    None
}

fn find_or_map_userptr(
    ctx: Option<&Arc<Context>>,
    host_base: usize,
    map_size: usize,
    mappings: &mut Vec<(Weak<Context>, u64)>,
) -> Option<u64> {
    mappings.retain(|(w, _)| w.strong_count() > 0);
    if let Some(c) = ctx {
        for (w, gpu_va) in mappings.iter() {
            if let Some(up) = w.upgrade() {
                if Arc::ptr_eq(&up, c) {
                    return Some(*gpu_va);
                }
            }
        }
        crate::driver::synchronize_all_contexts();
        if let Ok(gpu_va) = c.register_userptr(host_base as *mut u8, map_size) {
            mappings.push((Arc::downgrade(c), gpu_va));
            return Some(gpu_va);
        }
    } else if let Some((_, gpu_va)) = mappings.first() {
        return Some(*gpu_va);
    }
    None
}

pub(crate) fn lookup_managed_device_ptr(ptr: u64) -> Option<usize> {
    if ptr == 0 {
        return None;
    }
    let lock = MANAGED_DEVICE_RANGES.get()?;
    let map = lock.lock().ok()?;
    for (&base, entry) in &*map {
        if ptr >= base && ptr < base.saturating_add(entry.req_size as u64) {
            return Some(entry.device_index);
        }
    }
    None
}

fn is_managed_device_ptr(ptr: u64) -> bool {
    lookup_managed_device_ptr(ptr).is_some()
}

pub(crate) fn is_userptr_device_only_alias(ptr: u64) -> bool {
    if ptr == 0 {
        return false;
    }
    if let Some(lock) = PINNED_HOST_ALLOCS.get() {
        if let Ok(map) = lock.lock() {
            for (&base, entry) in &*map {
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0
                        && *gpu_base != base as u64
                        && ptr >= *gpu_base
                        && ptr < gpu_base.saturating_add(entry.req_size as u64)
                    {
                        return true;
                    }
                }
            }
        }
    }
    if let Some(lock) = REGISTERED_HOST_RANGES.get() {
        if let Ok(map) = lock.lock() {
            for (&base, entry) in &*map {
                for (w, gpu_base) in &entry.mappings {
                    if w.strong_count() > 0
                        && *gpu_base != base as u64
                        && ptr >= *gpu_base
                        && ptr < gpu_base.saturating_add(entry.size as u64)
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
unsafe fn alloc_isolated_pinned_pages(alloc_size: usize) -> Result<*mut u8, CUresult> {
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 2;
    const MAP_ANONYMOUS: c_int = 0x20;
    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
    }
    let ptr = unsafe {
        mmap(
            core::ptr::null_mut(),
            alloc_size,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr as isize == -1 || ptr.is_null() {
        Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY)
    } else {
        Ok(ptr.cast::<u8>())
    }
}

#[cfg(not(target_os = "linux"))]
unsafe fn alloc_isolated_pinned_pages(alloc_size: usize) -> Result<*mut u8, CUresult> {
    let layout = Layout::from_size_align(alloc_size, PINNED_HOST_ALIGN)
        .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY)
    } else {
        Ok(ptr)
    }
}

unsafe fn free_isolated_pinned_pages(ptr: *mut u8, alloc_size: usize) -> Result<(), CUresult> {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn munmap(addr: *mut c_void, length: usize) -> c_int;
        }
        unsafe {
            let _ = munmap(ptr.cast::<c_void>(), alloc_size);
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let layout = Layout::from_size_align(alloc_size, PINNED_HOST_ALIGN)
            .map_err(|_| CUresult::CUDA_ERROR_INVALID_VALUE)?;
        unsafe {
            dealloc(ptr, layout);
        }
        Ok(())
    }
}

pub(crate) fn host_alloc_zero_copy(
    ctx: Option<&Arc<Context>>,
    size: usize,
    flags: c_uint,
) -> Result<*mut c_void, CUresult> {
    if (flags & !0x07) != 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let req_bytes = size.max(1);
    let alloc_size = req_bytes
        .checked_add(PINNED_HOST_ALIGN - 1)
        .map(|n| n & !(PINNED_HOST_ALIGN - 1))
        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let ptr = unsafe { alloc_isolated_pinned_pages(alloc_size) }?;
    let mut mappings = Vec::new();
    if (flags & 0x02) != 0 {
        if let Some(c) = ctx {
            crate::driver::synchronize_all_contexts();
            if let Ok(gpu_va) = c.register_userptr(ptr, alloc_size) {
                mappings.push((Arc::downgrade(c), gpu_va));
            }
        }
    }
    pinned_host_allocs()
        .lock()
        .expect("pinned host alloc lock")
        .insert(
            ptr as usize,
            PinnedHostEntry {
                req_size: req_bytes,
                alloc_size,
                mappings,
            },
        );
    Ok(ptr as *mut c_void)
}

pub(crate) fn host_free_zero_copy(ptr: *mut c_void) -> Result<(), CUresult> {
    let addr = ptr as usize;
    let entry = pinned_host_allocs()
        .lock()
        .expect("pinned host alloc lock")
        .remove(&addr)
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if !entry.mappings.is_empty() {
        crate::driver::synchronize_all_contexts();
        for (w, gpu_va) in entry.mappings {
            if let Some(c) = w.upgrade() {
                let _ = c.unregister_userptr(gpu_va);
            }
        }
    }
    unsafe { free_isolated_pinned_pages(ptr.cast::<u8>(), entry.alloc_size) }?;
    Ok(())
}

pub(crate) fn host_register_zero_copy(
    ctx: &Arc<Context>,
    ptr: *mut c_void,
    size: usize,
    flags: c_uint,
) -> Result<(), CUresult> {
    if ptr.is_null() || size == 0 || (flags & !0x0F) != 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let addr = ptr as usize;
    if addr.checked_add(size).is_none() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let prev = registered_host_ranges()
        .lock()
        .expect("registered host ranges lock")
        .remove(&addr);
    if let Some(old) = prev {
        if !old.mappings.is_empty() {
            crate::driver::synchronize_all_contexts();
            for (w, old_va) in old.mappings {
                if let Some(c) = w.upgrade() {
                    let _ = c.unregister_userptr(old_va);
                }
            }
        }
    }
    let mappings = if (flags & 0x02) != 0 {
        crate::driver::synchronize_all_contexts();
        let gpu_va = ctx
            .register_userptr(ptr as *mut u8, size)
            .map_err(map_runtime_err)?;
        vec![(Arc::downgrade(ctx), gpu_va)]
    } else {
        Vec::new()
    };
    registered_host_ranges()
        .lock()
        .expect("registered host ranges lock")
        .insert(addr, RegisteredHostEntry { size, mappings });
    Ok(())
}

pub(crate) fn host_unregister_zero_copy(ptr: *mut c_void) -> Result<(), CUresult> {
    if ptr.is_null() {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let entry = registered_host_ranges()
        .lock()
        .expect("registered host ranges lock")
        .remove(&(ptr as usize))
        .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
    if !entry.mappings.is_empty() {
        crate::driver::synchronize_all_contexts();
        for (w, gpu_va) in entry.mappings {
            if let Some(c) = w.upgrade() {
                let _ = c.unregister_userptr(gpu_va);
            }
        }
    }
    Ok(())
}

pub(crate) fn host_get_device_pointer_zero_copy(
    ctx: &Arc<Context>,
    p_host: *mut c_void,
    flags: c_uint,
) -> Result<CUdeviceptr, CUresult> {
    if p_host.is_null() || flags != 0 {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    let addr = p_host as usize;
    if let Some(lock) = PINNED_HOST_ALLOCS.get() {
        let mut map = lock.lock().expect("pinned host alloc lock");
        for (&base, entry) in map.iter_mut() {
            if addr >= base && addr < base.saturating_add(entry.req_size) {
                let off = addr - base;
                let gpu_base =
                    find_or_map_userptr(Some(ctx), base, entry.alloc_size, &mut entry.mappings)
                        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
                return Ok(gpu_base + off as u64);
            }
        }
    }
    if let Some(lock) = REGISTERED_HOST_RANGES.get() {
        let mut map = lock.lock().expect("registered host ranges lock");
        for (&base, entry) in map.iter_mut() {
            if addr >= base && addr < base.saturating_add(entry.size) {
                let off = addr - base;
                let gpu_base =
                    find_or_map_userptr(Some(ctx), base, entry.size, &mut entry.mappings)
                        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
                return Ok(gpu_base + off as u64);
            }
        }
    }
    if is_managed_device_ptr(addr as u64) {
        return Ok(addr as CUdeviceptr);
    }
    Err(CUresult::CUDA_ERROR_INVALID_VALUE)
}

pub(crate) fn alloc_managed_zero_copy(
    ctx: &Arc<Context>,
    size: usize,
    flags: c_uint,
) -> Result<CUdeviceptr, CUresult> {
    if size == 0 || (flags != 0 && flags != 1 && flags != 2) {
        return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
    }
    if ctx.device_info().backend_name == "kfd" {
        let dptr = ctx.alloc(size).map_err(map_runtime_err)?;
        if let Some(hptr) = ctx.vram_host_ptr(dptr, size) {
            if hptr as u64 == dptr {
                unsafe {
                    core::ptr::write_bytes(hptr, 0, size);
                }
                managed_device_ranges()
                    .lock()
                    .expect("managed device alloc lock")
                    .insert(
                        dptr,
                        ManagedAllocEntry {
                            req_size: size,
                            host_alloc_size: 0,
                            device_index: ctx.device_index(),
                            ctx_weak: Arc::downgrade(ctx),
                        },
                    );
                return Ok(dptr);
            }
        }
        let _ = ctx.free(dptr);
    }

    let alloc_size = size
        .checked_add(PINNED_HOST_ALIGN - 1)
        .map(|n| n & !(PINNED_HOST_ALIGN - 1))
        .ok_or(CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let layout = Layout::from_size_align(alloc_size, PINNED_HOST_ALIGN)
        .map_err(|_| CUresult::CUDA_ERROR_OUT_OF_MEMORY)?;
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
    }
    let gpu_va = match ctx.register_userptr(ptr, alloc_size) {
        Ok(va) => va,
        Err(e) => {
            unsafe {
                dealloc(ptr, layout);
            }
            return Err(map_runtime_err(e));
        }
    };
    managed_device_ranges()
        .lock()
        .expect("managed device alloc lock")
        .insert(
            gpu_va,
            ManagedAllocEntry {
                req_size: size,
                host_alloc_size: alloc_size,
                device_index: ctx.device_index(),
                ctx_weak: Arc::downgrade(ctx),
            },
        );
    Ok(gpu_va)
}

pub(crate) fn try_free_managed_zero_copy(
    ctx: &Context,
    dptr: CUdeviceptr,
) -> Option<Result<(), CUresult>> {
    let entry = managed_device_ranges()
        .lock()
        .expect("managed device alloc lock")
        .remove(&dptr)?;
    if entry.host_alloc_size > 0 {
        let host_ptr = if let Some(owner) = entry.ctx_weak.upgrade() {
            let h = owner.vram_host_ptr(dptr, 1).unwrap_or(dptr as *mut u8);
            let _ = owner.unregister_userptr(dptr);
            h
        } else {
            let h = ctx.vram_host_ptr(dptr, 1).unwrap_or(dptr as *mut u8);
            let _ = ctx.unregister_userptr(dptr);
            h
        };
        if let Ok(layout) = Layout::from_size_align(entry.host_alloc_size, PINNED_HOST_ALIGN) {
            unsafe {
                dealloc(host_ptr, layout);
            }
        }
        Some(Ok(()))
    } else {
        Some(ctx.free(dptr).map_err(map_runtime_err))
    }
}

#[derive(Default)]
struct FatbinRegistry {
    next_handle: usize,
    validated_attention: HashMap<(usize, bool), bool>,
    fatbins: HashMap<usize, Vec<u8>>,
    functions: HashMap<usize, (usize, String)>,
    vars: HashMap<usize, (usize, String, usize)>,
    var_device_ptrs: HashMap<(usize, usize), (u64, Weak<Context>)>,
    loaded_modules: HashMap<(usize, usize), usize>,
    cached_funcs: HashMap<(usize, usize, String), usize>,
}

impl FatbinRegistry {
    fn new() -> Self {
        Self {
            next_handle: 0x5001,
            ..Self::default()
        }
    }

    fn alloc_handle(&mut self) -> usize {
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(0x5001);
        id
    }
}

static FATBIN_REGISTRY: OnceLock<Mutex<FatbinRegistry>> = OnceLock::new();

fn fatbin_registry() -> &'static Mutex<FatbinRegistry> {
    FATBIN_REGISTRY.get_or_init(|| Mutex::new(FatbinRegistry::new()))
}

#[derive(Clone, Copy)]
struct CallConfig {
    grid_dim: Dim3,
    block_dim: Dim3,
    shared_mem: usize,
    stream: CudaStreamT,
}

thread_local! {
    static CURRENT_DEVICE: Cell<c_int> = const { Cell::new(0) };
    static LAST_ERROR: Cell<CudaErrorT> = const { Cell::new(CudaErrorT::CudaSuccess) };
    static CALL_CONFIG_STACK: RefCell<Vec<CallConfig>> = const { RefCell::new(Vec::new()) };
    static CAPTURE_MODE: Cell<CudaStreamCaptureMode> = const { Cell::new(CudaStreamCaptureMode::cudaStreamCaptureModeGlobal) };
}

fn current_device_tls() -> c_int {
    CURRENT_DEVICE.try_with(Cell::get).unwrap_or(0)
}

fn set_current_device_tls(dev: c_int) {
    let _ = CURRENT_DEVICE.try_with(|c| c.set(dev));
}

fn last_error_tls() -> CudaErrorT {
    LAST_ERROR.try_with(Cell::get).unwrap_or(CudaErrorT::CudaSuccess)
}

fn set_last_error_tls(err: CudaErrorT) {
    let _ = LAST_ERROR.try_with(|c| c.set(err));
}

fn map_cu_result(res: CUresult) -> CudaErrorT {
    match res {
        CUresult::CUDA_SUCCESS => CudaErrorT::CudaSuccess,
        CUresult::CUDA_ERROR_INVALID_VALUE => CudaErrorT::CudaErrorInvalidValue,
        CUresult::CUDA_ERROR_OUT_OF_MEMORY => CudaErrorT::CudaErrorMemoryAllocation,
        CUresult::CUDA_ERROR_NOT_INITIALIZED => CudaErrorT::CudaErrorInitializationError,
        CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => CudaErrorT::CudaErrorNoKernelImageForDevice,
        CUresult::CUDA_ERROR_INVALID_IMAGE => CudaErrorT::CudaErrorInvalidKernelImage,
        CUresult::CUDA_ERROR_INVALID_HANDLE => CudaErrorT::CudaErrorInvalidResourceHandle,
        CUresult::CUDA_ERROR_NOT_READY => CudaErrorT::CudaErrorNotReady,
        CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
            CudaErrorT::CudaErrorPeerAccessAlreadyEnabled
        }
        CUresult::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => CudaErrorT::CudaErrorPeerAccessNotEnabled,
        CUresult::CUDA_ERROR_LAUNCH_FAILED => CudaErrorT::CudaErrorLaunchFailure,
        CUresult::CUDA_ERROR_NOT_SUPPORTED => CudaErrorT::CudaErrorNotSupported,
        CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED => {
            CudaErrorT::CudaErrorStreamCaptureUnsupported
        }
        CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED => {
            CudaErrorT::CudaErrorStreamCaptureInvalidated
        }
        _ => CudaErrorT::CudaErrorUnknown,
    }
}

fn rt_try<F>(f: F) -> CudaErrorT
where
    F: FnOnce() -> CudaErrorT,
{
    let res = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(err) => err,
        Err(_) => CudaErrorT::CudaErrorUnknown,
    };
    if res != CudaErrorT::CudaSuccess {
        set_last_error_tls(res);
    }
    res
}

fn ensure_runtime_ctx_arc() -> Result<Arc<Context>, CudaErrorT> {
    let dev = current_device_tls();
    if dev < 0 {
        return Err(CudaErrorT::CudaErrorInvalidDevice);
    }
    ensure_initialized_and_context(dev as usize).map_err(map_cu_result)
}

fn ensure_runtime_ctx() -> Result<(), CudaErrorT> {
    ensure_runtime_ctx_arc().map(|_| ())
}

fn infer_memcpy_kind(dst: *const c_void, src: *const c_void, kind: CudaMemcpyKind) -> CudaMemcpyKind {
    match kind {
        CudaMemcpyKind::Default => {
            let dst_dev =
                is_device_ptr(dst as u64).is_some() || is_userptr_device_only_alias(dst as u64);
            let src_dev =
                is_device_ptr(src as u64).is_some() || is_userptr_device_only_alias(src as u64);
            match (dst_dev, src_dev) {
                (true, true) => CudaMemcpyKind::DeviceToDevice,
                (true, false) => CudaMemcpyKind::HostToDevice,
                (false, true) => CudaMemcpyKind::DeviceToHost,
                (false, false) => CudaMemcpyKind::HostToHost,
            }
        }
        other => other,
    }
}

fn memcpy_impl_with_stream(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if dst.is_null() || src.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let resolved = infer_memcpy_kind(dst as *const c_void, src, kind);
    match resolved {
        CudaMemcpyKind::HostToHost => match stream {
            Some(s) => map_cu_result(cuMemcpyHtoHAsync_internal(dst, src, count, s as CUstream)),
            None => {
                if count > isize::MAX as usize {
                    return CudaErrorT::CudaErrorInvalidValue;
                }
                if let Ok(ctx) = ensure_runtime_ctx_arc() {
                    if let Err(e) = ctx.flush_dirty_queues() {
                        return map_cu_result(map_runtime_err(e));
                    }
                }
                let dst_addr = dst as usize;
                let src_addr = src as usize;
                if dst_addr.abs_diff(src_addr) >= count {
                    let src_slice =
                        unsafe { std::slice::from_raw_parts(src as *const u8, count) };
                    let dst_slice =
                        unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, count) };
                    dst_slice.copy_from_slice(src_slice);
                } else if dst_addr != src_addr {
                    unsafe {
                        core::ptr::copy(src as *const u8, dst as *mut u8, count);
                    }
                }
                CudaErrorT::CudaSuccess
            }
        },
        CudaMemcpyKind::HostToDevice => match stream {
            Some(s) => map_cu_result(cuMemcpyHtoDAsync_v2(
                dst as CUdeviceptr,
                src,
                count,
                s as CUstream,
            )),
            None => map_cu_result(cuMemcpyHtoD_v2(dst as CUdeviceptr, src, count)),
        },
        CudaMemcpyKind::DeviceToHost => match stream {
            Some(s) => map_cu_result(cuMemcpyDtoHAsync_v2(
                dst,
                src as CUdeviceptr,
                count,
                s as CUstream,
            )),
            None => map_cu_result(cuMemcpyDtoH_v2(dst, src as CUdeviceptr, count)),
        },
        CudaMemcpyKind::DeviceToDevice => match stream {
            Some(s) => map_cu_result(cuMemcpyDtoDAsync_v2(
                dst as CUdeviceptr,
                src as CUdeviceptr,
                count,
                s as CUstream,
            )),
            None => map_cu_result(cuMemcpyDtoD_v2(
                dst as CUdeviceptr,
                src as CUdeviceptr,
                count,
            )),
        },
        CudaMemcpyKind::Default => unreachable!(),
    }
}

fn memcpy_impl(dst: *mut c_void, src: *const c_void, count: usize, kind: CudaMemcpyKind) -> CudaErrorT {
    memcpy_impl_with_stream(dst, src, count, kind, None)
}

fn memset_impl(ctx: &Context, dev_ptr: *mut c_void, value: c_int, count: usize) -> CudaErrorT {
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if dev_ptr.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    match ctx.memset_d8(dev_ptr as u64, (value & 0xFF) as u8, count) {
        Ok(()) => CudaErrorT::CudaSuccess,
        Err(e) => map_cu_result(map_runtime_err(e)),
    }
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceCount(count: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        let rc = cuInit(0);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        map_cu_result(cuDeviceGetCount(count))
    })
}

#[no_mangle]
pub extern "C" fn cudaSetDevice(device: c_int) -> CudaErrorT {
    rt_try(|| {
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        let mut count: c_int = 0;
        let rc = cuInit(0);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        let rc = cuDeviceGetCount(&mut count);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        if device >= count {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        set_current_device_tls(device);
        match ensure_initialized_and_context(device as usize) {
            Ok(_) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGetDevice(device: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        if device.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        unsafe {
            *device = current_device_tls();
        }
        CudaErrorT::CudaSuccess
    })
}

fn query_device_prop_info(
    prop_is_null: bool,
    device: c_int,
) -> Result<amda_hal::DeviceInfo, CudaErrorT> {
    if prop_is_null {
        return Err(CudaErrorT::CudaErrorInvalidValue);
    }
    if device < 0 {
        return Err(CudaErrorT::CudaErrorInvalidDevice);
    }
    ensure_runtime_ctx()?;
    get_device_info(device as usize).map_err(|_| CudaErrorT::CudaErrorInvalidDevice)
}

macro_rules! fill_common_device_props {
    ($out:expr, $info:expr, $bus_bits:expr, $l2_bytes:expr, $lds:expr) => {{
        let name_bytes = $info.name.as_bytes();
        let copy_len = name_bytes.len().min($out.name.len() - 1);
        for (i, &b) in name_bytes[..copy_len].iter().enumerate() {
            $out.name[i] = b as c_char;
        }
        $out.uuid = crate::driver::device_uuid(&$info);
        $out.totalGlobalMem = $info.vram_bytes as usize;
        $out.sharedMemPerBlock = $lds;
        $out.regsPerBlock = 65_536;
        $out.warpSize = cuda_warp_size(&$info);
        $out.memPitch = 2_147_483_647;
        $out.maxThreadsPerBlock = 1024;
        $out.maxThreadsDim = [1024, 1024, 64];
        $out.maxGridSize = [2_147_483_647, 65_535, 65_535];
        $out.totalConstMem = 64 * 1024;
        let (cc_major, cc_minor) = crate::driver::reported_cuda_compute_capability();
        $out.major = cc_major;
        $out.minor = cc_minor;
        $out.textureAlignment = 512;
        $out.texturePitchAlignment = 32;
        $out.multiProcessorCount = $info.features.compute_units as c_int;
        $out.integrated = c_int::from($info.features.unified_memory);
        $out.canMapHostMemory = 1;
        $out.surfaceAlignment = 512;
        $out.concurrentKernels = 1;
        let pci = crate::driver::pci_address(&$info);
        $out.pciDomainID = pci.domain.into();
        $out.pciBusID = pci.bus.into();
        $out.pciDeviceID = pci.device.into();
        $out.asyncEngineCount = 2;
        $out.unifiedAddressing = 1;
        $out.memoryBusWidth = $bus_bits;
        $out.l2CacheSize = $l2_bytes;
        $out.maxThreadsPerMultiProcessor = 2048;
        $out.streamPrioritiesSupported = 1;
        $out.globalL1CacheSupported = 1;
        $out.localL1CacheSupported = 1;
        $out.sharedMemPerMultiprocessor = $lds;
        $out.regsPerMultiprocessor = 65_536;
        $out.managedMemory = 1;
        $out.hostNativeAtomicSupported = 1;
        $out.pageableMemoryAccess = c_int::from($info.features.unified_memory);
        $out.concurrentManagedAccess = 1;
        $out.computePreemptionSupported = 1;
        $out.canUseHostPointerForRegisteredMem = 1;
        $out.cooperativeLaunch = 0;
        $out.sharedMemPerBlockOptin = $lds;
        $out.pageableMemoryAccessUsesHostPageTables = c_int::from($info.features.unified_memory);
        $out.directManagedMemAccessFromHost = c_int::from($info.features.unified_memory);
        $out.maxBlocksPerMultiProcessor = 32;
        $out.hostRegisterSupported = 1;
        $out.hostRegisterReadOnlySupported = 1;
        $out.memoryPoolsSupported = 1;
        $out.ipcEventSupported = 1;
    }};
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceProperties(prop: *mut CudaDeviceProp, device: c_int) -> CudaErrorT {
    rt_try(|| {
        let info = match query_device_prop_info(prop.is_null(), device) {
            Ok(i) => i,
            Err(e) => return e,
        };
        let (core_khz, mem_khz, bus_bits, l2_bytes) = isa_hw_metrics(info.isa);
        let lds = info.features.lds_bytes_per_cu as usize;
        let mut out = CudaDeviceProp::default();
        fill_common_device_props!(out, info, bus_bits, l2_bytes, lds);
        out.clockRate = core_khz;
        out.deviceOverlap = 1;
        out.computeMode = 0;
        out.memoryClockRate = mem_khz;
        out.singleToDoublePrecisionPerfRatio = 2;
        unsafe {
            *prop = out;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceProperties_v2(
    prop: *mut CudaDeviceProp,
    device: c_int,
) -> CudaErrorT {
    cudaGetDeviceProperties(prop, device)
}

fn get_device_properties_v13_impl(prop: *mut CudaDeviceProp13, device: c_int) -> CudaErrorT {
    rt_try(|| {
        let info = match query_device_prop_info(prop.is_null(), device) {
            Ok(i) => i,
            Err(e) => return e,
        };
        let (_core_khz, _mem_khz, bus_bits, l2_bytes) = isa_hw_metrics(info.isa);
        let lds = info.features.lds_bytes_per_cu as usize;
        let mut out = CudaDeviceProp13::default();
        fill_common_device_props!(out, info, bus_bits, l2_bytes, lds);
        unsafe {
            *prop = out;
        }
        CudaErrorT::CudaSuccess
    })
}

/// CUDA 13 ABI entrypoint exported as `cudaGetDeviceProperties@libcudart.so.13`.
#[no_mangle]
pub extern "C" fn cudaGetDeviceProperties_v13(
    prop: *mut CudaDeviceProp13,
    device: c_int,
) -> CudaErrorT {
    get_device_properties_v13_impl(prop, device)
}

/// CUDA 13 ABI entrypoint exported as `cudaGetDeviceProperties_v2@libcudart.so.13`.
#[no_mangle]
pub extern "C" fn cudaGetDeviceProperties_v2_v13(
    prop: *mut CudaDeviceProp13,
    device: c_int,
) -> CudaErrorT {
    get_device_properties_v13_impl(prop, device)
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetAttribute(
    value: *mut c_int,
    attr: c_int,
    device: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if value.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuDeviceGetAttribute(value, attr, device))
    })
}

#[no_mangle]
pub extern "C" fn cudaDriverGetVersion(driverVersion: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        if driverVersion.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        map_cu_result(cuDriverGetVersion(driverVersion))
    })
}

#[no_mangle]
pub extern "C" fn cudaRuntimeGetVersion(runtimeVersion: *mut c_int) -> CudaErrorT {
    rt_try(|| {
        if runtimeVersion.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            *runtimeVersion = CUDA_RUNTIME_VERSION;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceReset() -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if ctx.synchronize().is_err() {
            return CudaErrorT::CudaErrorLaunchFailure;
        }
        let dev = ctx.device_index();
        {
            let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
            reg.var_device_ptrs.retain(|&(_, d), _| d != dev);
            reg.loaded_modules.retain(|&(_, d), _| d != dev);
            reg.cached_funcs.retain(|&(_, d, _), _| d != dev);
        }
        match reset_device_contexts(dev) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMalloc(devPtr: *mut *mut c_void, size: usize) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if size == 0 {
            unsafe {
                *devPtr = core::ptr::null_mut();
            }
            return CudaErrorT::CudaSuccess;
        }
        let mut dptr: CUdeviceptr = 0;
        let rc = cuMemAlloc_v2(&mut dptr, size);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFree(devPtr: *mut c_void) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemFree_v2(devPtr as CUdeviceptr))
    })
}

#[no_mangle]
pub extern "C" fn cudaMallocManaged(
    devPtr: *mut *mut c_void,
    size: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut dptr: CUdeviceptr = 0;
        let rc = cuMemAllocManaged(&mut dptr, size, flags);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaMallocAsync(
    devPtr: *mut *mut c_void,
    size: usize,
    hStream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if size == 0 {
            let st_rc = crate::driver::validate_stream_handle(hStream as CUstream);
            if st_rc != CUresult::CUDA_SUCCESS {
                return map_cu_result(st_rc);
            }
            unsafe {
                *devPtr = core::ptr::null_mut();
            }
            return CudaErrorT::CudaSuccess;
        }
        let mut dptr: CUdeviceptr = 0;
        let rc = cuMemAllocAsync(&mut dptr, size, hStream as CUstream);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFreeAsync(devPtr: *mut c_void, hStream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemFreeAsync(devPtr as CUdeviceptr, hStream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaHostAlloc(
    pHost: *mut *mut c_void,
    size: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if pHost.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx_opt = ensure_runtime_ctx_arc().ok();
        match host_alloc_zero_copy(ctx_opt.as_ref(), size, flags) {
            Ok(ptr) => {
                unsafe {
                    *pHost = ptr;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> CudaErrorT {
    cudaHostAlloc(ptr, size, 0)
}

#[no_mangle]
pub extern "C" fn cudaFreeHost(ptr: *mut c_void) -> CudaErrorT {
    rt_try(|| {
        if ptr.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        map_cu_result(match host_free_zero_copy(ptr) {
            Ok(()) => CUresult::CUDA_SUCCESS,
            Err(e) => e,
        })
    })
}

#[no_mangle]
pub extern "C" fn cudaHostRegister(
    ptr: *mut c_void,
    size: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        match host_register_zero_copy(&ctx, ptr, size, flags) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaHostUnregister(ptr: *mut c_void) -> CudaErrorT {
    rt_try(|| match host_unregister_zero_copy(ptr) {
        Ok(()) => CudaErrorT::CudaSuccess,
        Err(e) => map_cu_result(e),
    })
}

#[no_mangle]
pub extern "C" fn cudaHostGetDevicePointer(
    pDevice: *mut *mut c_void,
    pHost: *mut c_void,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if pDevice.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        match host_get_device_pointer_zero_copy(&ctx, pHost, flags) {
            Ok(dptr) => {
                unsafe {
                    *pDevice = dptr as *mut c_void;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaPointerGetAttributes(
    attributes: *mut CudaPointerAttributes,
    ptr: *const c_void,
) -> CudaErrorT {
    rt_try(|| {
        if attributes.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if ptr.is_null() {
            unsafe {
                *attributes = CudaPointerAttributes {
                    type_: CudaMemoryType::cudaMemoryTypeUnregistered,
                    device: -2,
                    devicePointer: core::ptr::null_mut(),
                    hostPointer: core::ptr::null_mut(),
                };
            }
            return CudaErrorT::CudaSuccess;
        }

        let out = if let Some(dev) = lookup_managed_device_ptr(ptr as u64) {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeManaged,
                device: dev as c_int,
                devicePointer: ptr as *mut c_void,
                hostPointer: ptr as *mut c_void,
            }
        } else if let Some((_, dev)) = is_device_ptr(ptr as u64) {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeDevice,
                device: dev as c_int,
                devicePointer: ptr as *mut c_void,
                hostPointer: core::ptr::null_mut(),
            }
        } else if let Some((h_ptr, d_ptr)) =
            resolve_pinned_host_attributes(Some(&ctx), ptr as usize)
        {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeHost,
                device: current_device_tls().max(0),
                devicePointer: d_ptr,
                hostPointer: h_ptr,
            }
        } else {
            CudaPointerAttributes {
                type_: CudaMemoryType::cudaMemoryTypeUnregistered,
                device: -2,
                devicePointer: core::ptr::null_mut(),
                hostPointer: core::ptr::null_mut(),
            }
        };

        unsafe {
            *attributes = out;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaMemset(devPtr: *mut c_void, value: c_int, count: usize) -> CudaErrorT {
    rt_try(|| {
        if count == 0 {
            return CudaErrorT::CudaSuccess;
        }
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        memset_impl(&ctx, devPtr, value, count)
    })
}

#[no_mangle]
pub extern "C" fn cudaMemsetAsync(
    devPtr: *mut c_void,
    value: c_int,
    count: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemsetD8Async(
            devPtr as CUdeviceptr,
            (value & 0xFF) as u8,
            count,
            stream as CUstream,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpy(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| {
        if count == 0 {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        memcpy_impl(dst, src, count, kind)
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpyAsync(
    dst: *mut c_void,
    src: *const c_void,
    count: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if count == 0 {
            return map_cu_result(cuMemcpyDtoDAsync_v2(0, 0, 0, stream as CUstream));
        }
        if dst.is_null() || src.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy_impl_with_stream(dst, src, count, kind, Some(stream))
    })
}

#[allow(clippy::too_many_arguments)]
fn memcpy2d_impl(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    if width == 0 || height == 0 {
        if let Some(s) = stream {
            return map_cu_result(cuMemcpyDtoDAsync_v2(0, 0, 0, s as CUstream));
        }
        return CudaErrorT::CudaSuccess;
    }
    if dst.is_null() || src.is_null() || dpitch < width || spitch < width {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let resolved = infer_memcpy_kind(dst as *const c_void, src, kind);
    if dpitch == width && spitch == width {
        let Some(total) = width.checked_mul(height) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        return memcpy_impl_with_stream(dst, src, total, resolved, stream);
    }
    let dst_base = dst as usize;
    let src_base = src as usize;
    for row in 0..height {
        let Some(dst_off) = row.checked_mul(dpitch).and_then(|o| dst_base.checked_add(o)) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let Some(src_off) = row.checked_mul(spitch).and_then(|o| src_base.checked_add(o)) else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let rc = memcpy_impl_with_stream(
            dst_off as *mut c_void,
            src_off as *const c_void,
            width,
            resolved,
            stream,
        );
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
    }
    CudaErrorT::CudaSuccess
}

#[no_mangle]
pub extern "C" fn cudaMemcpy2D(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        memcpy2d_impl(dst, dpitch, src, spitch, width, height, kind, None)
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpy2DAsync(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width: usize,
    height: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy2d_impl(dst, dpitch, src, spitch, width, height, kind, Some(stream))
    })
}

#[no_mangle]
pub extern "C" fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> CudaErrorT {
    rt_try(|| {
        if free.is_null() || total.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuMemGetInfo_v2(free, total))
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSynchronize() -> CudaErrorT {
    rt_try(|| {
        let dev = current_device_tls().max(0) as usize;
        let ctx = match ensure_initialized_and_context(dev) {
            Ok(c) => c,
            Err(e) => return map_cu_result(e),
        };
        if invalidate_device_captures(dev) {
            return CudaErrorT::CudaErrorStreamCaptureUnsupported;
        }
        match ctx.synchronize() {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(_) => CudaErrorT::CudaErrorLaunchFailure,
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetStreamPriorityRange(
    leastPriority: *mut c_int,
    greatestPriority: *mut c_int,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if !leastPriority.is_null() {
            unsafe {
                *leastPriority = 0;
            }
        }
        if !greatestPriority.is_null() {
            unsafe {
                *greatestPriority = -1;
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetPCIBusId(
    pciBusId: *mut c_char,
    len: c_int,
    device: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if pciBusId.is_null() || len <= 0 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let mut count: c_int = 0;
        let rc = cudaGetDeviceCount(&mut count);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        if device < 0 || device >= count {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        map_cu_result(crate::driver::cuDeviceGetPCIBusId(pciBusId, len, device))
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetByPCIBusId(
    device: *mut c_int,
    pciBusId: *const c_char,
) -> CudaErrorT {
    rt_try(|| {
        if device.is_null() || pciBusId.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = get_or_init_runtime() {
            return map_cu_result(e);
        }
        map_cu_result(crate::driver::cuDeviceGetByPCIBusId(device, pciBusId))
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSetLimit(limit: CudaLimit, value: usize) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        map_cu_result(
            set_device_limit_for(ctx.device_index(), limit as c_int, value)
                .err()
                .unwrap_or(CUresult::CUDA_SUCCESS),
        )
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetLimit(pValue: *mut usize, limit: CudaLimit) -> CudaErrorT {
    rt_try(|| {
        if pValue.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        match get_device_limit_for(ctx.device_index(), limit as c_int) {
            Ok(v) => {
                unsafe {
                    *pValue = v;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSetCacheConfig(cacheConfig: CudaFuncCache) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        map_cu_result(
            set_device_cache_config_for(ctx.device_index(), cacheConfig as c_int)
                .err()
                .unwrap_or(CUresult::CUDA_SUCCESS),
        )
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetCacheConfig(pCacheConfig: *mut CudaFuncCache) -> CudaErrorT {
    rt_try(|| {
        if pCacheConfig.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        let raw = get_device_cache_config_for(ctx.device_index());
        let cfg = match raw {
            1 => CudaFuncCache::cudaFuncCachePreferShared,
            2 => CudaFuncCache::cudaFuncCachePreferL1,
            3 => CudaFuncCache::cudaFuncCachePreferEqual,
            _ => CudaFuncCache::cudaFuncCachePreferNone,
        };
        unsafe {
            *pCacheConfig = cfg;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFuncSetCacheConfig(
    _func: *const c_void,
    cacheConfig: CudaFuncCache,
) -> CudaErrorT {
    rt_try(|| {
        let raw = cacheConfig as c_int;
        if !(0..=3).contains(&raw) {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaSetValidDevices(device_arr: *mut c_int, len: c_int) -> CudaErrorT {
    rt_try(|| {
        if len < 0 || (len > 0 && device_arr.is_null()) {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let mut count: c_int = 0;
        let rc = cudaGetDeviceCount(&mut count);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        if len > 0 {
            let slice = unsafe { std::slice::from_raw_parts(device_arr, len as usize) };
            for &d in slice {
                if d < 0 || d >= count {
                    return CudaErrorT::CudaErrorInvalidDevice;
                }
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaSetDeviceFlags(flags: c_uint) -> CudaErrorT {
    rt_try(|| {
        if (flags & !0x1F) != 0 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let dev = current_device_tls().max(0) as usize;
        device_flags_map()
            .lock()
            .expect("device flags lock")
            .insert(dev, flags);
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGetDeviceFlags(flags: *mut c_uint) -> CudaErrorT {
    rt_try(|| {
        if flags.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let dev = current_device_tls().max(0) as usize;
        let val = device_flags_map()
            .lock()
            .expect("device flags lock")
            .get(&dev)
            .copied()
            .unwrap_or(0);
        unsafe {
            *flags = val;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamAttachMemAsync(
    stream: CudaStreamT,
    devPtr: *mut c_void,
    _length: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() || (flags != 0 && flags != 1 && flags != 2 && flags != 4) {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamQuery(stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamQuery(stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamCreate(pStream: *mut CudaStreamT) -> CudaErrorT {
    cudaStreamCreateWithFlags(pStream, 0)
}

#[no_mangle]
pub extern "C" fn cudaStreamCreateWithFlags(
    pStream: *mut CudaStreamT,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamCreate(pStream as *mut CUstream, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamCreateWithPriority(
    pStream: *mut CudaStreamT,
    flags: c_uint,
    priority: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamCreateWithPriority(
            pStream as *mut CUstream,
            flags,
            priority,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamBeginCapture(
    stream: CudaStreamT,
    mode: CudaStreamCaptureMode,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let drv_mode = match mode as c_uint {
            0 => CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
            1 => CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            2 => CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            _ => return CudaErrorT::CudaErrorInvalidValue,
        };
        map_cu_result(cuStreamBeginCapture_v2(stream as CUstream, drv_mode))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamEndCapture(
    stream: CudaStreamT,
    pGraph: *mut CudaGraphT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamEndCapture(stream as CUstream, pGraph as *mut CUgraph))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamIsCapturing(
    stream: CudaStreamT,
    pCaptureStatus: *mut CudaStreamCaptureStatus,
) -> CudaErrorT {
    rt_try(|| {
        if pCaptureStatus.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut drv_status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let rc = cuStreamIsCapturing(stream as CUstream, &mut drv_status);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *pCaptureStatus = match drv_status {
                CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE => {
                    CudaStreamCaptureStatus::cudaStreamCaptureStatusNone
                }
                CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE => {
                    CudaStreamCaptureStatus::cudaStreamCaptureStatusActive
                }
                CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_INVALIDATED => {
                    CudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated
                }
            };
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphCreate(pGraph: *mut CudaGraphT, flags: c_uint) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphCreate(pGraph as *mut CUgraph, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphInstantiate(
    pGraphExec: *mut CudaGraphExecT,
    graph: CudaGraphT,
    flags: u64,
) -> CudaErrorT {
    cudaGraphInstantiateWithFlags(pGraphExec, graph, flags)
}

#[no_mangle]
pub extern "C" fn cudaGraphInstantiateWithFlags(
    pGraphExec: *mut CudaGraphExecT,
    graph: CudaGraphT,
    flags: u64,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphInstantiateWithFlags(
            pGraphExec as *mut CUgraphExec,
            graph as CUgraph,
            flags,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphLaunch(
    graphExec: CudaGraphExecT,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphLaunch(graphExec as CUgraphExec, stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphExecUpdate(
    hGraphExec: CudaGraphExecT,
    hGraph: CudaGraphT,
    resultInfo: *mut CudaGraphExecUpdateResultInfo,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut drv_info = CUgraphExecUpdateResultInfo {
            result: CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR,
            errorNode: core::ptr::null_mut(),
            errorFromNode: core::ptr::null_mut(),
        };
        let rc = cuGraphExecUpdate_v2(
            hGraphExec as CUgraphExec,
            hGraph as CUgraph,
            if resultInfo.is_null() {
                core::ptr::null_mut()
            } else {
                &mut drv_info
            },
        );
        if !resultInfo.is_null() {
            let mapped_res = match drv_info.result {
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateSuccess
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorTopologyChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorNodeTypeChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorFunctionChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorParametersChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorNotSupported
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorUnsupportedFunctionChange
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateErrorAttributesChanged
                }
                CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR => {
                    CudaGraphExecUpdateResult::cudaGraphExecUpdateError
                }
            };
            unsafe {
                *resultInfo = CudaGraphExecUpdateResultInfo {
                    result: mapped_res,
                    errorNode: drv_info.errorNode,
                    errorFromNode: drv_info.errorFromNode,
                };
            }
        }
        map_cu_result(rc)
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphDestroy(graph: CudaGraphT) -> CudaErrorT {
    rt_try(|| {
        if graph.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphDestroy(graph as CUgraph))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphExecDestroy(graphExec: CudaGraphExecT) -> CudaErrorT {
    rt_try(|| {
        if graphExec.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuGraphExecDestroy(graphExec as CUgraphExec))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphGetNodes(
    graph: CudaGraphT,
    nodes: *mut CudaGraphNodeT,
    numNodes: *mut usize,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(graph_get_nodes_internal(
            graph as CUgraph,
            nodes as *mut CUgraphNode,
            numNodes,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphNodeGetType(
    node: CudaGraphNodeT,
    pType: *mut CudaGraphNodeType,
) -> CudaErrorT {
    rt_try(|| {
        if pType.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        match graph_node_get_type_internal(node as CUgraphNode) {
            Ok(ty) => {
                unsafe {
                    *pType = ty;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphKernelNodeGetAttribute(
    hNode: CudaGraphNodeT,
    attr: c_int,
    value_out: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if value_out.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        match graph_node_get_type_internal(hNode as CUgraphNode) {
            Ok(CudaGraphNodeType::cudaGraphNodeTypeKernel) => {}
            Ok(_) => return CudaErrorT::CudaErrorInvalidValue,
            Err(e) => return map_cu_result(e),
        }
        // `cudaLaunchAttributeValue` is a 64-byte union (`char pad[64]`); default clusterDim
        // (`cudaLaunchAttributeClusterDimension == 4`) is `{1, 1, 1}`.
        unsafe {
            core::ptr::write_bytes(value_out as *mut u8, 0, 64);
            if attr == 4 {
                let cluster = value_out as *mut c_uint;
                *cluster.add(0) = 1;
                *cluster.add(1) = 1;
                *cluster.add(2) = 1;
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamDestroy(stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if stream.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        map_cu_result(cuStreamDestroy_v2(stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamSynchronize(stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamSynchronize(stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamWaitEvent(
    stream: CudaStreamT,
    event: CudaEventT,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuStreamWaitEvent(stream as CUstream, event as CUevent, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventCreate(event: *mut CudaEventT) -> CudaErrorT {
    cudaEventCreateWithFlags(event, 0)
}

#[no_mangle]
pub extern "C" fn cudaEventCreateWithFlags(event: *mut CudaEventT, flags: c_uint) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventCreate(event as *mut CUevent, flags))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventDestroy(event: CudaEventT) -> CudaErrorT {
    rt_try(|| {
        if event.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventDestroy_v2(event as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventRecord(event: CudaEventT, stream: CudaStreamT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventRecord(event as CUevent, stream as CUstream))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventSynchronize(event: CudaEventT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventSynchronize(event as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventQuery(event: CudaEventT) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventQuery(event as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaEventElapsedTime(
    ms: *mut f32,
    start: CudaEventT,
    end: CudaEventT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuEventElapsedTime(ms, start as CUevent, end as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    numBlocks: *mut c_int,
    func: *const c_void,
    blockSize: c_int,
    dynamicSMemSize: usize,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if numBlocks.is_null()
            || blockSize <= 0
            || blockSize > 1024
            || (flags & !cudaOccupancyDisableCachingOverride) != 0
        {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        let (static_smem, native_max_dyn) = if !func.is_null() {
            if let Ok(hfunc) = resolve_runtime_function(func, ctx.device_index()) {
                match crate::driver::driver_occupancy_context_and_static_smem(hfunc) {
                    Ok((_, st, nm)) => (st, nm),
                    Err(_) => (0, None),
                }
            } else {
                (0, None)
            }
        } else {
            (0, None)
        };
        let info = ctx.device_info();
        let lds_per_cu = info.features.lds_bytes_per_cu as usize;
        let total_smem = static_smem.saturating_add(dynamicSMemSize);
        if total_smem > lds_per_cu {
            let active = if dynamicSMemSize <= native_max_dyn.unwrap_or(0) {
                1
            } else {
                0
            };
            unsafe {
                *numBlocks = active;
            }
            return CudaErrorT::CudaSuccess;
        }
        let max_threads_per_cu = 2048usize;
        let by_threads = (max_threads_per_cu / (blockSize as usize)).max(1);
        let by_lds = if total_smem > 0 {
            lds_per_cu / total_smem
        } else {
            32
        };
        let active = by_threads.min(by_lds).min(32) as c_int;
        unsafe {
            *numBlocks = active;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    numBlocks: *mut c_int,
    func: *const c_void,
    blockSize: c_int,
    dynamicSMemSize: usize,
) -> CudaErrorT {
    cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks,
        func,
        blockSize,
        dynamicSMemSize,
        0,
    )
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxPotentialBlockSizeWithFlags(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    _func: *const c_void,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if minGridSize.is_null()
            || blockSize.is_null()
            || (flags & !cudaOccupancyDisableCachingOverride) != 0
        {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        let info = ctx.device_info();
        let wave = info.isa.native_wave_size() as c_int;
        let cap = if blockSizeLimit > 0 {
            blockSizeLimit.min(1024)
        } else {
            1024
        };
        let chosen_block = if cap >= 256 {
            256
        } else {
            (cap / wave).max(1) * wave
        };
        let lds_per_cu = info.features.lds_bytes_per_cu as usize;
        let by_threads = (2048usize / (chosen_block as usize)).max(1);
        let by_lds = if dynamicSMemSize > 0 {
            lds_per_cu / dynamicSMemSize
        } else {
            32
        };
        let blocks_per_cu = by_threads.min(by_lds).clamp(1, 32);
        let grid = (info.features.compute_units as usize).saturating_mul(blocks_per_cu) as c_int;
        unsafe {
            *blockSize = chosen_block;
            *minGridSize = grid;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxPotentialBlockSize(
    minGridSize: *mut c_int,
    blockSize: *mut c_int,
    func: *const c_void,
    dynamicSMemSize: usize,
    blockSizeLimit: c_int,
) -> CudaErrorT {
    cudaOccupancyMaxPotentialBlockSizeWithFlags(
        minGridSize,
        blockSize,
        func,
        dynamicSMemSize,
        blockSizeLimit,
        0,
    )
}

#[no_mangle]
pub extern "C" fn cudaGetErrorName(error: CudaErrorT) -> *const c_char {
    let name: &'static [u8] = match error {
        CudaErrorT::CudaSuccess => b"cudaSuccess\0",
        CudaErrorT::CudaErrorInvalidValue => b"cudaErrorInvalidValue\0",
        CudaErrorT::CudaErrorMemoryAllocation => b"cudaErrorMemoryAllocation\0",
        CudaErrorT::CudaErrorInitializationError => b"cudaErrorInitializationError\0",
        CudaErrorT::CudaErrorInvalidDeviceFunction => b"cudaErrorInvalidDeviceFunction\0",
        CudaErrorT::CudaErrorInvalidDevice => b"cudaErrorInvalidDevice\0",
        CudaErrorT::CudaErrorInvalidKernelImage => b"cudaErrorInvalidKernelImage\0",
        CudaErrorT::CudaErrorNoKernelImageForDevice => b"cudaErrorNoKernelImageForDevice\0",
        CudaErrorT::CudaErrorInvalidResourceHandle => b"cudaErrorInvalidResourceHandle\0",
        CudaErrorT::CudaErrorNotReady => b"cudaErrorNotReady\0",
        CudaErrorT::CudaErrorPeerAccessAlreadyEnabled => b"cudaErrorPeerAccessAlreadyEnabled\0",
        CudaErrorT::CudaErrorPeerAccessNotEnabled => b"cudaErrorPeerAccessNotEnabled\0",
        CudaErrorT::CudaErrorLaunchFailure => b"cudaErrorLaunchFailure\0",
        CudaErrorT::CudaErrorNotSupported => b"cudaErrorNotSupported\0",
        CudaErrorT::CudaErrorStreamCaptureUnsupported => b"cudaErrorStreamCaptureUnsupported\0",
        CudaErrorT::CudaErrorStreamCaptureInvalidated => b"cudaErrorStreamCaptureInvalidated\0",
        CudaErrorT::CudaErrorUnknown => b"cudaErrorUnknown\0",
    };
    name.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn cudaGetLastError() -> CudaErrorT {
    let err = last_error_tls();
    set_last_error_tls(CudaErrorT::CudaSuccess);
    err
}

#[no_mangle]
pub extern "C" fn cudaPeekAtLastError() -> CudaErrorT {
    last_error_tls()
}

#[no_mangle]
pub extern "C" fn cudaGetErrorString(error: CudaErrorT) -> *const c_char {
    let msg: &'static [u8] = match error {
        CudaErrorT::CudaSuccess => b"no error\0",
        CudaErrorT::CudaErrorInvalidValue => b"invalid argument\0",
        CudaErrorT::CudaErrorMemoryAllocation => b"out of memory\0",
        CudaErrorT::CudaErrorInitializationError => b"initialization error\0",
        CudaErrorT::CudaErrorInvalidDeviceFunction => b"invalid device function\0",
        CudaErrorT::CudaErrorInvalidDevice => b"invalid device ordinal\0",
        CudaErrorT::CudaErrorInvalidKernelImage => b"device kernel image is invalid\0",
        CudaErrorT::CudaErrorNoKernelImageForDevice => {
            b"no kernel image is available for execution on the device\0"
        }
        CudaErrorT::CudaErrorInvalidResourceHandle => b"invalid resource handle\0",
        CudaErrorT::CudaErrorNotReady => b"device not ready\0",
        CudaErrorT::CudaErrorPeerAccessAlreadyEnabled => b"peer access is already enabled\0",
        CudaErrorT::CudaErrorPeerAccessNotEnabled => b"peer access has not been enabled\0",
        CudaErrorT::CudaErrorLaunchFailure => b"unspecified launch failure\0",
        CudaErrorT::CudaErrorNotSupported => b"operation not supported\0",
        CudaErrorT::CudaErrorStreamCaptureUnsupported => {
            b"operation not permitted when stream is capturing\0"
        }
        CudaErrorT::CudaErrorStreamCaptureInvalidated => {
            b"operation failed due to a previous error during capture\0"
        }
        CudaErrorT::CudaErrorUnknown => b"unknown error\0",
    };
    msg.as_ptr() as *const c_char
}

// ============================================================================
// nvcc Host Startup Fatbin Registration & Call Configuration ABI
// ============================================================================

/// Registers an embedded CUDA fatbin wrapper, raw fatbin, ELF, or PTX image without initializing the GPU.
#[no_mangle]
pub extern "C" fn __cudaRegisterFatBinary(fatCubin: *mut c_void) -> *mut *mut c_void {
    catch_unwind(AssertUnwindSafe(|| unsafe {
        if fatCubin.is_null() {
            return core::ptr::null_mut();
        }
        let ptr = fatCubin as *const u8;
        let mut first4 = [0u8; 4];
        let mut reached_nul = false;
        for i in 0..4 {
            let b = *ptr.add(i);
            first4[i] = b;
            if b == 0 {
                if i == 0 {
                    return core::ptr::null_mut();
                }
                if first4[0] != 0x50 && first4[0] != 0x7F {
                    reached_nul = true;
                    break;
                }
            }
        }

        let (image_bytes, source_ptr) = if !reached_nul && u32::from_le_bytes(first4) == FATBIN_WRAPPER_MAGIC {
            let wrapper = &*(fatCubin as *const FatBinCWrapper);
            if wrapper.data.is_null() {
                return core::ptr::null_mut();
            }
            match read_module_image_bytes(wrapper.data) {
                Ok(b) => (b, wrapper.data),
                Err(_) => return core::ptr::null_mut(),
            }
        } else {
            match read_module_image_bytes(fatCubin as *const c_void) {
                Ok(b) => (b, fatCubin as *const c_void),
                Err(_) => return core::ptr::null_mut(),
            }
        };

        if image_bytes.is_empty() {
            return core::ptr::null_mut();
        }

        // For `nvcc -dc` / `-rdc=true` device-linked SASS-only `0xBA55ED50` fatbins (`dlink.o`)
        // that contain 0 PTX entries and no native AMDGPU HSACO, scan sibling `0xBA55ED50` records
        // in the containing ELF `.nv_fatbin` section and link their PTX modules.
        let stored_bytes = if image_bytes.len() >= 4
            && u32::from_le_bytes([
                image_bytes[0],
                image_bytes[1],
                image_bytes[2],
                image_bytes[3],
            ]) == amda_compiler::fatbin::FATBIN_MAGIC
            && !amda_compiler::fatbin_has_ptx(image_bytes)
            && !matches!(
                amda_compiler::inspect_module_bytes(image_bytes),
                Ok(amda_compiler::ExtractedInput::FatbinHsaco(_))
            )
        {
            if let Some(linked_ptx) = find_rdc_linked_ptx_for_fatbin_ptr(source_ptr) {
                amda_compiler::build_uncompressed_ptx_fatbin(&linked_ptx)
            } else {
                image_bytes.to_vec()
            }
        } else {
            image_bytes.to_vec()
        };

        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        let id = reg.alloc_handle();
        let len = stored_bytes.len();
        reg.fatbins.insert(id, stored_bytes);
        trace_log(
            "cuda-runtime",
            &format!("__cudaRegisterFatBinary handle=0x{id:x} bytes={len}"),
        );
        id as *mut *mut c_void
    }))
    .unwrap_or(core::ptr::null_mut())
}

/// Locates the ELF file containing `fatbin_ptr` via `dladdr` on Unix, extracts its `.nv_fatbin`
/// section, and links any sibling `0xBA55ED50` PTX entries into one PTX module.
#[cfg(unix)]
fn find_rdc_linked_ptx_for_fatbin_ptr(fatbin_ptr: *const c_void) -> Option<String> {
    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }
    extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }

    let mut info = DlInfo {
        dli_fname: core::ptr::null(),
        dli_fbase: core::ptr::null_mut(),
        dli_sname: core::ptr::null(),
        dli_saddr: core::ptr::null_mut(),
    };
    let ok = unsafe { dladdr(fatbin_ptr, &mut info) };
    if ok == 0 || info.dli_fname.is_null() {
        return None;
    }
    let path_str = unsafe { CStr::from_ptr(info.dli_fname) }.to_str().ok()?;
    let elf_bytes = std::fs::read(path_str).ok()?;
    let nv_fatbin = extract_elf64_section(&elf_bytes, b".nv_fatbin")
        .or_else(|| extract_elf64_section(&elf_bytes, b"__nv_relfatbin"))?;
    amda_compiler::extract_and_link_rdc_ptx_from_nv_fatbin_section(nv_fatbin, None)
        .ok()
        .flatten()
}

#[cfg(not(unix))]
fn find_rdc_linked_ptx_for_fatbin_ptr(_fatbin_ptr: *const c_void) -> Option<String> {
    None
}

#[cfg(unix)]
fn extract_elf64_section<'a>(elf: &'a [u8], target_name: &[u8]) -> Option<&'a [u8]> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return None;
    }
    let rd_u16 = |off: usize| -> Option<u16> {
        let s = elf.get(off..off + 2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    };
    let rd_u32 = |off: usize| -> Option<u32> {
        let s = elf.get(off..off + 4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let rd_u64 = |off: usize| -> Option<u64> {
        let s = elf.get(off..off + 8)?;
        Some(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };
    let e_shoff = rd_u64(40)? as usize;
    let e_shentsize = usize::from(rd_u16(58)?);
    let e_shnum = usize::from(rd_u16(60)?);
    let e_shstrndx = usize::from(rd_u16(62)?);
    if e_shentsize < 64 || e_shstrndx >= e_shnum {
        return None;
    }
    let shstr_hdr = e_shoff.checked_add(e_shstrndx.checked_mul(e_shentsize)?)?;
    let shstr_off = rd_u64(shstr_hdr + 24)? as usize;
    let shstr_size = rd_u64(shstr_hdr + 32)? as usize;
    let shstr = elf.get(shstr_off..shstr_off.checked_add(shstr_size)?)?;

    for idx in 0..e_shnum {
        let sh = e_shoff.checked_add(idx.checked_mul(e_shentsize)?)?;
        let name_off = rd_u32(sh)? as usize;
        let name_slice = shstr.get(name_off..)?;
        let nul = name_slice.iter().position(|&b| b == 0)?;
        if &name_slice[..nul] == target_name {
            let off = rd_u64(sh + 24)? as usize;
            let size = rd_u64(sh + 32)? as usize;
            return elf.get(off..off.checked_add(size)?);
        }
    }
    None
}

#[no_mangle]
pub extern "C" fn __cudaRegisterFatBinaryEnd(_fatCubinHandle: *mut *mut c_void) {}

#[no_mangle]
pub extern "C" fn __cudaUnregisterFatBinary(fatCubinHandle: *mut *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if fatCubinHandle.is_null() {
            return;
        }
        let fatbin_id = fatCubinHandle as usize;
        let (to_unload, to_free): (Vec<CUmodule>, Vec<(u64, Weak<Context>)>) = {
            let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
            reg.fatbins.remove(&fatbin_id);
            reg.validated_attention.retain(|(id, _), _| *id != fatbin_id);
            reg.functions.retain(|_, (fid, _)| *fid != fatbin_id);
            let removed_vars: Vec<usize> = reg
                .vars
                .iter()
                .filter_map(|(&var_key, &(fid, _, _))| (fid == fatbin_id).then_some(var_key))
                .collect();
            reg.vars.retain(|_, (fid, _, _)| *fid != fatbin_id);
            let mut ptrs_to_free = Vec::new();
            for vk in removed_vars {
                let keys: Vec<(usize, usize)> = reg
                    .var_device_ptrs
                    .keys()
                    .filter(|(k, _)| *k == vk)
                    .copied()
                    .collect();
                for k in keys {
                    if let Some(entry) = reg.var_device_ptrs.remove(&k) {
                        ptrs_to_free.push(entry);
                    }
                }
            }
            reg.cached_funcs.retain(|(fid, _, _), _| *fid != fatbin_id);

            let keys: Vec<(usize, usize)> = reg
                .loaded_modules
                .keys()
                .filter(|(fid, _)| *fid == fatbin_id)
                .copied()
                .collect();
            let mut mods = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(m) = reg.loaded_modules.remove(&k) {
                    mods.push(m as CUmodule);
                }
            }
            (mods, ptrs_to_free)
        };

        for (dptr, weak_ctx) in to_free {
            if let Some(owner_ctx) = weak_ctx.upgrade() {
                let _ = owner_ctx.free(dptr);
            }
        }
        for hmod in to_unload {
            let _ = cuModuleUnload(hmod);
        }
    }));
}

#[no_mangle]
pub extern "C" fn __cudaRegisterFunction(
    fatCubinHandle: *mut *mut c_void,
    hostFun: *const c_char,
    deviceFun: *mut c_char,
    deviceName: *const c_char,
    _thread_limit: c_int,
    _tid: *mut c_void,
    _bid: *mut c_void,
    _bDim: *mut c_void,
    _gDim: *mut c_void,
    _wSize: *mut c_int,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        if fatCubinHandle.is_null() || hostFun.is_null() {
            return;
        }
        let fatbin_id = fatCubinHandle as usize;
        let name_from_dev = if !deviceName.is_null() {
            CStr::from_ptr(deviceName)
                .to_str()
                .ok()
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        let kernel_name = if let Some(n) = name_from_dev {
            n.to_owned()
        } else if !deviceFun.is_null() {
            match CStr::from_ptr(deviceFun).to_str() {
                Ok(s) if !s.is_empty() => s.to_owned(),
                _ => return,
            }
        } else {
            return;
        };

        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        if reg.fatbins.contains_key(&fatbin_id) {
            reg.functions
                .insert(hostFun as usize, (fatbin_id, kernel_name));
        }
    }));
}

#[no_mangle]
pub extern "C" fn __cudaRegisterVar(
    fatCubinHandle: *mut *mut c_void,
    hostVar: *mut c_char,
    _deviceAddress: *mut c_char,
    deviceName: *const c_char,
    _ext: c_int,
    size: usize,
    _constant: c_int,
    _global: c_int,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        if fatCubinHandle.is_null() || hostVar.is_null() || deviceName.is_null() {
            return;
        }
        let fatbin_id = fatCubinHandle as usize;
        let Ok(name) = CStr::from_ptr(deviceName).to_str() else {
            return;
        };
        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        if reg.fatbins.contains_key(&fatbin_id) {
            reg.vars
                .insert(hostVar as usize, (fatbin_id, name.to_owned(), size));
        }
    }));
}

#[no_mangle]
pub extern "C" fn __cudaPushCallConfiguration(
    gridDim: Dim3,
    blockDim: Dim3,
    sharedMem: usize,
    stream: CudaStreamT,
) -> c_uint {
    catch_unwind(AssertUnwindSafe(|| {
        if gridDim.x == 0
            || gridDim.y == 0
            || gridDim.z == 0
            || blockDim.x == 0
            || blockDim.y == 0
            || blockDim.z == 0
        {
            return 1;
        }
        CALL_CONFIG_STACK.with(|stack| {
            stack.borrow_mut().push(CallConfig {
                grid_dim: gridDim,
                block_dim: blockDim,
                shared_mem: sharedMem,
                stream,
            });
        });
        0
    }))
    .unwrap_or(1)
}

#[no_mangle]
pub extern "C" fn __cudaPopCallConfiguration(
    gridDim: *mut Dim3,
    blockDim: *mut Dim3,
    sharedMem: *mut usize,
    stream: *mut CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if gridDim.is_null() || blockDim.is_null() || sharedMem.is_null() || stream.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let cfg = CALL_CONFIG_STACK.with(|stack| stack.borrow_mut().pop());
        let Some(cfg) = cfg else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        unsafe {
            *gridDim = cfg.grid_dim;
            *blockDim = cfg.block_dim;
            *sharedMem = cfg.shared_mem;
            *stream = cfg.stream;
        }
        CudaErrorT::CudaSuccess
    })
}

// Resolve only the registered parameter ABI here. Compile an unsupported
// launch through the ordinary resolver, even if a previous shape took WMMA.
fn direct_attention_template(func: *const c_void, ctx: &Context) -> Option<bool> {
    if ctx.device_info().isa != amda_elf::IsaTarget::Gfx1201
        || ctx.device_info().backend_name != "kfd"
        || !amda_compiler::aot_enabled()
    {
        return None;
    }
    let reg = fatbin_registry().lock().expect("fatbin registry lock");
    let (id, name) = reg.functions.get(&(func as usize))?;
    let gqa4 = match name.as_str() {
        amda_runtime::prefill::ATTENTION => false,
        amda_runtime::prefill::ATTENTION4 => true,
        _ => return None,
    };
    if std::env::var("AMDA_DISABLE_NATIVE_FATTN").as_deref() == Ok("1") {
        return None;
    }
    let key = (*id, gqa4);
    if let Some(ok) = reg.validated_attention.get(&key) {
        return ok.then_some(gqa4);
    }
    let id = *id;
    let name = name.clone();
    let bytes = reg.fatbins.get(&id)?.clone();
    drop(reg);
    // PTX extraction and parsing may be expensive. Do not hold the global
    // registration lock, and recheck lifetime before publishing the result.
    let ok = amda_runtime::prefill::registered_attention(&bytes, &name);
    let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
    if !reg.fatbins.contains_key(&id)
        || reg.functions.get(&(func as usize)) != Some(&(id, name))
    {
        return None;
    }
    reg.validated_attention.insert(key, ok);
    ok.then_some(gqa4)
}

// SAFETY: called after checking all 39 parameter widths against the registered
// PTX. The CUDA API requires an argument pointer for each declared parameter.
unsafe fn pack_attention(args: *mut *mut c_void) -> Option<[u8; 256]> {
    if args.is_null() {
        return None;
    }
    let mut bytes = [0u8; 256];
    let mut offset = 0usize;
    for (i, width) in amda_runtime::prefill::FA_WIDTHS.iter().enumerate() {
        let size = *width as usize;
        let align = if matches!(size, 4 | 12) { 4 } else { 8 };
        offset = offset.next_multiple_of(align);
        let ptr = unsafe { *args.add(i) };
        if ptr.is_null() {
            return None;
        }
        bytes
            .get_mut(offset..offset + size)?
            .copy_from_slice(unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size) });
        offset += size;
    }
    (offset == bytes.len()).then_some(bytes)
}

#[test]
fn pack_attention_matches_ggml_offsets_and_rejects_nulls() {
    let mut values: [[u8; 40]; 39] = std::array::from_fn(|i| [i as u8 + 1; 40]);
    let mut args = values.each_mut().map(|v| v.as_mut_ptr().cast::<c_void>());
    let raw = unsafe { pack_attention(args.as_mut_ptr()) }.unwrap();
    for (offset, value) in [(0, 1), (64, 9), (108, 17), (136, 24), (216, 39), (255, 39)] {
        assert_eq!(raw[offset], value);
    }
    args[38] = std::ptr::null_mut();
    assert!(unsafe { pack_attention(args.as_mut_ptr()) }.is_none());
    assert!(unsafe { pack_attention(std::ptr::null_mut()) }.is_none());
}

fn resolve_runtime_function(func: *const c_void, dev: usize) -> Result<CUfunction, CudaErrorT> {
    if func.is_null() {
        return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
    }
    let (fatbin_id, kernel_name, cached_fn, existing_mod, image_bytes) = {
        let reg = fatbin_registry().lock().expect("fatbin registry lock");
        let Some((fid, kname)) = reg.functions.get(&(func as usize)).cloned() else {
            return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
        };
        if let Some(&hfunc) = reg.cached_funcs.get(&(fid, dev, kname.clone())) {
            (fid, kname, Some(hfunc as CUfunction), None, None)
        } else if let Some(&hmod) = reg.loaded_modules.get(&(fid, dev)) {
            (fid, kname, None, Some(hmod as CUmodule), None)
        } else {
            let bytes = reg.fatbins.get(&fid).cloned();
            (fid, kname, None, None, bytes)
        }
    };

    if let Some(f) = cached_fn {
        return Ok(f);
    }

    let hmod = if let Some(m) = existing_mod {
        m
    } else {
        let Some(bytes) = image_bytes else {
            return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
        };
        let loaded_mod = load_module_from_slice(&bytes).map_err(map_cu_result)?;
        let mut duplicate_mod: Option<CUmodule> = None;
        let chosen = {
            let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
            if !reg.fatbins.contains_key(&fatbin_id) {
                duplicate_mod = Some(loaded_mod);
                None
            } else if let Some(&already) = reg.loaded_modules.get(&(fatbin_id, dev)) {
                duplicate_mod = Some(loaded_mod);
                Some(already as CUmodule)
            } else {
                reg.loaded_modules
                    .insert((fatbin_id, dev), loaded_mod as usize);
                Some(loaded_mod)
            }
        };
        if let Some(dup) = duplicate_mod {
            let _ = cuModuleUnload(dup);
        }
        chosen.ok_or(CudaErrorT::CudaErrorInvalidDeviceFunction)?
    };

    let c_kname =
        CString::new(kernel_name.as_str()).map_err(|_| CudaErrorT::CudaErrorInvalidDeviceFunction)?;
    let mut resolved_fn: CUfunction = core::ptr::null_mut();
    let rc = cuModuleGetFunction(&mut resolved_fn, hmod, c_kname.as_ptr());
    if rc != CUresult::CUDA_SUCCESS {
        return Err(if rc == CUresult::CUDA_ERROR_NOT_FOUND {
            CudaErrorT::CudaErrorInvalidDeviceFunction
        } else {
            map_cu_result(rc)
        });
    }
    let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
    if !reg.fatbins.contains_key(&fatbin_id) {
        return Err(CudaErrorT::CudaErrorInvalidDeviceFunction);
    }
    reg.cached_funcs
        .insert((fatbin_id, dev, kernel_name), resolved_fn as usize);
    Ok(resolved_fn)
}

#[no_mangle]
pub extern "C" fn cudaLaunchKernel(
    func: *const c_void,
    gridDim: Dim3,
    blockDim: Dim3,
    args: *mut *mut c_void,
    sharedMem: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        let block = [blockDim.x, blockDim.y, blockDim.z];
        if block == [32, 4, 1] && sharedMem <= ctx.device_info().features.lds_bytes_per_cu as usize
        {
            if let Some((gqa4, raw)) = direct_attention_template(func, &ctx)
                .and_then(|t| unsafe { pack_attention(args) }.map(|raw| (t, raw)))
            {
                match crate::driver::direct_prefill_stream(&ctx, stream as CUstream) {
                    Ok(Some(target)) => {
                        let grid = [gridDim.x, gridDim.y, gridDim.z];
                        match ctx.try_registered_attention(gqa4, &raw, grid, block, target) {
                            Ok(true) => return CudaErrorT::CudaSuccess,
                            Ok(false) => {}
                            Err(e) => return map_cu_result(map_runtime_err(e)),
                        }
                    }
                    Ok(None) => {}
                    Err(e) => return map_cu_result(e),
                }
            }
        }
        let hfunc = match resolve_runtime_function(func, ctx.device_index()) {
            Ok(f) => f,
            Err(e) => return e,
        };

        trace_log(
            "cuda-runtime",
            &format!(
                "cudaLaunchKernel func={:?} grid=({},{},{}) block=({},{},{}) shared={sharedMem}",
                func, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z
            ),
        );
        let shared_bytes = u32::try_from(sharedMem).unwrap_or(u32::MAX);
        let rc = cuLaunchKernel(
            hfunc,
            gridDim.x,
            gridDim.y,
            gridDim.z,
            blockDim.x,
            blockDim.y,
            blockDim.z,
            shared_bytes,
            stream as CUstream,
            args,
            core::ptr::null_mut(),
        );
        map_cu_result(rc)
    })
}

#[no_mangle]
pub extern "C" fn cudaLaunchCooperativeKernel(
    func: *const c_void,
    gridDim: Dim3,
    blockDim: Dim3,
    args: *mut *mut c_void,
    sharedMem: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream)
}

#[no_mangle]
pub extern "C" fn cudaLaunchKernelExC(
    config: *const CudaLaunchConfigT,
    func: *const c_void,
    args: *mut *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if config.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let cfg = unsafe { &*config };
        cudaLaunchKernel(
            func,
            cfg.gridDim,
            cfg.blockDim,
            args,
            cfg.dynamicSmemBytes,
            cfg.stream,
        )
    })
}

#[no_mangle]
pub extern "C" fn cudaFuncSetAttribute(
    func: *const c_void,
    attr: CudaFuncAttribute,
    value: c_int,
) -> CudaErrorT {
    rt_try(|| {
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        // The checked template declares only dynamic shared storage. This
        // attribute validates the limit without materializing the PTX module.
        if matches!(
            attr,
            CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize
        ) && direct_attention_template(func, &ctx).is_some()
            && ctx.registered_attention_kernel().is_some()
        {
            return if value >= 0
                && (value as usize) <= ctx.device_info().features.lds_bytes_per_cu as usize
            {
                CudaErrorT::CudaSuccess
            } else {
                CudaErrorT::CudaErrorInvalidValue
            };
        }
        let hfunc = match resolve_runtime_function(func, ctx.device_index()) {
            Ok(f) => f,
            Err(e) => return e,
        };
        let FunctionInfo {
            name,
            static_smem,
            lds_limit,
            native_max_dyn_smem,
            ..
        } = match driver_func_info(hfunc) {
            Ok(info) => info,
            Err(rc) => return map_cu_result(rc),
        };
        let hw_max_dyn = lds_limit.saturating_sub(static_smem as usize);
        let allowed_max = native_max_dyn_smem.map_or(hw_max_dyn, |n| n.max(hw_max_dyn));
        match attr {
            CudaFuncAttribute::cudaFuncAttributeMaxDynamicSharedMemorySize => {
                if value < 0 || (value as usize) > allowed_max {
                    if trace_enabled() {
                        trace_log(
                            "cuda",
                            &format!(
                                "cudaFuncSetAttribute rejected MaxDynamicSharedMemorySize={value} for {name} (static_smem={static_smem}, max_dyn={allowed_max}, lds_limit={lds_limit}, isa={})",
                                ctx.device_info().isa
                            ),
                        );
                    }
                    return CudaErrorT::CudaErrorInvalidValue;
                }
                if let Err(rc) = crate::driver::driver_set_opted_in_dyn_smem(hfunc, value as usize)
                {
                    return map_cu_result(rc);
                }
            }
            CudaFuncAttribute::cudaFuncAttributePreferredSharedMemoryCarveout => {
                if !(-1..=100).contains(&value) {
                    return CudaErrorT::CudaErrorInvalidValue;
                }
            }
            CudaFuncAttribute::cudaFuncAttributeClusterDimMustBeSet
            | CudaFuncAttribute::cudaFuncAttributeRequiredClusterWidth
            | CudaFuncAttribute::cudaFuncAttributeRequiredClusterHeight
            | CudaFuncAttribute::cudaFuncAttributeRequiredClusterDepth
            | CudaFuncAttribute::cudaFuncAttributeNonPortableClusterSizeAllowed
            | CudaFuncAttribute::cudaFuncAttributeClusterSchedulingPolicyPreference => {
                if value < 0 {
                    return CudaErrorT::CudaErrorInvalidValue;
                }
            }
            CudaFuncAttribute::cudaFuncAttributeMax => {
                return CudaErrorT::CudaErrorInvalidValue;
            }
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaFuncGetAttributes(
    attr: *mut CudaFuncAttributes,
    func: *const c_void,
) -> CudaErrorT {
    rt_try(|| {
        if attr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let ctx = match ensure_runtime_ctx_arc() {
            Ok(c) => c,
            Err(e) => return e,
        };
        // GGML queries attributes before the first launch to check the
        // virtual SM for PDL. Preserve the PTX limit and use the actual
        // native private memory requirement for these two templates.
        if let Some(kernel) =
            direct_attention_template(func, &ctx).and_then(|_| ctx.registered_attention_kernel())
        {
            unsafe {
                *attr = CudaFuncAttributes {
                    localSizeBytes: kernel.metadata.private_segment_fixed_size as usize,
                    maxThreadsPerBlock: 128,
                    numRegs: 32,
                    ptxVersion: 80,
                    binaryVersion: 80,
                    maxDynamicSharedSizeBytes: ctx.device_info().features.lds_bytes_per_cu as c_int,
                    ..Default::default()
                };
            }
            return CudaErrorT::CudaSuccess;
        }
        let hfunc = match resolve_runtime_function(func, ctx.device_index()) {
            Ok(f) => f,
            Err(e) => return e,
        };
        let FunctionInfo {
            max_thr,
            static_smem,
            local_bytes,
            lds_limit,
            native_max_dyn_smem,
            opted_in_dyn_smem,
            ptx_arch,
            ..
        } = match driver_func_info(hfunc) {
            Ok(info) => info,
            Err(rc) => return map_cu_result(rc),
        };
        let hw_max_dyn = lds_limit.saturating_sub(static_smem as usize);
        let max_dyn = opted_in_dyn_smem
            .unwrap_or_else(|| native_max_dyn_smem.map_or(hw_max_dyn, |n| n.max(hw_max_dyn)));
        let out = CudaFuncAttributes {
            sharedSizeBytes: static_smem as usize,
            localSizeBytes: local_bytes as usize,
            maxThreadsPerBlock: max_thr as c_int,
            numRegs: 32,
            ptxVersion: ptx_arch.unwrap_or(80),
            binaryVersion: 80,
            maxDynamicSharedSizeBytes: max_dyn as c_int,
            ..Default::default()
        };
        unsafe {
            *attr = out;
        }
        CudaErrorT::CudaSuccess
    })
}

fn resolve_or_alloc_symbol(symbol: *const c_void) -> Result<(u64, usize), CudaErrorT> {
    if symbol.is_null() {
        return Err(CudaErrorT::CudaErrorInvalidValue);
    }
    let ctx = ensure_runtime_ctx_arc()?;
    let dev = ctx.device_index();
    let sym_key = symbol as usize;
    let size = {
        let reg = fatbin_registry().lock().expect("fatbin registry lock");
        let Some(&(_fid, _, sym_size)) = reg.vars.get(&sym_key) else {
            return Err(CudaErrorT::CudaErrorInvalidValue);
        };
        if let Some((dptr, weak_owner)) = reg.var_device_ptrs.get(&(sym_key, dev)) {
            if weak_owner.upgrade().is_some_and(|c| Arc::ptr_eq(&c, &ctx)) {
                return Ok((*dptr, sym_size));
            }
        }
        sym_size
    };

    let alloc_bytes = size.max(1);
    let dptr = ctx
        .alloc(alloc_bytes)
        .map_err(|e| map_cu_result(map_runtime_err(e)))?;
    let zero_rc = memset_impl(&ctx, dptr as *mut c_void, 0, alloc_bytes);
    if zero_rc != CudaErrorT::CudaSuccess {
        let _ = ctx.free(dptr);
        return Err(zero_rc);
    }

    let mut duplicate = false;
    let chosen = {
        let mut reg = fatbin_registry().lock().expect("fatbin registry lock");
        if !reg.vars.contains_key(&sym_key) {
            duplicate = true;
            None
        } else if let Some((existing, weak_owner)) = reg.var_device_ptrs.get(&(sym_key, dev)) {
            if weak_owner.upgrade().is_some_and(|c| Arc::ptr_eq(&c, &ctx)) {
                duplicate = true;
                Some(*existing)
            } else {
                reg.var_device_ptrs
                    .insert((sym_key, dev), (dptr, Arc::downgrade(&ctx)));
                Some(dptr)
            }
        } else {
            reg.var_device_ptrs
                .insert((sym_key, dev), (dptr, Arc::downgrade(&ctx)));
            Some(dptr)
        }
    };
    if duplicate {
        let _ = ctx.free(dptr);
    }
    match chosen {
        Some(ptr) => Ok((ptr, size)),
        None => Err(CudaErrorT::CudaErrorInvalidValue),
    }
}

#[no_mangle]
pub extern "C" fn cudaGetSymbolAddress(
    devPtr: *mut *mut c_void,
    symbol: *const c_void,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let (dptr, _) = match resolve_or_alloc_symbol(symbol) {
            Ok(v) => v,
            Err(e) => return e,
        };
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGetSymbolSize(size: *mut usize, symbol: *const c_void) -> CudaErrorT {
    rt_try(|| {
        if size.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let (_, sym_size) = match resolve_or_alloc_symbol(symbol) {
            Ok(v) => v,
            Err(e) => return e,
        };
        unsafe {
            *size = sym_size;
        }
        CudaErrorT::CudaSuccess
    })
}

fn memcpy_to_symbol_impl(
    symbol: *const c_void,
    src: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    let (dptr, sym_size) = match resolve_or_alloc_symbol(symbol) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(end) = offset.checked_add(count) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    if end > sym_size {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if src.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let Some(dst_addr) = (dptr as usize).checked_add(offset) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    let resolved_kind = match kind {
        CudaMemcpyKind::Default => {
            if is_device_ptr(src as u64).is_some() {
                CudaMemcpyKind::DeviceToDevice
            } else {
                CudaMemcpyKind::HostToDevice
            }
        }
        CudaMemcpyKind::HostToDevice | CudaMemcpyKind::DeviceToDevice => kind,
        _ => return CudaErrorT::CudaErrorInvalidValue,
    };
    memcpy_impl_with_stream(dst_addr as *mut c_void, src, count, resolved_kind, stream)
}

#[no_mangle]
pub extern "C" fn cudaMemcpyToSymbol(
    symbol: *const c_void,
    src: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| memcpy_to_symbol_impl(symbol, src, count, offset, kind, None))
}

#[no_mangle]
pub extern "C" fn cudaMemcpyToSymbolAsync(
    symbol: *const c_void,
    src: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy_to_symbol_impl(symbol, src, count, offset, kind, Some(stream))
    })
}

fn memcpy_from_symbol_impl(
    dst: *mut c_void,
    symbol: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: Option<CudaStreamT>,
) -> CudaErrorT {
    let (dptr, sym_size) = match resolve_or_alloc_symbol(symbol) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(end) = offset.checked_add(count) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    if end > sym_size {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    if count == 0 {
        return CudaErrorT::CudaSuccess;
    }
    if dst.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let Some(src_addr) = (dptr as usize).checked_add(offset) else {
        return CudaErrorT::CudaErrorInvalidValue;
    };
    let resolved_kind = match kind {
        CudaMemcpyKind::Default => {
            if is_device_ptr(dst as u64).is_some() {
                CudaMemcpyKind::DeviceToDevice
            } else {
                CudaMemcpyKind::DeviceToHost
            }
        }
        CudaMemcpyKind::DeviceToHost | CudaMemcpyKind::DeviceToDevice => kind,
        _ => return CudaErrorT::CudaErrorInvalidValue,
    };
    memcpy_impl_with_stream(
        dst,
        src_addr as *const c_void,
        count,
        resolved_kind,
        stream,
    )
}

#[no_mangle]
pub extern "C" fn cudaMemcpyFromSymbol(
    dst: *mut c_void,
    symbol: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
) -> CudaErrorT {
    rt_try(|| memcpy_from_symbol_impl(dst, symbol, count, offset, kind, None))
}

#[no_mangle]
pub extern "C" fn cudaMemcpyFromSymbolAsync(
    dst: *mut c_void,
    symbol: *const c_void,
    count: usize,
    offset: usize,
    kind: CudaMemcpyKind,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        memcpy_from_symbol_impl(dst, symbol, count, offset, kind, Some(stream))
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceCanAccessPeer(
    canAccessPeer: *mut c_int,
    device: c_int,
    peerDevice: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if canAccessPeer.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let count = rt.devices().len() as c_int;
        if device < 0 || device >= count || peerDevice < 0 || peerDevice >= count {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match rt.can_access_peer(device as usize, peerDevice as usize) {
            Ok(can) => {
                unsafe {
                    *canAccessPeer = c_int::from(can);
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceEnablePeerAccess(
    peerDevice: c_int,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if flags != 0 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let mut cur_dev: c_int = 0;
        let rc = cudaGetDevice(&mut cur_dev);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let count = rt.devices().len() as c_int;
        if peerDevice < 0 || peerDevice >= count || peerDevice == cur_dev {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if let Err(e) = ensure_initialized_and_context(cur_dev as usize) {
            return map_cu_result(e);
        }
        if let Err(e) = ensure_initialized_and_context(peerDevice as usize) {
            return map_cu_result(e);
        }
        match rt.enable_peer_access(cur_dev as usize, peerDevice as usize) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceDisablePeerAccess(peerDevice: c_int) -> CudaErrorT {
    rt_try(|| {
        let mut cur_dev: c_int = 0;
        let rc = cudaGetDevice(&mut cur_dev);
        if rc != CudaErrorT::CudaSuccess {
            return rc;
        }
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let count = rt.devices().len() as c_int;
        if peerDevice < 0 || peerDevice >= count || peerDevice == cur_dev {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match rt.disable_peer_access(cur_dev as usize, peerDevice as usize) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMemcpyPeer(
    dst: *mut c_void,
    dstDevice: c_int,
    src: *const c_void,
    srcDevice: c_int,
    count: usize,
) -> CudaErrorT {
    cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, core::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn cudaMemcpyPeerAsync(
    dst: *mut c_void,
    dstDevice: c_int,
    src: *const c_void,
    srcDevice: c_int,
    count: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        let rt = match get_or_init_runtime() {
            Ok(r) => r,
            Err(e) => return map_cu_result(e),
        };
        let num_devs = rt.devices().len() as c_int;
        if dstDevice < 0 || dstDevice >= num_devs || srcDevice < 0 || srcDevice >= num_devs {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if let Err(e) = validate_stream(stream as CUstream) {
            return map_cu_result(e);
        }
        if count == 0 {
            return CudaErrorT::CudaSuccess;
        }
        if dst.is_null() || src.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = crate::driver::reject_captured_peer_copy(stream as CUstream) {
            return map_cu_result(e);
        }
        let prev_dev = current_device_tls();
        let src_ctx = match ensure_initialized_and_context(srcDevice as usize) {
            Ok(c) => c,
            Err(e) => return map_cu_result(e),
        };
        let dst_ctx = match ensure_initialized_and_context(dstDevice as usize) {
            Ok(c) => c,
            Err(e) => return map_cu_result(e),
        };
        let _ = ensure_initialized_and_context(prev_dev as usize);
        if let Err(e) = src_ctx.synchronize().and_then(|_| dst_ctx.synchronize()) {
            return map_cu_result(map_runtime_err(e));
        }
        match rt.copy_peer(
            dstDevice as usize,
            dst as u64,
            srcDevice as usize,
            src as u64,
            count,
        ) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(map_runtime_err(e)),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaIpcGetMemHandle(
    handle: *mut CudaIpcMemHandleT,
    devPtr: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuIpcGetMemHandle(handle, devPtr as CUdeviceptr))
    })
}

#[no_mangle]
pub extern "C" fn cudaIpcOpenMemHandle(
    devPtr: *mut *mut c_void,
    handle: CudaIpcMemHandleT,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if devPtr.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        let mut dptr: CUdeviceptr = 0;
        let rc = cuIpcOpenMemHandle(&mut dptr, handle, flags);
        if rc != CUresult::CUDA_SUCCESS {
            return map_cu_result(rc);
        }
        unsafe {
            *devPtr = dptr as *mut c_void;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaIpcCloseMemHandle(devPtr: *mut c_void) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuIpcCloseMemHandle(devPtr as CUdeviceptr))
    })
}

#[no_mangle]
pub extern "C" fn cudaIpcGetEventHandle(
    handle: *mut CudaIpcEventHandleT,
    event: CudaEventT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuIpcGetEventHandle(handle, event as CUevent))
    })
}

#[no_mangle]
pub extern "C" fn cudaIpcOpenEventHandle(
    event: *mut CudaEventT,
    handle: CudaIpcEventHandleT,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(cuIpcOpenEventHandle(event as *mut CUevent, handle))
    })
}

#[no_mangle]
pub extern "C" fn __cudaInitModule(fatCubinHandle: *mut *mut c_void) -> c_char {
    if fatCubinHandle.is_null() {
        0
    } else {
        1
    }
}

#[no_mangle]
pub extern "C" fn __cudaGetKernel(
    funcPtr: *mut *const c_void,
    hostFunc: *const c_void,
) -> CudaErrorT {
    rt_try(|| {
        if funcPtr.is_null() || hostFunc.is_null() {
            return CudaErrorT::CudaErrorInvalidDeviceFunction;
        }
        let known = {
            let reg = fatbin_registry().lock().expect("fatbin registry lock");
            reg.functions.contains_key(&(hostFunc as usize))
        };
        if !known {
            return CudaErrorT::CudaErrorInvalidDeviceFunction;
        }
        unsafe {
            *funcPtr = hostFunc;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn __cudaLaunchKernel(
    func: *const c_void,
    gridDim: Dim3,
    blockDim: Dim3,
    args: *mut *mut c_void,
    sharedMem: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream)
}

#[no_mangle]
pub extern "C" fn __cudaLaunchKernel_ptsz(
    func: *const c_void,
    gridDim: Dim3,
    blockDim: Dim3,
    args: *mut *mut c_void,
    sharedMem: usize,
    stream: CudaStreamT,
) -> CudaErrorT {
    cudaLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream)
}

#[no_mangle]
pub extern "C" fn cudaGetDriverEntryPoint(
    symbol: *const c_char,
    funcPtr: *mut *mut c_void,
    flags: u64,
    driverStatus: *mut c_int,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        entry_point_result(cuGetProcAddress_v2(
            symbol,
            funcPtr,
            12080,
            flags,
            driverStatus,
        ))
    })
}

/// CUDA runtime semantics: an unknown driver symbol is reported via `driverStatus`
/// (`cudaDriverEntryPointSymbolNotFound`) with `cudaSuccess`, never as a sticky error.
fn entry_point_result(res: CUresult) -> CudaErrorT {
    match res {
        CUresult::CUDA_ERROR_NOT_FOUND => CudaErrorT::CudaSuccess,
        other => map_cu_result(other),
    }
}

#[no_mangle]
pub extern "C" fn cudaGetDriverEntryPointByVersion(
    symbol: *const c_char,
    funcPtr: *mut *mut c_void,
    cudaVersion: c_uint,
    flags: u64,
    driverStatus: *mut c_int,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        entry_point_result(cuGetProcAddress_v2(
            symbol,
            funcPtr,
            cudaVersion as c_int,
            flags,
            driverStatus,
        ))
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cudaLibraryLoadData(
    library: *mut *mut c_void,
    code: *const c_void,
    _jitOptions: *mut c_int,
    _jitOptionsValues: *mut *mut c_void,
    _numJitOptions: c_uint,
    _libraryOptions: *mut c_int,
    _libraryOptionsValues: *mut *mut c_void,
    _numLibraryOptions: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(crate::driver::cuLibraryLoadData(
            library,
            code,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            0,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            0,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaLibraryUnload(library: *mut c_void) -> CudaErrorT {
    rt_try(|| {
        if library.is_null() {
            return CudaErrorT::CudaSuccess;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(crate::driver::cuLibraryUnload(library))
    })
}

#[no_mangle]
pub extern "C" fn cudaLibraryGetKernel(
    pKernel: *mut *mut c_void,
    library: *mut c_void,
    name: *const c_char,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(crate::driver::cuLibraryGetKernel(pKernel, library, name))
    })
}

#[no_mangle]
pub extern "C" fn cudaLibraryGetModule(
    pMod: *mut *mut c_void,
    library: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(crate::driver::cuLibraryGetModule(pMod, library))
    })
}

pub type CudaHostFnT = Option<extern "C" fn(*mut c_void)>;
pub type CudaStreamCallbackT = Option<extern "C" fn(CudaStreamT, CudaErrorT, *mut c_void)>;

#[no_mangle]
pub extern "C" fn cudaLaunchHostFunc(
    stream: CudaStreamT,
    fn_cb: CudaHostFnT,
    userData: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        let Some(cb) = fn_cb else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let sync_rc = cudaStreamSynchronize(stream);
        if sync_rc != CudaErrorT::CudaSuccess {
            return sync_rc;
        }
        cb(userData);
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamGetPriority(
    hStream: CudaStreamT,
    priority: *mut c_int,
) -> CudaErrorT {
    rt_try(|| {
        if priority.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        match stream_get_priority_internal(hStream as CUstream) {
            Ok(p) => {
                unsafe {
                    *priority = p;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaStreamAddCallback(
    stream: CudaStreamT,
    callback: CudaStreamCallbackT,
    userData: *mut c_void,
    flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if flags != 0 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let Some(cb) = callback else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let sync_rc = cudaStreamSynchronize(stream);
        cb(stream, sync_rc, userData);
        sync_rc
    })
}

#[no_mangle]
pub extern "C" fn cudaEventRecordWithFlags(
    event: CudaEventT,
    stream: CudaStreamT,
    _flags: c_uint,
) -> CudaErrorT {
    cudaEventRecord(event, stream)
}

#[no_mangle]
pub extern "C" fn cudaOccupancyMaxActiveClusters(
    numClusters: *mut c_int,
    _func: *const c_void,
    launchConfig: *const CudaLaunchConfigT,
) -> CudaErrorT {
    rt_try(|| {
        if numClusters.is_null() || launchConfig.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            *numClusters = 1;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaProfilerStart() -> CudaErrorT {
    CudaErrorT::CudaSuccess
}

#[no_mangle]
pub extern "C" fn cudaProfilerStop() -> CudaErrorT {
    CudaErrorT::CudaSuccess
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cudaStreamGetCaptureInfo_v2(
    stream: CudaStreamT,
    captureStatus_out: *mut CudaStreamCaptureStatus,
    id_out: *mut u64,
    graph_out: *mut CudaGraphT,
    dependencies_out: *mut *const CudaGraphNodeT,
    numDependencies_out: *mut usize,
) -> CudaErrorT {
    rt_try(|| {
        if captureStatus_out.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        match stream_capture_info_internal(stream as CUstream) {
            Ok((status_raw, cap_id, graph_opt)) => {
                unsafe {
                    *captureStatus_out = match status_raw {
                        1 => CudaStreamCaptureStatus::cudaStreamCaptureStatusActive,
                        2 => CudaStreamCaptureStatus::cudaStreamCaptureStatusInvalidated,
                        _ => CudaStreamCaptureStatus::cudaStreamCaptureStatusNone,
                    };
                    if !id_out.is_null() {
                        *id_out = cap_id;
                    }
                    if !graph_out.is_null() {
                        *graph_out = graph_opt.unwrap_or(core::ptr::null_mut()) as CudaGraphT;
                    }
                    if !dependencies_out.is_null() {
                        *dependencies_out = core::ptr::null();
                    }
                    if !numDependencies_out.is_null() {
                        *numDependencies_out = 0;
                    }
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cudaStreamGetCaptureInfo_v3(
    stream: CudaStreamT,
    captureStatus_out: *mut CudaStreamCaptureStatus,
    id_out: *mut u64,
    graph_out: *mut CudaGraphT,
    dependencies_out: *mut *const CudaGraphNodeT,
    _edgeData_out: *mut *const c_void,
    numDependencies_out: *mut usize,
) -> CudaErrorT {
    cudaStreamGetCaptureInfo_v2(
        stream,
        captureStatus_out,
        id_out,
        graph_out,
        dependencies_out,
        numDependencies_out,
    )
}

#[no_mangle]
pub extern "C" fn cudaThreadExchangeStreamCaptureMode(
    mode: *mut CudaStreamCaptureMode,
) -> CudaErrorT {
    rt_try(|| {
        if mode.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let next = unsafe { *mode };
        if (next as c_uint) > 2 {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let prev = CAPTURE_MODE.replace(next);
        unsafe {
            *mode = prev;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphAddEventRecordNode(
    pGraphNode: *mut CudaGraphNodeT,
    graph: CudaGraphT,
    pDependencies: *const CudaGraphNodeT,
    numDependencies: usize,
    event: CudaEventT,
) -> CudaErrorT {
    rt_try(|| {
        if pGraphNode.is_null() || event.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        match graph_add_barrier_node_internal(
            graph as CUgraph,
            pDependencies as *const CUgraphNode,
            numDependencies,
        ) {
            Ok(n) => {
                unsafe {
                    *pGraphNode = n as CudaGraphNodeT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphAddEventWaitNode(
    pGraphNode: *mut CudaGraphNodeT,
    graph: CudaGraphT,
    pDependencies: *const CudaGraphNodeT,
    numDependencies: usize,
    event: CudaEventT,
) -> CudaErrorT {
    rt_try(|| {
        if pGraphNode.is_null() || event.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        match graph_add_barrier_node_internal(
            graph as CUgraph,
            pDependencies as *const CUgraphNode,
            numDependencies,
        ) {
            Ok(n) => {
                unsafe {
                    *pGraphNode = n as CudaGraphNodeT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphAddMemcpyNode(
    pGraphNode: *mut CudaGraphNodeT,
    graph: CudaGraphT,
    pDependencies: *const CudaGraphNodeT,
    numDependencies: usize,
    pCopyParams: *const CudaMemcpy3DParms,
) -> CudaErrorT {
    rt_try(|| {
        if pGraphNode.is_null() || pCopyParams.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let p = unsafe { &*pCopyParams };
        let h = p.extent.height.max(1);
        let d = p.extent.depth.max(1);
        let len = p.extent.width.saturating_mul(h).saturating_mul(d);
        match graph_add_memcpy_node_internal(
            graph as CUgraph,
            pDependencies as *const CUgraphNode,
            numDependencies,
            p.dstPtr.ptr as u64,
            p.srcPtr.ptr as u64,
            len,
            p.kind,
        ) {
            Ok(n) => {
                unsafe {
                    *pGraphNode = n as CudaGraphNodeT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphAddMemsetNode(
    pGraphNode: *mut CudaGraphNodeT,
    graph: CudaGraphT,
    pDependencies: *const CudaGraphNodeT,
    numDependencies: usize,
    pMemsetParams: *const CudaMemsetParams,
) -> CudaErrorT {
    rt_try(|| {
        if pGraphNode.is_null() || pMemsetParams.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let p = unsafe { &*pMemsetParams };
        let count = p.width.saturating_mul(p.height.max(1));
        match graph_add_memset_node_internal(
            graph as CUgraph,
            pDependencies as *const CUgraphNode,
            numDependencies,
            p.dst as u64,
            p.value,
            p.elementSize.max(1),
            count,
        ) {
            Ok(n) => {
                unsafe {
                    *pGraphNode = n as CudaGraphNodeT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphNodeGetDependencies(
    node: CudaGraphNodeT,
    pDependencies: *mut CudaGraphNodeT,
    pNumDependencies: *mut usize,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        match graph_node_get_dependencies_internal(
            node as CUgraphNode,
            pDependencies as *mut CUgraphNode,
            pNumDependencies,
        ) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphDebugDotPrint(
    graph: CudaGraphT,
    path: *const c_char,
    _flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if path.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let Ok(path_str) = (unsafe { CStr::from_ptr(path) }).to_str() else {
            return CudaErrorT::CudaErrorInvalidValue;
        };
        let n_nodes = match graph_node_count_for_dot(graph as CUgraph) {
            Ok(n) => n,
            Err(e) => return map_cu_result(e),
        };
        let mut dot = String::from("digraph AmdaCudaGraph {\n");
        for i in 0..n_nodes {
            dot.push_str(&format!("  n{i} [label=\"node_{i}\"];\n"));
        }
        dot.push_str("}\n");
        if std::fs::write(path_str, dot).is_err() {
            return CudaErrorT::CudaErrorUnknown;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaMemPoolCreate(
    memPool: *mut CudaMemPoolT,
    poolProps: *const CudaMemPoolProps,
) -> CudaErrorT {
    rt_try(|| {
        if memPool.is_null() || poolProps.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let props = unsafe { &*poolProps };
        if props.location.id < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match mem_pool_create_internal(props.location.id as usize) {
            Ok(p) => {
                unsafe {
                    *memPool = p as CudaMemPoolT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMemPoolDestroy(memPool: CudaMemPoolT) -> CudaErrorT {
    rt_try(|| match mem_pool_destroy_internal(memPool as CUmemoryPool) {
        Ok(()) => CudaErrorT::CudaSuccess,
        Err(e) => map_cu_result(e),
    })
}

#[no_mangle]
pub extern "C" fn cudaMemPoolSetAttribute(
    memPool: CudaMemPoolT,
    attr: c_int,
    value: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if value.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        let v = unsafe { *(value as *const u64) };
        match mem_pool_set_attr_internal(memPool as CUmemoryPool, attr, v) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMemPoolGetAttribute(
    memPool: CudaMemPoolT,
    attr: c_int,
    value: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if value.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        match mem_pool_get_attr_internal(memPool as CUmemoryPool, attr) {
            Ok(v) => {
                unsafe {
                    *(value as *mut u64) = v;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetDefaultMemPool(
    memPool: *mut CudaMemPoolT,
    device: c_int,
) -> CudaErrorT {
    rt_try(|| {
        if memPool.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match mem_pool_get_or_init_default(device as usize) {
            Ok(p) => {
                unsafe {
                    *memPool = p as CudaMemPoolT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetMemPool(memPool: *mut CudaMemPoolT, device: c_int) -> CudaErrorT {
    rt_try(|| {
        if memPool.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match device_get_mem_pool_internal(device as usize) {
            Ok(p) => {
                unsafe {
                    *memPool = p as CudaMemPoolT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSetMemPool(device: c_int, memPool: CudaMemPoolT) -> CudaErrorT {
    rt_try(|| {
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        match device_set_mem_pool_internal(device as usize, memPool as CUmemoryPool) {
            Ok(()) => CudaErrorT::CudaSuccess,
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaMallocFromPoolAsync(
    ptr: *mut *mut c_void,
    size: usize,
    memPool: CudaMemPoolT,
    stream: CudaStreamT,
) -> CudaErrorT {
    rt_try(|| {
        if memPool.is_null() {
            return CudaErrorT::CudaErrorInvalidResourceHandle;
        }
        cudaMallocAsync(ptr, size, stream)
    })
}

#[no_mangle]
pub extern "C" fn cudaMemPoolSetAccess(
    memPool: CudaMemPoolT,
    _descList: *const crate::types::CUmemAccessDesc,
    _count: usize,
) -> CudaErrorT {
    rt_try(|| {
        if memPool.is_null() {
            return CudaErrorT::CudaErrorInvalidResourceHandle;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaMemPoolTrimTo(
    memPool: CudaMemPoolT,
    _minBytesToKeep: usize,
) -> CudaErrorT {
    rt_try(|| {
        if memPool.is_null() {
            return CudaErrorT::CudaErrorInvalidResourceHandle;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceGetGraphMemAttribute(
    device: c_int,
    _attr: c_int,
    value: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if value.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            *(value as *mut usize) = 0;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaDeviceSetGraphMemAttribute(
    device: c_int,
    _attr: c_int,
    value: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if device < 0 {
            return CudaErrorT::CudaErrorInvalidDevice;
        }
        if value.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cudaStreamBeginCaptureToGraph(
    stream: CudaStreamT,
    _graph: CudaGraphT,
    _dependencies: *const CudaGraphNodeT,
    _dependencyData: *const c_void,
    _numDependencies: usize,
    mode: CudaStreamCaptureMode,
) -> CudaErrorT {
    cudaStreamBeginCapture(stream, mode)
}

#[no_mangle]
pub extern "C" fn cudaStreamGetCaptureInfo(
    stream: CudaStreamT,
    pCaptureStatus: *mut CudaStreamCaptureStatus,
    pId: *mut u64,
) -> CudaErrorT {
    cudaStreamGetCaptureInfo_v2(
        stream,
        pCaptureStatus,
        pId,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    )
}

#[no_mangle]
pub extern "C" fn cudaStreamUpdateCaptureDependencies(
    stream: CudaStreamT,
    _dependencies: *mut CudaGraphNodeT,
    _numDependencies: usize,
    _flags: c_uint,
) -> CudaErrorT {
    rt_try(|| map_cu_result(validate_stream(stream as CUstream).err().unwrap_or(CUresult::CUDA_SUCCESS)))
}

#[no_mangle]
pub extern "C" fn cudaGraphAddNode(
    pGraphNode: *mut CudaGraphNodeT,
    graph: CudaGraphT,
    pDependencies: *const CudaGraphNodeT,
    _dependencyData: *const c_void,
    numDependencies: usize,
    _nodeParams: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if pGraphNode.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        match graph_add_barrier_node_internal(
            graph as CUgraph,
            pDependencies as *const CUgraphNode,
            numDependencies,
        ) {
            Ok(n) => {
                unsafe {
                    *pGraphNode = n as CudaGraphNodeT;
                }
                CudaErrorT::CudaSuccess
            }
            Err(e) => map_cu_result(e),
        }
    })
}

#[no_mangle]
pub extern "C" fn cudaGraphConditionalHandleCreate(
    pHandle_out: *mut u64,
    graph: CudaGraphT,
    _ctx: *mut c_void,
    defaultLaunchValue: c_uint,
    _flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if pHandle_out.is_null() || graph.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            *pHandle_out = u64::from(defaultLaunchValue).max(1);
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaUserObjectCreate(
    object_out: *mut *mut c_void,
    ptr: *mut c_void,
    _destroy: *const c_void,
    _initialRefcount: c_uint,
    _flags: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if object_out.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            *object_out = if ptr.is_null() {
                std::ptr::dangling_mut::<c_void>()
            } else {
                ptr
            };
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaUserObjectRelease(_object: *mut c_void, _count: c_uint) -> CudaErrorT {
    CudaErrorT::CudaSuccess
}

#[no_mangle]
pub extern "C" fn cudaGraphRetainUserObject(
    _graph: CudaGraphT,
    _object: *mut c_void,
    _count: c_uint,
    _flags: c_uint,
) -> CudaErrorT {
    CudaErrorT::CudaSuccess
}

#[no_mangle]
pub extern "C" fn cudaKernelSetAttributeForDevice(
    kernel: *const c_void,
    attr: c_int,
    val: c_int,
    _device: c_int,
) -> CudaErrorT {
    if kernel.is_null() {
        return CudaErrorT::CudaErrorInvalidValue;
    }
    let _ = (attr, val);
    CudaErrorT::CudaSuccess
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn cudaLibraryLoadFromFile(
    library: *mut *mut c_void,
    fileName: *const c_char,
    jitOptions: *mut c_int,
    jitOptionsValues: *mut *mut c_void,
    numJitOptions: c_uint,
    libraryOptions: *mut c_int,
    libraryOptionValues: *mut *mut c_void,
    numLibraryOptions: c_uint,
) -> CudaErrorT {
    rt_try(|| {
        if let Err(e) = ensure_runtime_ctx() {
            return e;
        }
        map_cu_result(crate::driver::cuLibraryLoadFromFile(
            library,
            fileName,
            jitOptions,
            jitOptionsValues,
            numJitOptions,
            libraryOptions,
            libraryOptionValues,
            numLibraryOptions,
        ))
    })
}

#[no_mangle]
pub extern "C" fn cudaLibraryGetKernelCount(
    count: *mut c_uint,
    library: *mut c_void,
) -> CudaErrorT {
    rt_try(|| {
        if count.is_null() || library.is_null() {
            return CudaErrorT::CudaErrorInvalidValue;
        }
        unsafe {
            *count = 0;
        }
        CudaErrorT::CudaSuccess
    })
}

#[no_mangle]
pub extern "C" fn cudaLibraryGetGlobal(
    _dptr: *mut *mut c_void,
    _library: *mut c_void,
    _symbolName: *const c_char,
) -> CudaErrorT {
    CudaErrorT::CudaErrorNotSupported
}

#[no_mangle]
pub extern "C" fn cudaLibraryGetManaged(
    _dptr: *mut *mut c_void,
    _library: *mut c_void,
    _symbolName: *const c_char,
) -> CudaErrorT {
    CudaErrorT::CudaErrorNotSupported
}

#[no_mangle]
pub extern "C" fn cudaLibraryGetUnifiedFunction(
    fptr: *mut *mut c_void,
    library: *mut c_void,
    symbolName: *const c_char,
) -> CudaErrorT {
    cudaLibraryGetKernel(fptr, library, symbolName)
}

#[cfg(all(target_os = "linux", not(test)))]
include!(concat!(env!("OUT_DIR"), "/symver.rs"));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_get_device_properties_v13_does_not_overflow_canary() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        #[repr(C)]
        struct GuardedProp13 {
            prop: CudaDeviceProp13,
            canary: [u8; 32],
        }

        let mut guard = GuardedProp13 {
            prop: CudaDeviceProp13::default(),
            canary: [0xA5; 32],
        };

        assert_eq!(
            cudaGetDeviceProperties_v13(&mut guard.prop, 0),
            CudaErrorT::CudaSuccess
        );
        assert!(guard.prop.totalGlobalMem > 0);
        assert!(guard.prop.multiProcessorCount > 0);
        assert!(guard.prop.warpSize > 0);
        assert!(guard.prop.sharedMemPerBlock > 0);
        assert_eq!(guard.prop.major, 8);
        assert_eq!(guard.prop.minor, 9);
        assert_eq!(guard.canary, [0xA5; 32]);

        let mut prop_v2 = CudaDeviceProp13::default();
        assert_eq!(
            cudaGetDeviceProperties_v2_v13(&mut prop_v2, 0),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(prop_v2.totalGlobalMem, guard.prop.totalGlobalMem);
        assert_eq!(prop_v2.multiProcessorCount, guard.prop.multiProcessorCount);
        assert_eq!(
            cudaGetDeviceProperties_v13(core::ptr::null_mut(), 0),
            CudaErrorT::CudaErrorInvalidValue
        );
        assert_eq!(
            cudaGetDeviceProperties_v13(&mut guard.prop, -1),
            CudaErrorT::CudaErrorInvalidDevice
        );
    }

    #[test]
    fn m10a_vmm_mempool_graph_ipc_and_cuda13_entry_points() {
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::types::{
            CUmemAllocationGranularity_flags, CUmemAllocationHandleType, CUmemAllocationProp,
            CUmemAllocationPropAllocFlags, CUmemAllocationType, CUmemLocation, CUmemLocationType,
            CudaMemPoolProps, CudaMemPoolT,
        };
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);

        // 1. Default sm_89 capability
        let mut prop = CudaDeviceProp::default();
        assert_eq!(cudaGetDeviceProperties(&mut prop, 0), CudaErrorT::CudaSuccess);
        assert_eq!((prop.major, prop.minor), (8, 9));

        // 2. VMM 2 MiB recommended granularity + POSIX FD handle create/retain/get_access
        let alloc_prop = CUmemAllocationProp {
            type_: CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes:
                CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            location: CUmemLocation {
                type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                id: 0,
            },
            win32HandleMetaData: core::ptr::null_mut(),
            allocFlags: CUmemAllocationPropAllocFlags::default(),
        };
        let mut min_gran = 0usize;
        let mut rec_gran = 0usize;
        assert_eq!(
            crate::driver::cuMemGetAllocationGranularity(
                &mut min_gran,
                &alloc_prop,
                CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            crate::driver::cuMemGetAllocationGranularity(
                &mut rec_gran,
                &alloc_prop,
                CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(min_gran, amda_runtime::VMM_GRANULARITY);
        assert_eq!(rec_gran, 2 * 1024 * 1024);

        let mut va: CUdeviceptr = 0;
        assert_eq!(
            crate::driver::cuMemAddressReserve(&mut va, 2 * min_gran, 0, 0, 0),
            CUresult::CUDA_SUCCESS
        );
        let mut phys_h = 0u64;
        assert_eq!(
            crate::driver::cuMemCreate(&mut phys_h, 2 * min_gran, &alloc_prop, 0),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            crate::driver::cuMemMap(va, 2 * min_gran, 0, phys_h, 0),
            CUresult::CUDA_SUCCESS
        );
        let desc = crate::types::CUmemAccessDesc {
            location: alloc_prop.location,
            flags: crate::types::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        assert_eq!(
            crate::driver::cuMemSetAccess(va, 2 * min_gran, &desc, 1),
            CUresult::CUDA_SUCCESS
        );
        let mut access_out = 0u64;
        assert_eq!(
            crate::driver::cuMemGetAccess(&mut access_out, &alloc_prop.location, va),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            access_out,
            crate::types::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE as u64
        );
        let mut retained = 0u64;
        assert_eq!(
            crate::driver::cuMemRetainAllocationHandle(&mut retained, va as *mut c_void),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(retained, phys_h);
        // Partial unmap first half cleanly
        assert_eq!(
            crate::driver::cuMemUnmap(va, min_gran),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            crate::driver::cuMemUnmap(va + min_gran as u64, min_gran),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(
            crate::driver::cuMemAddressFree(va, 2 * min_gran),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(crate::driver::cuMemRelease(retained), CUresult::CUDA_SUCCESS);
        assert_eq!(crate::driver::cuMemRelease(phys_h), CUresult::CUDA_SUCCESS);

        // 3. MemPool lifecycle
        let mut def_pool: CudaMemPoolT = core::ptr::null_mut();
        assert_eq!(cudaDeviceGetDefaultMemPool(&mut def_pool, 0), CudaErrorT::CudaSuccess);
        let mut custom_pool: CudaMemPoolT = core::ptr::null_mut();
        let pool_props = CudaMemPoolProps {
            allocType: CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
            handleTypes: CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
            location: alloc_prop.location,
            win32SecurityAttributes: core::ptr::null_mut(),
            maxSize: 0,
            reserved: [0; 56],
        };
        assert_eq!(cudaMemPoolCreate(&mut custom_pool, &pool_props), CudaErrorT::CudaSuccess);
        let mut thresh = 4096u64;
        assert_eq!(
            cudaMemPoolSetAttribute(custom_pool, 4, &mut thresh as *mut u64 as *mut c_void),
            CudaErrorT::CudaSuccess
        );
        let mut read_thresh = 0u64;
        assert_eq!(
            cudaMemPoolGetAttribute(custom_pool, 4, &mut read_thresh as *mut u64 as *mut c_void),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(read_thresh, 4096);
        assert_eq!(cudaDeviceSetMemPool(0, custom_pool), CudaErrorT::CudaSuccess);
        let mut cur_pool: CudaMemPoolT = core::ptr::null_mut();
        assert_eq!(cudaDeviceGetMemPool(&mut cur_pool, 0), CudaErrorT::CudaSuccess);
        assert_eq!(cur_pool, custom_pool);
        assert_eq!(cudaMemPoolDestroy(custom_pool), CudaErrorT::CudaSuccess);

        // 4. Graph dependencies & capture mode exchange
        let mut g: CudaGraphT = core::ptr::null_mut();
        assert_eq!(cudaGraphCreate(&mut g, 0), CudaErrorT::CudaSuccess);
        let mut ev: CudaEventT = core::ptr::null_mut();
        assert_eq!(cudaEventCreate(&mut ev), CudaErrorT::CudaSuccess);
        let mut n1: CudaGraphNodeT = core::ptr::null_mut();
        let mut n2: CudaGraphNodeT = core::ptr::null_mut();
        assert_eq!(
            cudaGraphAddEventRecordNode(&mut n1, g, core::ptr::null(), 0, ev),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(
            cudaGraphAddEventWaitNode(&mut n2, g, &n1, 1, ev),
            CudaErrorT::CudaSuccess
        );
        let mut dep_buf: CudaGraphNodeT = core::ptr::null_mut();
        let mut dep_count = 1usize;
        assert_eq!(
            cudaGraphNodeGetDependencies(n2, &mut dep_buf, &mut dep_count),
            CudaErrorT::CudaSuccess
        );
        assert_eq!(dep_count, 1);
        assert_eq!(dep_buf, n1);
        assert_eq!(cudaEventDestroy(ev), CudaErrorT::CudaSuccess);
        assert_eq!(cudaGraphDestroy(g), CudaErrorT::CudaSuccess);

        let mut mode = CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed;
        assert_eq!(cudaThreadExchangeStreamCaptureMode(&mut mode), CudaErrorT::CudaSuccess);
        assert_eq!(mode, CudaStreamCaptureMode::cudaStreamCaptureModeGlobal);
        assert_eq!(cudaThreadExchangeStreamCaptureMode(&mut mode), CudaErrorT::CudaSuccess);
        assert_eq!(mode, CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed);

        // 5. Driver entry point resolution & IPC mem handle roundtrip
        let mut pfn: *mut c_void = core::ptr::null_mut();
        let mut status: c_int = -1;
        let sym = CString::new("cuMemRetainAllocationHandle").unwrap();
        assert_eq!(
            cudaGetDriverEntryPointByVersion(sym.as_ptr(), &mut pfn, 13000, 0, &mut status),
            CudaErrorT::CudaSuccess
        );
        assert!(!pfn.is_null());
        assert_eq!(status, 0);

        let mut dev_ptr: *mut c_void = core::ptr::null_mut();
        assert_eq!(cudaMalloc(&mut dev_ptr, 4096), CudaErrorT::CudaSuccess);
        let mut ipc_h = CudaIpcMemHandleT::default();
        assert_eq!(cudaIpcGetMemHandle(&mut ipc_h, dev_ptr), CudaErrorT::CudaSuccess);
        let mut opened_ptr: *mut c_void = core::ptr::null_mut();
        assert_eq!(cudaIpcOpenMemHandle(&mut opened_ptr, ipc_h, 1), CudaErrorT::CudaSuccess);
        assert!(!opened_ptr.is_null());
        assert_eq!(cudaIpcCloseMemHandle(opened_ptr), CudaErrorT::CudaSuccess);
        assert_eq!(cudaFree(dev_ptr), CudaErrorT::CudaSuccess);
    }

    #[test]
    fn inversek2j_zero_byte_cuda_malloc_succeeds_while_driver_rejects() {
        assert_eq!(
            cudaMalloc(core::ptr::null_mut(), 0),
            CudaErrorT::CudaErrorInvalidValue
        );

        let sentinel = 0xDEAD_BEEFusize as *mut c_void;
        let mut p: *mut c_void = sentinel;
        assert_eq!(cudaMalloc(&mut p, 0), CudaErrorT::CudaSuccess);
        assert!(p.is_null(), "cudaMalloc(&p, 0) must set *p = null");

        let mut p_async: *mut c_void = sentinel;
        assert_eq!(
            cudaMallocAsync(&mut p_async, 0, core::ptr::null_mut()),
            CudaErrorT::CudaSuccess
        );
        assert!(p_async.is_null(), "cudaMallocAsync(&p, 0, 0) must set *p = null");

        let mut p_bad: *mut c_void = sentinel;
        assert_ne!(
            cudaMallocAsync(&mut p_bad, 0, 0x1234_5678usize as CudaStreamT),
            CudaErrorT::CudaSuccess
        );

        let mut dptr: CUdeviceptr = 0;
        assert_eq!(
            cuMemAlloc_v2(&mut dptr, 0),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
    }

    #[test]
    fn track2_smem_attribute_and_occupancy_reject_uncovered_over_64k() {
        use crate::driver::{
            cuCtxCreate_v2, cuCtxDestroy_v2, cuDeviceGet, cuFuncGetAttribute, cuFuncSetAttribute,
            cuInit, cuModuleGetFunction, cuModuleLoadData, cuModuleUnload,
            cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
        };
        use crate::types::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
        let _guard = crate::CUDA_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut dev: crate::types::CUdevice = 0;
        assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
        let mut ctx: crate::types::CUcontext = core::ptr::null_mut();
        assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);
        let ptx = CString::new(
            ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry plain_k(.param .u64 p) { ret; }\n",
        )
        .unwrap();
        let mut hmod: CUmodule = core::ptr::null_mut();
        assert_eq!(
            cuModuleLoadData(&mut hmod, ptx.as_ptr() as *const c_void),
            CUresult::CUDA_SUCCESS
        );
        let kname = CString::new("plain_k").unwrap();
        let mut hfunc: CUfunction = core::ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut hfunc, hmod, kname.as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        // Uncovered kernel must reject > 64 KiB dynamic smem and report 0 occupancy.
        let over = 96 * 1024;
        assert_eq!(
            cuFuncSetAttribute(
                hfunc,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                over as c_int
            ),
            CUresult::CUDA_ERROR_INVALID_VALUE
        );
        let mut blocks: c_int = -1;
        assert_eq!(
            cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                &mut blocks,
                hfunc,
                256,
                over,
                0
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(blocks, 0);

        // Within hardware limit must succeed and persist opted_in_dyn_smem.
        let ok_smem = 32 * 1024;
        assert_eq!(
            cuFuncSetAttribute(
                hfunc,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                ok_smem
            ),
            CUresult::CUDA_SUCCESS
        );
        let mut queried: c_int = 0;
        assert_eq!(
            cuFuncGetAttribute(
                &mut queried,
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                hfunc
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(queried, ok_smem);
        assert_eq!(cuModuleUnload(hmod), CUresult::CUDA_SUCCESS);
        assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
    }
}

