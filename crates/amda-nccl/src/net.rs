//! Optional external inter-node transport plugin ABI (`AmdaNcclNetPluginV1`).
//!
//! Keeps `amda-nccl` focused on Apache-2.0 single-node xGMI4/PCIe collectives
//! while letting out-of-tree plugins (such as `libamda_fleet_nccl.so`) attach
//! multi-node RoCEv2/InfiniBand RDMA transports without redefining `libnccl.so.2`.
//!
//! Discovery order:
//! 1. In-process registration via [`register_nccl_net_plugin_v1`] or
//!    [`register_nccl_external_transport`].
//! 2. `AMDA_NCCL_NET_PLUGIN`: `"0"` / `"off"` / `"none"` disables discovery;
//!    any other non-empty path is `dlopen`'d strictly (failing on missing file
//!    or ABI mismatch).
//! 3. Default silent probe for `libamda_fleet_nccl.so` on the dynamic loader
//!    search path (zero overhead and zero warnings when absent).

use core::ffi::{c_char, c_int, c_void, CStr};
use std::cell::RefCell;
use std::ffi::CString;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::{
    acquire_net_mr, CollectiveKind, CudaStreamT, NcclCudaDispatchTable, NcclResultT, NcclUniqueId,
    RankSubmission, SavedDeviceGuard, CUDA_MEMCPY_DEVICE_TO_DEVICE, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_SUCCESS, NCCL_UNIQUE_ID_BYTES,
};

/// Current C ABI version for [`AmdaNcclNetPluginV1`].
pub const AMDA_NCCL_NET_ABI_V1: u32 = 1;

/// Symbol exported by external transport plugin shared libraries.
pub const AMDA_NCCL_NET_PLUGIN_SYMBOL: &CStr = c"amda_nccl_net_plugin_v1";

/// Default shared library name probed when `AMDA_NCCL_NET_PLUGIN` is unset.
pub const DEFAULT_NET_PLUGIN_LIB: &CStr = c"libamda_fleet_nccl.so";

/// DMA-BUF backing metadata for a device buffer (possibly slab-suballocated).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmdaDmabufSlice {
    pub fd: c_int,
    pub offset: usize,
    pub bo_size: usize,
}

/// Versioned C plugin vtable exported by `libamda_fleet_nccl.so` via
/// `extern "C" fn amda_nccl_net_plugin_v1() -> *const AmdaNcclNetPluginV1`.
///
/// Every status-returning function returns a raw `c_int` matching `NcclResultT`
/// (`0 = ncclSuccess`, `2 = ncclSystemError`, `4 = ncclInvalidArgument`,
/// `6 = ncclRemoteError`, `7 = ncclInProgress`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AmdaNcclNetPluginV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub name: extern "C" fn() -> *const c_char,
    pub claims_comm: extern "C" fn(unique_id: *const u8, rank: usize, nranks: usize) -> c_int,
    pub init_comm: extern "C" fn(
        unique_id: *const u8,
        rank: usize,
        nranks: usize,
        cuda_dev: c_int,
        out_comm: *mut *mut c_void,
    ) -> c_int,
    pub close_comm: extern "C" fn(comm: *mut c_void) -> c_int,
    pub reg_mr: extern "C" fn(
        comm: *mut c_void,
        ptr: *mut c_void,
        len: usize,
        dmabuf: *const AmdaDmabufSlice,
        out_mr: *mut usize,
    ) -> c_int,
    pub dereg_mr: extern "C" fn(comm: *mut c_void, mr: usize) -> c_int,
    pub isend: extern "C" fn(
        comm: *mut c_void,
        peer_rank: usize,
        ptr: *const c_void,
        len: usize,
        mr: usize,
        tag: u32,
        out_req: *mut usize,
    ) -> c_int,
    pub irecv: extern "C" fn(
        comm: *mut c_void,
        peer_rank: usize,
        ptr: *mut c_void,
        len: usize,
        mr: usize,
        tag: u32,
        out_req: *mut usize,
    ) -> c_int,
    pub poll: extern "C" fn(
        comm: *mut c_void,
        req: usize,
        out_done: *mut c_int,
        out_bytes: *mut usize,
    ) -> c_int,
    pub last_error: extern "C" fn(comm: *mut c_void) -> *const c_char,
}

unsafe impl Send for AmdaNcclNetPluginV1 {}
unsafe impl Sync for AmdaNcclNetPluginV1 {}

/// Opaque handle to a registered send/receive memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetMrHandle(pub usize);

/// Opaque handle to an in-flight asynchronous Send or Recv request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetRequest(pub usize);

/// Result of polling an in-flight request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetPoll {
    Pending,
    Complete { bytes: usize },
}

/// Safe Rust per-communicator trait adapted onto [`AmdaNcclNetPluginV1`].
pub trait NcclExternalComm: Send + Sync {
    fn reg_mr(
        &self,
        ptr: *mut c_void,
        len: usize,
        dmabuf: Option<AmdaDmabufSlice>,
    ) -> Result<NetMrHandle, NcclResultT>;
    fn dereg_mr(&self, mr: NetMrHandle) -> Result<(), NcclResultT>;
    fn isend(
        &self,
        peer_rank: usize,
        ptr: *const c_void,
        len: usize,
        mr: NetMrHandle,
        tag: u32,
    ) -> Result<NetRequest, NcclResultT>;
    fn irecv(
        &self,
        peer_rank: usize,
        ptr: *mut c_void,
        len: usize,
        mr: NetMrHandle,
        tag: u32,
    ) -> Result<NetRequest, NcclResultT>;
    fn poll(&self, req: NetRequest) -> Result<NetPoll, NcclResultT>;
    fn last_error(&self) -> Option<&str> {
        None
    }
}

/// Safe Rust transport factory adapted onto [`AmdaNcclNetPluginV1`].
pub trait NcclExternalTransport: Send + Sync {
    fn name(&self) -> &'static str;
    fn claims_comm(&self, unique_id: &[u8; NCCL_UNIQUE_ID_BYTES], rank: usize, nranks: usize)
        -> bool;
    fn init_comm(
        &self,
        unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
        rank: usize,
        nranks: usize,
        cuda_dev: c_int,
    ) -> Result<Box<dyn NcclExternalComm>, NcclResultT>;
}

/// Converts a raw plugin `c_int` status into [`NcclResultT`], mapping unknown
/// discriminants safely to `ncclInternalError`.
pub fn net_result_from_raw(code: c_int) -> NcclResultT {
    match code {
        0 => NcclResultT::ncclSuccess,
        1 => NcclResultT::ncclUnhandledCudaError,
        2 => NcclResultT::ncclSystemError,
        3 => NcclResultT::ncclInternalError,
        4 => NcclResultT::ncclInvalidArgument,
        5 => NcclResultT::ncclInvalidUsage,
        6 => NcclResultT::ncclRemoteError,
        7 => NcclResultT::ncclInProgress,
        _ => NcclResultT::ncclInternalError,
    }
}

/// Validates a plugin vtable header before invoking any callback.
pub fn validate_plugin_vtable(plugin: &AmdaNcclNetPluginV1) -> Result<(), NcclResultT> {
    if plugin.abi_version != AMDA_NCCL_NET_ABI_V1
        || (plugin.struct_size as usize) < core::mem::size_of::<AmdaNcclNetPluginV1>()
    {
        return Err(NcclResultT::ncclSystemError);
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PluginDiscoveryMode {
    Disabled,
    ExplicitPath(String),
    Auto,
}

pub(crate) fn parse_plugin_discovery_mode(raw: Option<&str>) -> PluginDiscoveryMode {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return PluginDiscoveryMode::Auto;
    };
    if matches!(val.to_ascii_lowercase().as_str(), "0" | "off" | "none") {
        PluginDiscoveryMode::Disabled
    } else {
        PluginDiscoveryMode::ExplicitPath(val.to_string())
    }
}

static REGISTERED_PLUGIN: OnceLock<&'static AmdaNcclNetPluginV1> = OnceLock::new();
static RUST_TRANSPORT: OnceLock<&'static dyn NcclExternalTransport> = OnceLock::new();
static RUST_PLUGIN_NAME: OnceLock<CString> = OnceLock::new();
static RUST_VTABLE: OnceLock<AmdaNcclNetPluginV1> = OnceLock::new();
static DL_PLUGIN: OnceLock<Result<Option<&'static AmdaNcclNetPluginV1>, NcclResultT>> =
    OnceLock::new();

thread_local! {
    static LAST_NET_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static RUST_ADAPTER_LAST_ERR: RefCell<CString> = RefCell::new(CString::default());
}

pub(crate) fn set_last_net_error(msg: &str) {
    let sanitized = msg.replace('\0', " ");
    if let Ok(cs) = CString::new(sanitized) {
        LAST_NET_ERROR.with(|slot| {
            *slot.borrow_mut() = cs;
        });
    }
}

pub(crate) fn get_last_net_error_ptr() -> *const c_char {
    LAST_NET_ERROR.with(|slot| {
        // Keep the CString alive inside thread-local storage until overwritten.
        slot.borrow().as_ptr()
    })
}

/// Registers an in-process C vtable plugin before `ncclCommInitRank`.
///
/// Returns `false` if a plugin was already registered or if its ABI header is invalid.
pub fn register_nccl_net_plugin_v1(plugin: &'static AmdaNcclNetPluginV1) -> bool {
    if validate_plugin_vtable(plugin).is_err() {
        return false;
    }
    REGISTERED_PLUGIN.set(plugin).is_ok()
}

struct RustCommBox {
    inner: Box<dyn NcclExternalComm>,
    last_err: Mutex<CString>,
}

impl RustCommBox {
    fn capture_err(&self) {
        if let Some(msg) = self.inner.last_error() {
            if let Ok(cs) = CString::new(msg.replace('\0', " ")) {
                *self.last_err.lock().expect("rust comm last_err lock") = cs;
            }
        }
    }
}

extern "C" fn rust_adapter_name() -> *const c_char {
    RUST_PLUGIN_NAME
        .get()
        .map_or(c"amda-external".as_ptr(), |s| s.as_ptr())
}

extern "C" fn rust_adapter_claims_comm(
    unique_id: *const u8,
    rank: usize,
    nranks: usize,
) -> c_int {
    let Some(t) = RUST_TRANSPORT.get() else {
        return 0;
    };
    if unique_id.is_null() {
        return 0;
    }
    let mut uid = [0u8; NCCL_UNIQUE_ID_BYTES];
    unsafe {
        core::ptr::copy_nonoverlapping(unique_id, uid.as_mut_ptr(), NCCL_UNIQUE_ID_BYTES);
    }
    c_int::from(t.claims_comm(&uid, rank, nranks))
}

extern "C" fn rust_adapter_init_comm(
    unique_id: *const u8,
    rank: usize,
    nranks: usize,
    cuda_dev: c_int,
    out_comm: *mut *mut c_void,
) -> c_int {
    let Some(t) = RUST_TRANSPORT.get() else {
        return NcclResultT::ncclSystemError as c_int;
    };
    if unique_id.is_null() || out_comm.is_null() {
        return NcclResultT::ncclInvalidArgument as c_int;
    }
    let mut uid = [0u8; NCCL_UNIQUE_ID_BYTES];
    unsafe {
        core::ptr::copy_nonoverlapping(unique_id, uid.as_mut_ptr(), NCCL_UNIQUE_ID_BYTES);
    }
    match t.init_comm(&uid, rank, nranks, cuda_dev) {
        Ok(inner) => {
            let boxed = Box::new(RustCommBox {
                inner,
                last_err: Mutex::new(CString::default()),
            });
            unsafe {
                *out_comm = Box::into_raw(boxed) as *mut c_void;
            }
            NcclResultT::ncclSuccess as c_int
        }
        Err(err) => err as c_int,
    }
}

extern "C" fn rust_adapter_close_comm(comm: *mut c_void) -> c_int {
    if comm.is_null() {
        return NcclResultT::ncclSuccess as c_int;
    }
    unsafe {
        drop(Box::from_raw(comm as *mut RustCommBox));
    }
    NcclResultT::ncclSuccess as c_int
}

extern "C" fn rust_adapter_reg_mr(
    comm: *mut c_void,
    ptr: *mut c_void,
    len: usize,
    dmabuf: *const AmdaDmabufSlice,
    out_mr: *mut usize,
) -> c_int {
    if comm.is_null() || out_mr.is_null() {
        return NcclResultT::ncclInvalidArgument as c_int;
    }
    let c = unsafe { &*(comm as *const RustCommBox) };
    let slice = if dmabuf.is_null() {
        None
    } else {
        Some(unsafe { *dmabuf })
    };
    match c.inner.reg_mr(ptr, len, slice) {
        Ok(mr) => {
            unsafe {
                *out_mr = mr.0;
            }
            NcclResultT::ncclSuccess as c_int
        }
        Err(err) => {
            c.capture_err();
            err as c_int
        }
    }
}

extern "C" fn rust_adapter_dereg_mr(comm: *mut c_void, mr: usize) -> c_int {
    if comm.is_null() {
        return NcclResultT::ncclInvalidArgument as c_int;
    }
    let c = unsafe { &*(comm as *const RustCommBox) };
    match c.inner.dereg_mr(NetMrHandle(mr)) {
        Ok(()) => NcclResultT::ncclSuccess as c_int,
        Err(err) => {
            c.capture_err();
            err as c_int
        }
    }
}

extern "C" fn rust_adapter_isend(
    comm: *mut c_void,
    peer_rank: usize,
    ptr: *const c_void,
    len: usize,
    mr: usize,
    tag: u32,
    out_req: *mut usize,
) -> c_int {
    if comm.is_null() || out_req.is_null() {
        return NcclResultT::ncclInvalidArgument as c_int;
    }
    let c = unsafe { &*(comm as *const RustCommBox) };
    match c.inner.isend(peer_rank, ptr, len, NetMrHandle(mr), tag) {
        Ok(req) => {
            unsafe {
                *out_req = req.0;
            }
            NcclResultT::ncclSuccess as c_int
        }
        Err(err) => {
            c.capture_err();
            err as c_int
        }
    }
}

extern "C" fn rust_adapter_irecv(
    comm: *mut c_void,
    peer_rank: usize,
    ptr: *mut c_void,
    len: usize,
    mr: usize,
    tag: u32,
    out_req: *mut usize,
) -> c_int {
    if comm.is_null() || out_req.is_null() {
        return NcclResultT::ncclInvalidArgument as c_int;
    }
    let c = unsafe { &*(comm as *const RustCommBox) };
    match c.inner.irecv(peer_rank, ptr, len, NetMrHandle(mr), tag) {
        Ok(req) => {
            unsafe {
                *out_req = req.0;
            }
            NcclResultT::ncclSuccess as c_int
        }
        Err(err) => {
            c.capture_err();
            err as c_int
        }
    }
}

extern "C" fn rust_adapter_poll(
    comm: *mut c_void,
    req: usize,
    out_done: *mut c_int,
    out_bytes: *mut usize,
) -> c_int {
    if comm.is_null() || out_done.is_null() || out_bytes.is_null() {
        return NcclResultT::ncclInvalidArgument as c_int;
    }
    let c = unsafe { &*(comm as *const RustCommBox) };
    match c.inner.poll(NetRequest(req)) {
        Ok(NetPoll::Pending) => {
            unsafe {
                *out_done = 0;
                *out_bytes = 0;
            }
            NcclResultT::ncclSuccess as c_int
        }
        Ok(NetPoll::Complete { bytes }) => {
            unsafe {
                *out_done = 1;
                *out_bytes = bytes;
            }
            NcclResultT::ncclSuccess as c_int
        }
        Err(err) => {
            c.capture_err();
            err as c_int
        }
    }
}

extern "C" fn rust_adapter_last_error(comm: *mut c_void) -> *const c_char {
    if comm.is_null() {
        return core::ptr::null();
    }
    let c = unsafe { &*(comm as *const RustCommBox) };
    c.capture_err();
    let snapshot = {
        let g = c.last_err.lock().expect("rust comm last_err lock");
        if g.is_empty() {
            return core::ptr::null();
        }
        g.clone()
    };
    // Store in thread-local storage before returning so concurrent `capture_err`
    // updates on other threads cannot free the buffer backing the returned pointer.
    RUST_ADAPTER_LAST_ERR.with(|slot| {
        *slot.borrow_mut() = snapshot;
        slot.borrow().as_ptr()
    })
}

static RUST_REGISTER_LOCK: Mutex<()> = Mutex::new(());

/// Registers a safe Rust transport adapter for static binaries and tests.
///
/// Returns `false` if a plugin or transport was already registered.
pub fn register_nccl_external_transport(transport: &'static dyn NcclExternalTransport) -> bool {
    let _guard = RUST_REGISTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if RUST_TRANSPORT.set(transport).is_err() {
        return false;
    }
    let cname = CString::new(transport.name().replace('\0', " "))
        .unwrap_or_else(|_| CString::from(c"amda-external"));
    let _ = RUST_PLUGIN_NAME.set(cname);
    let vtable = AmdaNcclNetPluginV1 {
        abi_version: AMDA_NCCL_NET_ABI_V1,
        struct_size: core::mem::size_of::<AmdaNcclNetPluginV1>() as u32,
        name: rust_adapter_name,
        claims_comm: rust_adapter_claims_comm,
        init_comm: rust_adapter_init_comm,
        close_comm: rust_adapter_close_comm,
        reg_mr: rust_adapter_reg_mr,
        dereg_mr: rust_adapter_dereg_mr,
        isend: rust_adapter_isend,
        irecv: rust_adapter_irecv,
        poll: rust_adapter_poll,
        last_error: rust_adapter_last_error,
    };
    let _ = RUST_VTABLE.set(vtable);
    let Some(vt_ref) = RUST_VTABLE.get() else {
        return false;
    };
    register_nccl_net_plugin_v1(vt_ref)
}

#[cfg(unix)]
fn load_plugin_from_cstr(
    lib_name: &CStr,
    strict: bool,
) -> Result<Option<&'static AmdaNcclNetPluginV1>, NcclResultT> {
    const RTLD_NOW: c_int = 0x2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 0x4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0;
    unsafe {
        // Intentionally kept open for process lifetime to back `&'static AmdaNcclNetPluginV1`.
        let handle = crate::dlopen(lib_name.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if handle.is_null() {
            return if strict {
                set_last_net_error(&format!(
                    "failed to load AMDA_NCCL_NET_PLUGIN {}",
                    lib_name.to_string_lossy()
                ));
                Err(NcclResultT::ncclSystemError)
            } else {
                Ok(None)
            };
        }
        let sym = crate::dlsym(handle, AMDA_NCCL_NET_PLUGIN_SYMBOL.as_ptr());
        if sym.is_null() {
            return if strict {
                set_last_net_error("external net plugin missing symbol amda_nccl_net_plugin_v1");
                Err(NcclResultT::ncclSystemError)
            } else {
                Ok(None)
            };
        }
        let getter: extern "C" fn() -> *const AmdaNcclNetPluginV1 = core::mem::transmute(sym);
        let ptr = getter();
        if ptr.is_null() {
            return if strict {
                set_last_net_error("amda_nccl_net_plugin_v1 returned null");
                Err(NcclResultT::ncclSystemError)
            } else {
                Ok(None)
            };
        }
        let vtable = &*ptr;
        validate_plugin_vtable(vtable).inspect_err(|_| {
            set_last_net_error("external net plugin ABI version or struct_size mismatch");
        })?;
        Ok(Some(vtable))
    }
}

#[cfg(not(unix))]
fn load_plugin_from_cstr(
    _lib_name: &CStr,
    strict: bool,
) -> Result<Option<&'static AmdaNcclNetPluginV1>, NcclResultT> {
    if strict {
        Err(NcclResultT::ncclSystemError)
    } else {
        Ok(None)
    }
}

/// Resolves the active external inter-node transport plugin, if any.
pub fn resolve_nccl_net_plugin() -> Result<Option<&'static AmdaNcclNetPluginV1>, NcclResultT> {
    if let Some(p) = REGISTERED_PLUGIN.get() {
        return Ok(Some(*p));
    }
    let env_val = std::env::var("AMDA_NCCL_NET_PLUGIN").ok();
    let mode = parse_plugin_discovery_mode(env_val.as_deref());
    if matches!(mode, PluginDiscoveryMode::Disabled) {
        return Ok(None);
    }
    *DL_PLUGIN.get_or_init(|| match mode {
        PluginDiscoveryMode::Disabled => Ok(None),
        PluginDiscoveryMode::ExplicitPath(path) => {
            let Ok(cpath) = CString::new(path) else {
                set_last_net_error("AMDA_NCCL_NET_PLUGIN contains NUL byte");
                return Err(NcclResultT::ncclInvalidArgument);
            };
            load_plugin_from_cstr(&cpath, true)
        }
        PluginDiscoveryMode::Auto => load_plugin_from_cstr(DEFAULT_NET_PLUGIN_LIB, false),
    })
}

/// RAII wrapper around a per-communicator handle created by an external net plugin.
pub struct NetCommHandle {
    plugin: &'static AmdaNcclNetPluginV1,
    raw: *mut c_void,
}

unsafe impl Send for NetCommHandle {}
unsafe impl Sync for NetCommHandle {}

impl NetCommHandle {
    /// Initializes a communicator through `plugin`.
    pub fn init(
        plugin: &'static AmdaNcclNetPluginV1,
        unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
        rank: usize,
        nranks: usize,
        cuda_dev: c_int,
    ) -> Result<Self, NcclResultT> {
        let mut raw: *mut c_void = core::ptr::null_mut();
        let rc = (plugin.init_comm)(unique_id.as_ptr(), rank, nranks, cuda_dev, &mut raw);
        let status = net_result_from_raw(rc);
        if status != NcclResultT::ncclSuccess {
            let err_ptr = (plugin.last_error)(raw);
            if !err_ptr.is_null() {
                let msg = unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy();
                set_last_net_error(&msg);
            }
            if !raw.is_null() {
                let _ = (plugin.close_comm)(raw);
            }
            return Err(status);
        }
        if raw.is_null() {
            return Err(NcclResultT::ncclInternalError);
        }
        Ok(Self { plugin, raw })
    }

    /// Exports a DMA-BUF slice via `api.amda_export_dmabuf` (if available),
    /// registers `[ptr, ptr + len)` with the plugin, and immediately closes the
    /// exported `fd` so `RLIMIT_NOFILE` cannot leak.
    pub fn reg_mr_with_export(
        &self,
        api: &NcclCudaDispatchTable,
        ptr: *mut c_void,
        len: usize,
    ) -> Result<NetMrHandle, NcclResultT> {
        let mut slice = AmdaDmabufSlice {
            fd: -1,
            offset: 0,
            bo_size: 0,
        };
        let has_dmabuf = if let Some(export_fn) = api.amda_export_dmabuf {
            let mut fd: c_int = -1;
            let mut offset: usize = 0;
            let mut bo_size: usize = 0;
            let rc = export_fn(ptr, len, &mut fd, &mut offset, &mut bo_size);
            if rc == CUDA_SUCCESS && fd >= 0 {
                slice = AmdaDmabufSlice {
                    fd,
                    offset,
                    bo_size,
                };
                true
            } else {
                false
            }
        } else {
            false
        };

        let mut mr_raw: usize = 0;
        let dmabuf_ptr = if has_dmabuf {
            &slice as *const AmdaDmabufSlice
        } else {
            core::ptr::null()
        };
        let rc = (self.plugin.reg_mr)(self.raw, ptr, len, dmabuf_ptr, &mut mr_raw);

        if has_dmabuf {
            #[cfg(unix)]
            unsafe {
                extern "C" {
                    fn close(fd: c_int) -> c_int;
                }
                close(slice.fd);
            }
        }

        let status = net_result_from_raw(rc);
        if status != NcclResultT::ncclSuccess {
            self.capture_last_error();
            return Err(status);
        }
        Ok(NetMrHandle(mr_raw))
    }

    pub fn dereg_mr(&self, mr: NetMrHandle) -> Result<(), NcclResultT> {
        let status = net_result_from_raw((self.plugin.dereg_mr)(self.raw, mr.0));
        if status != NcclResultT::ncclSuccess {
            self.capture_last_error();
            return Err(status);
        }
        Ok(())
    }

    pub fn isend(
        &self,
        peer_rank: usize,
        ptr: *const c_void,
        len: usize,
        mr: NetMrHandle,
        tag: u32,
    ) -> Result<NetRequest, NcclResultT> {
        let mut req = 0usize;
        let status = net_result_from_raw((self.plugin.isend)(
            self.raw, peer_rank, ptr, len, mr.0, tag, &mut req,
        ));
        if status != NcclResultT::ncclSuccess {
            self.capture_last_error();
            return Err(status);
        }
        Ok(NetRequest(req))
    }

    pub fn irecv(
        &self,
        peer_rank: usize,
        ptr: *mut c_void,
        len: usize,
        mr: NetMrHandle,
        tag: u32,
    ) -> Result<NetRequest, NcclResultT> {
        let mut req = 0usize;
        let status = net_result_from_raw((self.plugin.irecv)(
            self.raw, peer_rank, ptr, len, mr.0, tag, &mut req,
        ));
        if status != NcclResultT::ncclSuccess {
            self.capture_last_error();
            return Err(status);
        }
        Ok(NetRequest(req))
    }

    pub fn poll(&self, req: NetRequest) -> Result<NetPoll, NcclResultT> {
        let mut done: c_int = 0;
        let mut bytes: usize = 0;
        let status = net_result_from_raw((self.plugin.poll)(
            self.raw,
            req.0,
            &mut done,
            &mut bytes,
        ));
        if status != NcclResultT::ncclSuccess {
            self.capture_last_error();
            return Err(status);
        }
        if done != 0 {
            Ok(NetPoll::Complete { bytes })
        } else {
            Ok(NetPoll::Pending)
        }
    }

    pub fn last_error_ptr(&self) -> *const c_char {
        let ptr = (self.plugin.last_error)(self.raw);
        if !ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(ptr) };
            if !msg.is_empty() {
                set_last_net_error(&msg.to_string_lossy());
            }
        }
        get_last_net_error_ptr()
    }

    fn capture_last_error(&self) {
        let ptr = (self.plugin.last_error)(self.raw);
        if !ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
            set_last_net_error(&msg);
        }
    }
}

impl Drop for NetCommHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = (self.plugin.close_comm)(self.raw);
            self.raw = core::ptr::null_mut();
        }
    }
}

pub(crate) const NET_TAG_P2P: u32 = 0x1000_0000;
pub(crate) const NET_TAG_COLL: u32 = 0x2000_0000;
pub(crate) const NET_TAG_SPLIT: u32 = 0x3000_0000;
const NET_TAG_PAYLOAD_MASK: u32 = 0x0FFF_FFFF;
const NET_COLL_MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const NET_SPLIT_SLOT_BYTES: usize = 16;

/// Per-communicator Stage-2 execution state wrapping [`NetCommHandle`] and deterministic
/// tag sequence generators for P2P, collective, and `ncclCommSplit` phases.
pub(crate) struct NetCommState {
    pub(crate) handle: Arc<NetCommHandle>,
    pub(crate) uid_bytes: [u8; NCCL_UNIQUE_ID_BYTES],
    pub(crate) rank: usize,
    pub(crate) nranks: usize,
    pub(crate) cuda_dev: c_int,
    p2p_send_seq: Vec<AtomicU32>,
    p2p_recv_seq: Vec<AtomicU32>,
    coll_seq: AtomicU32,
    split_seq: AtomicU32,
}

impl NetCommState {
    pub(crate) fn new(
        handle: Arc<NetCommHandle>,
        uid_bytes: [u8; NCCL_UNIQUE_ID_BYTES],
        rank: usize,
        nranks: usize,
        cuda_dev: c_int,
    ) -> Self {
        let mut p2p_send_seq = Vec::with_capacity(nranks);
        p2p_send_seq.resize_with(nranks, || AtomicU32::new(0));
        let mut p2p_recv_seq = Vec::with_capacity(nranks);
        p2p_recv_seq.resize_with(nranks, || AtomicU32::new(0));
        Self {
            handle,
            uid_bytes,
            rank,
            nranks,
            cuda_dev,
            p2p_send_seq,
            p2p_recv_seq,
            coll_seq: AtomicU32::new(0),
            split_seq: AtomicU32::new(1),
        }
    }

    pub(crate) fn next_p2p_send_tag(&self, peer: usize) -> u32 {
        let seq = self.p2p_send_seq[peer].fetch_add(1, Ordering::Relaxed);
        NET_TAG_P2P | (seq & NET_TAG_PAYLOAD_MASK)
    }

    pub(crate) fn next_p2p_recv_tag(&self, peer: usize) -> u32 {
        let seq = self.p2p_recv_seq[peer].fetch_add(1, Ordering::Relaxed);
        NET_TAG_P2P | (seq & NET_TAG_PAYLOAD_MASK)
    }

    pub(crate) fn next_coll_id(&self) -> u32 {
        self.coll_seq.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) const fn coll_step_tag(coll_id: u32, step: u32) -> u32 {
        NET_TAG_COLL | ((coll_id & 0xFFFF) << 12) | (step & 0x0FFF)
    }

    pub(crate) fn next_split_id(&self) -> u32 {
        self.split_seq.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) const fn split_step_tag(split_id: u32, step: u32) -> u32 {
        NET_TAG_SPLIT | ((split_id & 0xFFFF) << 12) | (step & 0x0FFF)
    }
}

/// RAII guard that deregisters an ephemerally registered memory region on drop.
pub(crate) struct EphemeralNetMr {
    net: Arc<NetCommHandle>,
    mr: NetMrHandle,
}

impl EphemeralNetMr {
    pub(crate) fn new(net: Arc<NetCommHandle>, mr: NetMrHandle) -> Self {
        Self { net, mr }
    }
}

impl Drop for EphemeralNetMr {
    fn drop(&mut self) {
        let _ = self.net.dereg_mr(self.mr);
    }
}

pub(crate) struct AcquiredNetMr {
    pub(crate) mr: NetMrHandle,
    pub(crate) ephemeral: Option<EphemeralNetMr>,
}

/// RAII GPU scratch allocation registered once with [`NetCommHandle::reg_mr_with_export`].
/// Always deregisters the MR before `cudaFree(ptr)`.
struct NetScratchBuffer<'a> {
    api: &'a NcclCudaDispatchTable,
    net: Arc<NetCommHandle>,
    cuda_dev: c_int,
    ptr: u64,
    mr: NetMrHandle,
}

impl<'a> NetScratchBuffer<'a> {
    fn alloc(
        api: &'a NcclCudaDispatchTable,
        net: &Arc<NetCommHandle>,
        cuda_dev: c_int,
        bytes: usize,
    ) -> Result<Self, NcclResultT> {
        let alloc_bytes = bytes.max(16);
        if (api.cuda_set_device)(cuda_dev) != CUDA_SUCCESS {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        let mut raw_ptr: *mut c_void = core::ptr::null_mut();
        if (api.cuda_malloc)(&mut raw_ptr, alloc_bytes) != CUDA_SUCCESS || raw_ptr.is_null() {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        let mr = match net.reg_mr_with_export(api, raw_ptr, alloc_bytes) {
            Ok(mr) => mr,
            Err(e) => {
                let _ = (api.cuda_set_device)(cuda_dev);
                let _ = (api.cuda_free)(raw_ptr);
                return Err(e);
            }
        };
        Ok(Self {
            api,
            net: Arc::clone(net),
            cuda_dev,
            ptr: raw_ptr as u64,
            mr,
        })
    }
}

impl Drop for NetScratchBuffer<'_> {
    fn drop(&mut self) {
        let _ = self.net.dereg_mr(self.mr);
        let _ = (self.api.cuda_set_device)(self.cuda_dev);
        let _ = (self.api.cuda_free)(self.ptr as *mut c_void);
    }
}

pub(crate) struct NetP2pItem {
    pub(crate) is_send: bool,
    pub(crate) comm_handle: usize,
    pub(crate) net_state: Arc<NetCommState>,
    pub(crate) ptr: u64,
    pub(crate) bytes: usize,
    pub(crate) peer: usize,
    pub(crate) stream: usize,
}

pub(crate) struct InFlightNetReq {
    pub(crate) net: Arc<NetCommHandle>,
    pub(crate) req: NetRequest,
    pub(crate) expected_bytes: usize,
    pub(crate) done: bool,
    pub(crate) ephemeral_mr: Option<EphemeralNetMr>,
}

pub(crate) fn poll_net_requests(reqs: &mut [InFlightNetReq]) -> Result<(), NcclResultT> {
    let mut spins = 0u32;
    loop {
        let mut remaining = 0usize;
        let mut progressed = false;
        for item in reqs.iter_mut() {
            if item.done {
                continue;
            }
            match item.net.poll(item.req)? {
                NetPoll::Pending => {
                    remaining += 1;
                }
                NetPoll::Complete { bytes } => {
                    if bytes != item.expected_bytes {
                        set_last_net_error(&format!(
                            "external net transfer byte count mismatch: expected {}, got {}",
                            item.expected_bytes, bytes
                        ));
                        return Err(NcclResultT::ncclRemoteError);
                    }
                    item.done = true;
                    item.ephemeral_mr = None;
                    progressed = true;
                }
            }
        }
        if remaining == 0 {
            return Ok(());
        }
        if progressed {
            spins = 0;
        } else if spins < 64 {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// Synchronizes caller CUDA streams, posts ALL `isend` and `irecv` requests first,
/// and then drives all in-flight requests to completion in a single progress loop.
pub(crate) fn execute_net_p2p_batch(
    api: &NcclCudaDispatchTable,
    items: &[NetP2pItem],
) -> Result<(), NcclResultT> {
    if items.is_empty() {
        return Ok(());
    }
    let _dev_guard = SavedDeviceGuard::capture(api);
    for item in items {
        if item.peer >= item.net_state.nranks {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        if (api.cuda_set_device)(item.net_state.cuda_dev) != CUDA_SUCCESS
            || (api.cuda_stream_synchronize)(item.stream as CudaStreamT) != CUDA_SUCCESS
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
    }

    let mut in_flight = Vec::with_capacity(items.len());
    for item in items {
        let acquired = acquire_net_mr(
            api,
            item.comm_handle,
            &item.net_state.handle,
            item.net_state.cuda_dev,
            item.ptr,
            item.bytes,
        )?;
        if item.is_send {
            let tag = item.net_state.next_p2p_send_tag(item.peer);
            let req = item.net_state.handle.isend(
                item.peer,
                item.ptr as *const c_void,
                item.bytes,
                acquired.mr,
                tag,
            )?;
            in_flight.push(InFlightNetReq {
                net: Arc::clone(&item.net_state.handle),
                req,
                expected_bytes: item.bytes,
                done: false,
                ephemeral_mr: acquired.ephemeral,
            });
        } else {
            let tag = item.net_state.next_p2p_recv_tag(item.peer);
            let req = item.net_state.handle.irecv(
                item.peer,
                item.ptr as *mut c_void,
                item.bytes,
                acquired.mr,
                tag,
            )?;
            in_flight.push(InFlightNetReq {
                net: Arc::clone(&item.net_state.handle),
                req,
                expected_bytes: item.bytes,
                done: false,
                ephemeral_mr: acquired.ephemeral,
            });
        }
    }

    poll_net_requests(&mut in_flight)
}

fn dev_memcpy_dtod(
    api: &NcclCudaDispatchTable,
    cuda_dev: c_int,
    dst_ptr: u64,
    src_ptr: u64,
    bytes: usize,
) -> Result<(), NcclResultT> {
    if bytes == 0 || dst_ptr == src_ptr {
        return Ok(());
    }
    if (api.cuda_set_device)(cuda_dev) != CUDA_SUCCESS
        || (api.cuda_memcpy)(
            dst_ptr as *mut c_void,
            src_ptr as *const c_void,
            bytes,
            CUDA_MEMCPY_DEVICE_TO_DEVICE,
        ) != CUDA_SUCCESS
    {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    Ok(())
}

fn dev_memcpy_dtoh(
    api: &NcclCudaDispatchTable,
    cuda_dev: c_int,
    dst_host: &mut [u8],
    src_dev_ptr: u64,
) -> Result<(), NcclResultT> {
    if dst_host.is_empty() {
        return Ok(());
    }
    if (api.cuda_set_device)(cuda_dev) != CUDA_SUCCESS
        || (api.cuda_memcpy)(
            dst_host.as_mut_ptr().cast(),
            src_dev_ptr as *const c_void,
            dst_host.len(),
            CUDA_MEMCPY_DEVICE_TO_HOST,
        ) != CUDA_SUCCESS
    {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    Ok(())
}

fn dev_memcpy_htod(
    api: &NcclCudaDispatchTable,
    cuda_dev: c_int,
    dst_dev_ptr: u64,
    src_host: &[u8],
) -> Result<(), NcclResultT> {
    if src_host.is_empty() {
        return Ok(());
    }
    if (api.cuda_set_device)(cuda_dev) != CUDA_SUCCESS
        || (api.cuda_memcpy)(
            dst_dev_ptr as *mut c_void,
            src_host.as_ptr().cast(),
            src_host.len(),
            CUDA_MEMCPY_HOST_TO_DEVICE,
        ) != CUDA_SUCCESS
    {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ring_send_recv_step(
    net: &Arc<NetCommHandle>,
    send_peer: usize,
    send_ptr: u64,
    send_mr: NetMrHandle,
    recv_peer: usize,
    recv_ptr: u64,
    recv_mr: NetMrHandle,
    bytes: usize,
    tag: u32,
) -> Result<(), NcclResultT> {
    let recv_req = net.irecv(recv_peer, recv_ptr as *mut c_void, bytes, recv_mr, tag)?;
    let send_req = net.isend(send_peer, send_ptr as *const c_void, bytes, send_mr, tag)?;
    let mut in_flight = [
        InFlightNetReq {
            net: Arc::clone(net),
            req: recv_req,
            expected_bytes: bytes,
            done: false,
            ephemeral_mr: None,
        },
        InFlightNetReq {
            net: Arc::clone(net),
            req: send_req,
            expected_bytes: bytes,
            done: false,
            ephemeral_mr: None,
        },
    ];
    poll_net_requests(&mut in_flight)
}

pub(crate) fn execute_grouped_net_collectives(
    api: &NcclCudaDispatchTable,
    items: Vec<(usize, Arc<NetCommState>, RankSubmission)>,
) -> Result<(), NcclResultT> {
    if items.is_empty() {
        return Ok(());
    }
    let first_comm = items[0].0;
    if items.iter().all(|(ch, _, _)| *ch == first_comm) {
        for (comm_handle, net_st, sub) in items {
            execute_net_collective(api, comm_handle, &net_st, sub)?;
        }
        return Ok(());
    }

    // Multiple distinct net communicators grouped on a single caller thread:
    // partition per comm_handle and progress each communicator concurrently.
    let mut per_comm: Vec<(usize, Arc<NetCommState>, Vec<RankSubmission>)> = Vec::new();
    for (comm_handle, net_st, sub) in items {
        if let Some(slot) = per_comm.iter_mut().find(|(ch, _, _)| *ch == comm_handle) {
            slot.2.push(sub);
        } else {
            per_comm.push((comm_handle, net_st, vec![sub]));
        }
    }

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(per_comm.len());
        for (comm_handle, net_st, subs) in per_comm {
            handles.push(s.spawn(move || -> Result<(), NcclResultT> {
                for sub in subs {
                    execute_net_collective(api, comm_handle, &net_st, sub)?;
                }
                Ok(())
            }));
        }
        let mut first_err = None;
        for h in handles {
            match h.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(NcclResultT::ncclInternalError);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

pub(crate) fn execute_net_collective(
    api: &NcclCudaDispatchTable,
    comm_handle: usize,
    net_state: &Arc<NetCommState>,
    sub: RankSubmission,
) -> Result<(), NcclResultT> {
    let nranks = net_state.nranks;
    let rank = net_state.rank;
    let cuda_dev = net_state.cuda_dev;

    match sub.kind {
        CollectiveKind::Broadcast { root }
        | CollectiveKind::Reduce { root, .. }
        | CollectiveKind::Gather { root } => {
            if root >= nranks {
                return Err(NcclResultT::ncclInvalidArgument);
            }
        }
        CollectiveKind::AllReduce { .. }
        | CollectiveKind::AllGather
        | CollectiveKind::ReduceScatter { .. }
        | CollectiveKind::AlltoAll => {}
    }

    let elem_sz = sub.dtype.elem_bytes();
    let elem_bytes = sub
        .count
        .checked_mul(elem_sz)
        .ok_or(NcclResultT::ncclInvalidArgument)?;
    if matches!(
        sub.kind,
        CollectiveKind::AllGather
            | CollectiveKind::ReduceScatter { .. }
            | CollectiveKind::AlltoAll
            | CollectiveKind::Gather { .. }
    ) {
        let _ = elem_bytes
            .checked_mul(nranks)
            .ok_or(NcclResultT::ncclInvalidArgument)?;
    }

    if sub.count == 0 {
        return Ok(());
    }

    let _dev_guard = SavedDeviceGuard::capture(api);
    if (api.cuda_set_device)(cuda_dev) != CUDA_SUCCESS
        || (api.cuda_stream_synchronize)(sub.stream as CudaStreamT) != CUDA_SUCCESS
    {
        return Err(NcclResultT::ncclUnhandledCudaError);
    }

    if nranks == 1 {
        return dev_memcpy_dtod(api, cuda_dev, sub.recv_ptr, sub.send_ptr, elem_bytes);
    }

    match sub.kind {
        CollectiveKind::Broadcast { root } => {
            let coll_id = net_state.next_coll_id();
            let buf_ptr = if rank == root {
                sub.send_ptr
            } else {
                sub.recv_ptr
            };
            let acquired = acquire_net_mr(
                api,
                comm_handle,
                &net_state.handle,
                cuda_dev,
                buf_ptr,
                elem_bytes,
            )?;
            if rank == root {
                dev_memcpy_dtod(api, cuda_dev, sub.recv_ptr, sub.send_ptr, elem_bytes)?;
            }

            let rel = (rank + nranks - root) % nranks;
            let mut mask = 1usize;
            let mut step = 0u32;
            while mask < nranks {
                let tag = NetCommState::coll_step_tag(coll_id, step);
                if rel < mask {
                    let dst_rel = rel + mask;
                    if dst_rel < nranks {
                        let dst_rank = (root + dst_rel) % nranks;
                        let req = net_state.handle.isend(
                            dst_rank,
                            buf_ptr as *const c_void,
                            elem_bytes,
                            acquired.mr,
                            tag,
                        )?;
                        let mut in_flight = [InFlightNetReq {
                            net: Arc::clone(&net_state.handle),
                            req,
                            expected_bytes: elem_bytes,
                            done: false,
                            ephemeral_mr: None,
                        }];
                        poll_net_requests(&mut in_flight)?;
                    }
                } else if rel < (mask << 1) {
                    let src_rel = rel - mask;
                    let src_rank = (root + src_rel) % nranks;
                    let req = net_state.handle.irecv(
                        src_rank,
                        sub.recv_ptr as *mut c_void,
                        elem_bytes,
                        acquired.mr,
                        tag,
                    )?;
                    let mut in_flight = [InFlightNetReq {
                        net: Arc::clone(&net_state.handle),
                        req,
                        expected_bytes: elem_bytes,
                        done: false,
                        ephemeral_mr: None,
                    }];
                    poll_net_requests(&mut in_flight)?;
                }
                mask <<= 1;
                step += 1;
            }
            drop(acquired);
            Ok(())
        }
        CollectiveKind::AllGather => {
            let coll_id = net_state.next_coll_id();
            let total_bytes = elem_bytes * nranks;
            let own_dst = sub.recv_ptr + (rank * elem_bytes) as u64;
            dev_memcpy_dtod(api, cuda_dev, own_dst, sub.send_ptr, elem_bytes)?;

            let recv_mr = acquire_net_mr(
                api,
                comm_handle,
                &net_state.handle,
                cuda_dev,
                sub.recv_ptr,
                total_bytes,
            )?;
            let next = (rank + 1) % nranks;
            let prev = (rank + nranks - 1) % nranks;
            for step in 0..(nranks - 1) {
                let tag = NetCommState::coll_step_tag(coll_id, step as u32);
                let send_idx = (rank + nranks - step) % nranks;
                let recv_idx = (rank + nranks - 1 - step) % nranks;
                let s_ptr = sub.recv_ptr + (send_idx * elem_bytes) as u64;
                let r_ptr = sub.recv_ptr + (recv_idx * elem_bytes) as u64;
                ring_send_recv_step(
                    &net_state.handle,
                    next,
                    s_ptr,
                    recv_mr.mr,
                    prev,
                    r_ptr,
                    recv_mr.mr,
                    elem_bytes,
                    tag,
                )?;
            }
            drop(recv_mr);
            Ok(())
        }
        CollectiveKind::AllReduce { op } => execute_net_ring_reduce(
            api,
            comm_handle,
            net_state,
            sub.send_ptr,
            sub.recv_ptr,
            sub.count,
            sub.dtype,
            op,
            true,
        ),
        CollectiveKind::Reduce { op, root } => execute_net_ring_reduce(
            api,
            comm_handle,
            net_state,
            sub.send_ptr,
            sub.recv_ptr,
            sub.count,
            sub.dtype,
            op,
            rank == root,
        ),
        CollectiveKind::ReduceScatter { op } => {
            let coll_id = net_state.next_coll_id();
            let total_send_bytes = elem_bytes * nranks;
            let send_mr = acquire_net_mr(
                api,
                comm_handle,
                &net_state.handle,
                cuda_dev,
                sub.send_ptr,
                total_send_bytes,
            )?;
            let scratch = NetScratchBuffer::alloc(api, &net_state.handle, cuda_dev, elem_bytes)?;
            let mut inputs = vec![vec![0u8; elem_bytes]; nranks];
            dev_memcpy_dtoh(
                api,
                cuda_dev,
                &mut inputs[rank],
                sub.send_ptr + (rank * elem_bytes) as u64,
            )?;

            for step in 1..nranks {
                let tag = NetCommState::coll_step_tag(coll_id, (step - 1) as u32);
                let dst_peer = (rank + step) % nranks;
                let src_peer = (rank + nranks - step) % nranks;
                let tx_ptr = sub.send_ptr + (dst_peer * elem_bytes) as u64;
                ring_send_recv_step(
                    &net_state.handle,
                    dst_peer,
                    tx_ptr,
                    send_mr.mr,
                    src_peer,
                    scratch.ptr,
                    scratch.mr,
                    elem_bytes,
                    tag,
                )?;
                dev_memcpy_dtoh(api, cuda_dev, &mut inputs[src_peer], scratch.ptr)?;
            }

            drop(send_mr);
            drop(scratch);
            let reduced = crate::mp::reduce_host_slices(&inputs, sub.count, sub.dtype, op);
            dev_memcpy_htod(api, cuda_dev, sub.recv_ptr, &reduced)
        }
        CollectiveKind::AlltoAll => {
            let coll_id = net_state.next_coll_id();
            let total_bytes = elem_bytes * nranks;
            let in_place_scratch = if sub.send_ptr == sub.recv_ptr {
                let sc = NetScratchBuffer::alloc(api, &net_state.handle, cuda_dev, total_bytes)?;
                dev_memcpy_dtod(api, cuda_dev, sc.ptr, sub.send_ptr, total_bytes)?;
                Some(sc)
            } else {
                let own_off = (rank * elem_bytes) as u64;
                dev_memcpy_dtod(
                    api,
                    cuda_dev,
                    sub.recv_ptr + own_off,
                    sub.send_ptr + own_off,
                    elem_bytes,
                )?;
                None
            };

            let (src_base, send_mr_val, send_acquired) = if let Some(ref sc) = in_place_scratch {
                (sc.ptr, sc.mr, None)
            } else {
                let acq = acquire_net_mr(
                    api,
                    comm_handle,
                    &net_state.handle,
                    cuda_dev,
                    sub.send_ptr,
                    total_bytes,
                )?;
                let mr = acq.mr;
                (sub.send_ptr, mr, Some(acq))
            };
            let recv_mr = acquire_net_mr(
                api,
                comm_handle,
                &net_state.handle,
                cuda_dev,
                sub.recv_ptr,
                total_bytes,
            )?;

            for step in 1..nranks {
                let tag = NetCommState::coll_step_tag(coll_id, (step - 1) as u32);
                let dst_peer = (rank + step) % nranks;
                let src_peer = (rank + nranks - step) % nranks;
                let tx_ptr = src_base + (dst_peer * elem_bytes) as u64;
                let rx_ptr = sub.recv_ptr + (src_peer * elem_bytes) as u64;
                ring_send_recv_step(
                    &net_state.handle,
                    dst_peer,
                    tx_ptr,
                    send_mr_val,
                    src_peer,
                    rx_ptr,
                    recv_mr.mr,
                    elem_bytes,
                    tag,
                )?;
            }

            drop(recv_mr);
            drop(send_acquired);
            drop(in_place_scratch);
            Ok(())
        }
        CollectiveKind::Gather { root } => {
            let coll_id = net_state.next_coll_id();
            let tag = NetCommState::coll_step_tag(coll_id, 0);
            if rank == root {
                let total_bytes = elem_bytes * nranks;
                let own_dst = sub.recv_ptr + (root * elem_bytes) as u64;
                dev_memcpy_dtod(api, cuda_dev, own_dst, sub.send_ptr, elem_bytes)?;
                let recv_mr = acquire_net_mr(
                    api,
                    comm_handle,
                    &net_state.handle,
                    cuda_dev,
                    sub.recv_ptr,
                    total_bytes,
                )?;
                let mut reqs = Vec::with_capacity(nranks - 1);
                for src_r in 0..nranks {
                    if src_r == root {
                        continue;
                    }
                    let dst = sub.recv_ptr + (src_r * elem_bytes) as u64;
                    let req = net_state.handle.irecv(
                        src_r,
                        dst as *mut c_void,
                        elem_bytes,
                        recv_mr.mr,
                        tag,
                    )?;
                    reqs.push(InFlightNetReq {
                        net: Arc::clone(&net_state.handle),
                        req,
                        expected_bytes: elem_bytes,
                        done: false,
                        ephemeral_mr: None,
                    });
                }
                poll_net_requests(&mut reqs)?;
                drop(recv_mr);
            } else {
                let send_mr = acquire_net_mr(
                    api,
                    comm_handle,
                    &net_state.handle,
                    cuda_dev,
                    sub.send_ptr,
                    elem_bytes,
                )?;
                let req = net_state.handle.isend(
                    root,
                    sub.send_ptr as *const c_void,
                    elem_bytes,
                    send_mr.mr,
                    tag,
                )?;
                let mut reqs = [InFlightNetReq {
                    net: Arc::clone(&net_state.handle),
                    req,
                    expected_bytes: elem_bytes,
                    done: false,
                    ephemeral_mr: None,
                }];
                poll_net_requests(&mut reqs)?;
                drop(send_mr);
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_net_ring_reduce(
    api: &NcclCudaDispatchTable,
    comm_handle: usize,
    net_state: &Arc<NetCommState>,
    send_ptr: u64,
    recv_ptr: u64,
    count: usize,
    dtype: crate::NcclDataTypeT,
    op: crate::NcclRedOpT,
    write_output: bool,
) -> Result<(), NcclResultT> {
    let nranks = net_state.nranks;
    let rank = net_state.rank;
    let cuda_dev = net_state.cuda_dev;
    let elem_sz = dtype.elem_bytes();
    let total_bytes = count * elem_sz;
    let max_chunk_elems = (NET_COLL_MAX_CHUNK_BYTES / elem_sz).max(1);
    let slot_bytes = count.min(max_chunk_elems) * elem_sz;

    let send_mr = acquire_net_mr(
        api,
        comm_handle,
        &net_state.handle,
        cuda_dev,
        send_ptr,
        total_bytes,
    )?;
    let scratch = NetScratchBuffer::alloc(api, &net_state.handle, cuda_dev, slot_bytes * 2)?;
    let buf_a = scratch.ptr;
    let buf_b = scratch.ptr + slot_bytes as u64;
    let next = (rank + 1) % nranks;
    let prev = (rank + nranks - 1) % nranks;

    let mut elem_off = 0usize;
    while elem_off < count {
        let chunk_elems = (count - elem_off).min(max_chunk_elems);
        let chunk_bytes = chunk_elems * elem_sz;
        let byte_off = (elem_off * elem_sz) as u64;
        let chunk_send_ptr = send_ptr + byte_off;
        let chunk_recv_ptr = recv_ptr + byte_off;
        let coll_id = net_state.next_coll_id();

        let mut inputs = if write_output {
            let mut v = vec![vec![0u8; chunk_bytes]; nranks];
            dev_memcpy_dtoh(api, cuda_dev, &mut v[rank], chunk_send_ptr)?;
            v
        } else {
            Vec::new()
        };

        for step in 0..(nranks - 1) {
            let tag = NetCommState::coll_step_tag(coll_id, step as u32);
            let (tx_ptr, tx_mr) = if step == 0 {
                (chunk_send_ptr, send_mr.mr)
            } else if step % 2 == 1 {
                (buf_a, scratch.mr)
            } else {
                (buf_b, scratch.mr)
            };
            let rx_ptr = if step % 2 == 0 { buf_a } else { buf_b };
            ring_send_recv_step(
                &net_state.handle,
                next,
                tx_ptr,
                tx_mr,
                prev,
                rx_ptr,
                scratch.mr,
                chunk_bytes,
                tag,
            )?;
            if write_output {
                let src_rank = (rank + nranks - 1 - step) % nranks;
                dev_memcpy_dtoh(api, cuda_dev, &mut inputs[src_rank], rx_ptr)?;
            }
        }

        if write_output {
            let reduced = crate::mp::reduce_host_slices(&inputs, chunk_elems, dtype, op);
            dev_memcpy_htod(api, cuda_dev, chunk_recv_ptr, &reduced)?;
        }

        elem_off += chunk_elems;
    }

    drop(send_mr);
    drop(scratch);
    Ok(())
}

fn derive_split_unique_id(
    parent_uid: &[u8; NCCL_UNIQUE_ID_BYTES],
    split_id: u32,
    color: c_int,
    sub_nranks: usize,
) -> NcclUniqueId {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0xaf63bd4c8601b7df;
    for (i, &b) in parent_uid.iter().enumerate() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= u64::from(b) ^ ((i as u64).wrapping_mul(31));
        h2 = h2.wrapping_mul(0x100000001b3);
    }
    for &b in &split_id.to_le_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x100000001b3);
    }
    for &b in &(color as u32).to_le_bytes() {
        h2 ^= u64::from(b);
        h2 = h2.wrapping_mul(0x100000001b3);
    }

    let mut raw = [0u8; NCCL_UNIQUE_ID_BYTES];
    // Preserve the parent's 8-byte transport prefix so `plugin.claims_comm` claims the sub-comm.
    raw[0..8].copy_from_slice(&parent_uid[0..8]);
    raw[8..16].copy_from_slice(&h1.to_le_bytes());
    raw[16..24].copy_from_slice(&h2.to_le_bytes());
    raw[24..28].copy_from_slice(&split_id.to_le_bytes());
    raw[28..32].copy_from_slice(&(color as u32).to_le_bytes());
    raw[32..36].copy_from_slice(&(sub_nranks as u32).to_le_bytes());

    let mut uid = NcclUniqueId::default();
    for (dst, &b) in uid.internal.iter_mut().zip(raw.iter()) {
        *dst = b as c_char;
    }
    uid
}

/// Exchanges `(color, key)` across all ranks via a device-buffer ring AllGather over
/// [`NetCommHandle`] and computes `(sub_uid, sub_rank, sub_nranks)` deterministically.
pub(crate) fn exchange_net_split(
    api: &NcclCudaDispatchTable,
    net_state: &Arc<NetCommState>,
    color: c_int,
    key: c_int,
) -> Result<Option<(NcclUniqueId, usize, usize)>, NcclResultT> {
    let nranks = net_state.nranks;
    let rank = net_state.rank;
    let cuda_dev = net_state.cuda_dev;
    let split_id = net_state.next_split_id();

    if nranks <= 1 {
        if color < 0 {
            return Ok(None);
        }
        let uid = derive_split_unique_id(&net_state.uid_bytes, split_id, color, 1);
        return Ok(Some((uid, 0, 1)));
    }

    let _dev_guard = SavedDeviceGuard::capture(api);
    let total_bytes = nranks * NET_SPLIT_SLOT_BYTES;
    let scratch = NetScratchBuffer::alloc(api, &net_state.handle, cuda_dev, total_bytes)?;

    let mut my_slot = [0u8; NET_SPLIT_SLOT_BYTES];
    my_slot[0..4].copy_from_slice(&color.to_le_bytes());
    my_slot[4..8].copy_from_slice(&key.to_le_bytes());
    my_slot[8..16].copy_from_slice(&(rank as u64).to_le_bytes());
    dev_memcpy_htod(
        api,
        cuda_dev,
        scratch.ptr + (rank * NET_SPLIT_SLOT_BYTES) as u64,
        &my_slot,
    )?;

    let next = (rank + 1) % nranks;
    let prev = (rank + nranks - 1) % nranks;
    for step in 0..(nranks - 1) {
        let tag = NetCommState::split_step_tag(split_id, step as u32);
        let send_idx = (rank + nranks - step) % nranks;
        let recv_idx = (rank + nranks - 1 - step) % nranks;
        let s_ptr = scratch.ptr + (send_idx * NET_SPLIT_SLOT_BYTES) as u64;
        let r_ptr = scratch.ptr + (recv_idx * NET_SPLIT_SLOT_BYTES) as u64;
        ring_send_recv_step(
            &net_state.handle,
            next,
            s_ptr,
            scratch.mr,
            prev,
            r_ptr,
            scratch.mr,
            NET_SPLIT_SLOT_BYTES,
            tag,
        )?;
    }

    let mut gathered = vec![0u8; total_bytes];
    dev_memcpy_dtoh(api, cuda_dev, &mut gathered, scratch.ptr)?;
    drop(scratch);

    if color < 0 {
        return Ok(None);
    }

    let mut grp: Vec<(c_int, usize)> = Vec::with_capacity(nranks);
    for r in 0..nranks {
        let off = r * NET_SPLIT_SLOT_BYTES;
        let col = c_int::from_le_bytes(
            gathered[off..off + 4]
                .try_into()
                .map_err(|_| NcclResultT::ncclInternalError)?,
        );
        let ky = c_int::from_le_bytes(
            gathered[off + 4..off + 8]
                .try_into()
                .map_err(|_| NcclResultT::ncclInternalError)?,
        );
        if col == color {
            grp.push((ky, r));
        }
    }
    grp.sort();
    let sub_rank = grp.iter().position(|&(_, rk)| rk == rank).unwrap_or(0);
    let sub_nranks = grp.len();
    let uid = derive_split_unique_id(&net_state.uid_bytes, split_id, color, sub_nranks);
    Ok(Some((uid, sub_rank, sub_nranks)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn maps_raw_codes_and_unknown_to_internal_error() {
        assert_eq!(net_result_from_raw(0), NcclResultT::ncclSuccess);
        assert_eq!(net_result_from_raw(2), NcclResultT::ncclSystemError);
        assert_eq!(net_result_from_raw(4), NcclResultT::ncclInvalidArgument);
        assert_eq!(net_result_from_raw(6), NcclResultT::ncclRemoteError);
        assert_eq!(net_result_from_raw(7), NcclResultT::ncclInProgress);
        assert_eq!(net_result_from_raw(99), NcclResultT::ncclInternalError);
        assert_eq!(net_result_from_raw(-5), NcclResultT::ncclInternalError);
    }

    #[test]
    fn parses_env_discovery_modes() {
        assert_eq!(parse_plugin_discovery_mode(None), PluginDiscoveryMode::Auto);
        assert_eq!(
            parse_plugin_discovery_mode(Some("")),
            PluginDiscoveryMode::Auto
        );
        assert_eq!(
            parse_plugin_discovery_mode(Some("0")),
            PluginDiscoveryMode::Disabled
        );
        assert_eq!(
            parse_plugin_discovery_mode(Some("OFF")),
            PluginDiscoveryMode::Disabled
        );
        assert_eq!(
            parse_plugin_discovery_mode(Some("none")),
            PluginDiscoveryMode::Disabled
        );
        assert_eq!(
            parse_plugin_discovery_mode(Some("/opt/amda/lib/libamda_fleet_nccl.so")),
            PluginDiscoveryMode::ExplicitPath("/opt/amda/lib/libamda_fleet_nccl.so".to_string())
        );
    }

    static TEST_CLOSED: AtomicBool = AtomicBool::new(false);
    static TEST_MR_SEEN: AtomicUsize = AtomicUsize::new(0);
    static TEST_LAST_DMABUF: Mutex<Option<AmdaDmabufSlice>> = Mutex::new(None);

    struct MockComm;

    impl NcclExternalComm for MockComm {
        fn reg_mr(
            &self,
            _ptr: *mut c_void,
            len: usize,
            dmabuf: Option<AmdaDmabufSlice>,
        ) -> Result<NetMrHandle, NcclResultT> {
            *TEST_LAST_DMABUF.lock().unwrap() = dmabuf;
            TEST_MR_SEEN.store(len, Ordering::SeqCst);
            Ok(NetMrHandle(42))
        }

        fn dereg_mr(&self, mr: NetMrHandle) -> Result<(), NcclResultT> {
            if mr.0 != 42 {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            Ok(())
        }

        fn isend(
            &self,
            _peer_rank: usize,
            _ptr: *const c_void,
            _len: usize,
            mr: NetMrHandle,
            _tag: u32,
        ) -> Result<NetRequest, NcclResultT> {
            if mr.0 != 42 {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            Ok(NetRequest(7))
        }

        fn irecv(
            &self,
            _peer_rank: usize,
            _ptr: *mut c_void,
            _len: usize,
            _mr: NetMrHandle,
            _tag: u32,
        ) -> Result<NetRequest, NcclResultT> {
            Ok(NetRequest(8))
        }

        fn poll(&self, req: NetRequest) -> Result<NetPoll, NcclResultT> {
            match req.0 {
                7 => Ok(NetPoll::Complete { bytes: 64 }),
                8 => Ok(NetPoll::Pending),
                _ => Err(NcclResultT::ncclRemoteError),
            }
        }

        fn last_error(&self) -> Option<&str> {
            Some("mock transport error")
        }
    }

    impl Drop for MockComm {
        fn drop(&mut self) {
            TEST_CLOSED.store(true, Ordering::SeqCst);
        }
    }

    struct MockTransport;

    impl NcclExternalTransport for MockTransport {
        fn name(&self) -> &'static str {
            "mock-rdma"
        }

        fn claims_comm(
            &self,
            unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
            _rank: usize,
            _nranks: usize,
        ) -> bool {
            &unique_id[..8] == b"AMDAFLT1"
        }

        fn init_comm(
            &self,
            _unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
            _rank: usize,
            _nranks: usize,
            _cuda_dev: c_int,
        ) -> Result<Box<dyn NcclExternalComm>, NcclResultT> {
            Ok(Box::new(MockComm))
        }
    }

    struct TestMuxTransport;

    impl NcclExternalTransport for TestMuxTransport {
        fn name(&self) -> &'static str {
            "test-mux-rdma"
        }

        fn claims_comm(
            &self,
            unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
            rank: usize,
            nranks: usize,
        ) -> bool {
            MOCK_TRANSPORT.claims_comm(unique_id, rank, nranks)
                || SIM_RDMA.claims_comm(unique_id, rank, nranks)
        }

        fn init_comm(
            &self,
            unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
            rank: usize,
            nranks: usize,
            cuda_dev: c_int,
        ) -> Result<Box<dyn NcclExternalComm>, NcclResultT> {
            if MOCK_TRANSPORT.claims_comm(unique_id, rank, nranks) {
                MOCK_TRANSPORT.init_comm(unique_id, rank, nranks, cuda_dev)
            } else if SIM_RDMA.claims_comm(unique_id, rank, nranks) {
                SIM_RDMA.init_comm(unique_id, rank, nranks, cuda_dev)
            } else {
                Err(NcclResultT::ncclInvalidArgument)
            }
        }
    }

    static MOCK_TRANSPORT: MockTransport = MockTransport;
    static TEST_MUX_TRANSPORT: TestMuxTransport = TestMuxTransport;

    fn ensure_test_transport_registered() {
        let _ = register_nccl_external_transport(&TEST_MUX_TRANSPORT);
    }

    #[test]
    fn validates_abi_adapter_and_closes_dmabuf_fd() {
        ensure_test_transport_registered();
        let plugin = resolve_nccl_net_plugin().unwrap().expect("plugin registered");
        assert_eq!(plugin.abi_version, AMDA_NCCL_NET_ABI_V1);
        assert_eq!(
            plugin.struct_size as usize,
            core::mem::size_of::<AmdaNcclNetPluginV1>()
        );
        let bad = AmdaNcclNetPluginV1 {
            abi_version: 99,
            ..*plugin
        };
        assert!(validate_plugin_vtable(&bad).is_err());

        let mut uid = [0u8; NCCL_UNIQUE_ID_BYTES];
        assert_eq!((plugin.claims_comm)(uid.as_ptr(), 0, 2), 0);
        uid[..8].copy_from_slice(b"AMDAFLT1");
        assert_eq!((plugin.claims_comm)(uid.as_ptr(), 0, 2), 1);

        TEST_CLOSED.store(false, Ordering::SeqCst);
        {
            let comm = NetCommHandle::init(plugin, &uid, 0, 2, 0).unwrap();
            let req = comm
                .isend(1, core::ptr::null(), 64, NetMrHandle(42), 1)
                .unwrap();
            assert_eq!(comm.poll(req).unwrap(), NetPoll::Complete { bytes: 64 });
            assert_eq!(comm.poll(NetRequest(8)).unwrap(), NetPoll::Pending);
            assert_eq!(
                comm.poll(NetRequest(999)),
                Err(NcclResultT::ncclRemoteError)
            );
            let msg = unsafe { CStr::from_ptr(comm.last_error_ptr()) }
                .to_string_lossy()
                .into_owned();
            assert_eq!(msg, "mock transport error");

            // Concurrent `last_error_ptr` / `rust_adapter_last_error` calls across threads
            // must return thread-local snapshots without racing on `RustCommBox::last_err`.
            std::thread::scope(|s| {
                for _ in 0..4 {
                    let comm_ref = &comm;
                    s.spawn(move || {
                        for _ in 0..32 {
                            let p = comm_ref.last_error_ptr();
                            let got = unsafe { CStr::from_ptr(p) }.to_str().unwrap();
                            assert_eq!(got, "mock transport error");
                        }
                    });
                }
            });
            assert!(comm.dereg_mr(NetMrHandle(42)).is_ok());
            assert_eq!(
                comm.dereg_mr(NetMrHandle(1)),
                Err(NcclResultT::ncclInvalidArgument)
            );

            #[cfg(unix)]
            {
                extern "C" fn dummy_export(
                    _ptr: *const c_void,
                    _len: usize,
                    out_fd: *mut c_int,
                    out_offset: *mut usize,
                    out_bo_size: *mut usize,
                ) -> c_int {
                    extern "C" {
                        fn dup(fd: c_int) -> c_int;
                    }
                    unsafe {
                        let fd = dup(0);
                        if fd < 0 {
                            return 1;
                        }
                        *out_fd = fd;
                        *out_offset = 4096;
                        *out_bo_size = 65536;
                    }
                    0
                }
                extern "C" fn stub_i(_: *mut c_int) -> c_int {
                    0
                }
                extern "C" fn stub_sd(_: c_int) -> c_int {
                    0
                }
                extern "C" fn stub_m(_: *mut *mut c_void, _: usize) -> c_int {
                    0
                }
                extern "C" fn stub_f(_: *mut c_void) -> c_int {
                    0
                }
                extern "C" fn stub_c(
                    _: *mut c_void,
                    _: *const c_void,
                    _: usize,
                    _: c_int,
                ) -> c_int {
                    0
                }
                extern "C" fn stub_p(
                    _: *mut c_void,
                    _: c_int,
                    _: *const c_void,
                    _: c_int,
                    _: usize,
                ) -> c_int {
                    0
                }
                extern "C" fn stub_s(_: *mut c_void) -> c_int {
                    0
                }
                extern "C" fn stub_can(_: *mut c_int, _: c_int, _: c_int) -> c_int {
                    0
                }
                extern "C" fn stub_en(_: c_int, _: u32) -> c_int {
                    0
                }
                extern "C" fn stub_ml(_: *mut *mut c_void, _: *const c_void) -> c_int {
                    0
                }
                extern "C" fn stub_mg(
                    _: *mut *mut c_void,
                    _: *mut c_void,
                    _: *const c_char,
                ) -> c_int {
                    0
                }
                extern "C" fn stub_mu(_: *mut c_void) -> c_int {
                    0
                }
                extern "C" fn stub_ln(
                    _: *mut c_void,
                    _: u32,
                    _: u32,
                    _: u32,
                    _: u32,
                    _: u32,
                    _: u32,
                    _: u32,
                    _: *mut c_void,
                    _: *mut *mut c_void,
                    _: *mut *mut c_void,
                ) -> c_int {
                    0
                }

                let api = NcclCudaDispatchTable {
                    cuda_get_device_count: stub_i,
                    cuda_get_device: stub_i,
                    cuda_set_device: stub_sd,
                    cuda_malloc: stub_m,
                    cuda_free: stub_f,
                    cuda_memcpy: stub_c,
                    cuda_memcpy_peer: stub_p,
                    cuda_stream_synchronize: stub_s,
                    cuda_device_can_access_peer: stub_can,
                    cuda_device_enable_peer_access: stub_en,
                    cu_module_load_data: stub_ml,
                    cu_module_get_function: stub_mg,
                    cu_module_unload: stub_mu,
                    cu_launch_kernel: stub_ln,
                    cuda_stream_is_capturing: None,
                    amda_alloc_coherent_peer_vram: None,
                    amda_free_coherent_peer_vram: None,
                    amda_ensure_peer_mapped: None,
                    amda_is_hardware_backend: None,
                    cuda_memcpy_async: None,
                    cu_ipc_get_mem_handle: None,
                    cu_ipc_open_mem_handle: None,
                    cu_ipc_close_mem_handle: None,
                    amda_export_dmabuf: Some(dummy_export),
                };

                let mr = comm
                    .reg_mr_with_export(&api, core::ptr::null_mut(), 16384)
                    .unwrap();
                assert_eq!(mr, NetMrHandle(42));
                let seen = TEST_LAST_DMABUF.lock().unwrap().expect("dmabuf slice passed");
                assert_eq!(seen.offset, 4096);
                assert_eq!(seen.bo_size, 65536);
                assert_eq!(TEST_MR_SEEN.load(Ordering::SeqCst), 16384);

                extern "C" {
                    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
                }
                const F_GETFD: c_int = 1;
                assert_eq!(unsafe { fcntl(seen.fd, F_GETFD) }, -1);
            }
        }
        assert!(TEST_CLOSED.load(Ordering::SeqCst));

        // Grouped `ncclGroupStart`..`ncclCommInitRank`..`ncclGroupEnd` must consult
        // the external transport plugin, route `ncclCommRegister` + `ncclSend`
        // through `MockComm`, and surface length-mismatch errors cleanly.
        let _guard = crate::tests::NCCL_TEST_LOCK.lock().expect("nccl test lock");
        let backend = std::sync::Arc::new(amda_hal::MockBackend::with_device_count(
            2,
            amda_elf::IsaTarget::Gfx942,
        ));
        let rt = std::sync::Arc::new(amda_runtime::Runtime::with_backend(backend));
        amda_cuda::install_cuda_runtime_override(Some(rt));
        assert_eq!(amda_cuda::cudaSetDevice(0), amda_cuda::CudaErrorT::CudaSuccess);

        let mut fleet_uid = crate::NcclUniqueId::default();
        for (dst, &b) in fleet_uid.internal.iter_mut().zip(b"AMDAFLT1".iter()) {
            *dst = b as c_char;
        }
        let mut gcomm: crate::NcclCommT = core::ptr::null_mut();
        assert_eq!(crate::ncclGroupStart(), NcclResultT::ncclSuccess);
        assert_eq!(
            crate::ncclCommInitRank(&mut gcomm, 2, fleet_uid, 0),
            NcclResultT::ncclSuccess
        );
        assert_eq!(crate::ncclGroupEnd(), NcclResultT::ncclSuccess);
        assert!(!gcomm.is_null());

        let mut d_buf: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            amda_cuda::cudaMalloc(&mut d_buf, 128),
            amda_cuda::CudaErrorT::CudaSuccess
        );
        let mut reg_h: *mut c_void = core::ptr::null_mut();
        assert_eq!(
            crate::ncclCommRegister(gcomm, d_buf, 128, &mut reg_h),
            NcclResultT::ncclSuccess
        );
        // `MockComm::poll(7)` completes with 64 bytes: 16 * f32 (64B) succeeds, 8 * f32 (32B) fails.
        assert_eq!(
            crate::ncclSend(
                d_buf,
                16,
                crate::NcclDataTypeT::ncclFloat32 as c_int,
                1,
                gcomm,
                core::ptr::null_mut(),
            ),
            NcclResultT::ncclSuccess
        );
        assert_eq!(
            crate::ncclSend(
                d_buf,
                8,
                crate::NcclDataTypeT::ncclFloat32 as c_int,
                1,
                gcomm,
                core::ptr::null_mut(),
            ),
            NcclResultT::ncclRemoteError
        );
        assert_eq!(
            crate::ncclCommDeregister(gcomm, reg_h),
            NcclResultT::ncclSuccess
        );
        assert_eq!(amda_cuda::cudaFree(d_buf), amda_cuda::CudaErrorT::CudaSuccess);
        assert_eq!(crate::ncclCommDestroy(gcomm), NcclResultT::ncclSuccess);
        amda_cuda::install_cuda_runtime_override(None);
    }

    // =========================================================================
    // Simulated Multi-Rank GPUDirect RDMA Loopback Transport
    // =========================================================================

    use std::collections::{HashMap, VecDeque};

    struct PostedSend {
        src_rank: usize,
        dst_rank: usize,
        tag: u32,
        payload: Vec<u8>,
        send_done: Arc<AtomicBool>,
    }

    type RecvSlot = Arc<Mutex<Option<Result<Vec<u8>, NcclResultT>>>>;

    struct PostedRecv {
        src_rank: usize,
        dst_rank: usize,
        tag: u32,
        expected_len: usize,
        slot: RecvSlot,
    }

    #[derive(Default)]
    struct RdmaMailbox {
        unmatched_sends: VecDeque<PostedSend>,
        unmatched_recvs: VecDeque<PostedRecv>,
    }

    enum SimRdmaReq {
        Send {
            len: usize,
            done: Arc<AtomicBool>,
            yielded_once: bool,
        },
        Recv {
            dst_ptr: usize,
            expected_len: usize,
            mr: NetMrHandle,
            slot: RecvSlot,
            yielded_once: bool,
        },
    }

    type RdmaCliqueEntry = ([u8; NCCL_UNIQUE_ID_BYTES], Arc<Mutex<RdmaMailbox>>);

    struct SimulatedRdmaTransport {
        cliques: Mutex<Vec<RdmaCliqueEntry>>,
        init_comm_calls: AtomicUsize,
        close_comm_calls: AtomicUsize,
        reg_mr_calls: AtomicUsize,
        dereg_mr_calls: AtomicUsize,
        active_mrs: AtomicUsize,
        dmabuf_registrations: AtomicUsize,
        next_mr_id: AtomicUsize,
    }

    impl SimulatedRdmaTransport {
        const fn new() -> Self {
            Self {
                cliques: Mutex::new(Vec::new()),
                init_comm_calls: AtomicUsize::new(0),
                close_comm_calls: AtomicUsize::new(0),
                reg_mr_calls: AtomicUsize::new(0),
                dereg_mr_calls: AtomicUsize::new(0),
                active_mrs: AtomicUsize::new(0),
                dmabuf_registrations: AtomicUsize::new(0),
                next_mr_id: AtomicUsize::new(100),
            }
        }

        fn reset_stats(&self) {
            self.cliques.lock().expect("cliques lock").clear();
            self.init_comm_calls.store(0, Ordering::SeqCst);
            self.close_comm_calls.store(0, Ordering::SeqCst);
            self.reg_mr_calls.store(0, Ordering::SeqCst);
            self.dereg_mr_calls.store(0, Ordering::SeqCst);
            self.active_mrs.store(0, Ordering::SeqCst);
            self.dmabuf_registrations.store(0, Ordering::SeqCst);
        }
    }

    static SIM_RDMA: SimulatedRdmaTransport = SimulatedRdmaTransport::new();

    struct SimRdmaComm {
        mailbox: Arc<Mutex<RdmaMailbox>>,
        rank: usize,
        nranks: usize,
        cuda_dev: c_int,
        mrs: Mutex<HashMap<usize, (usize, usize)>>,
        reqs: Mutex<HashMap<usize, SimRdmaReq>>,
        next_req_id: AtomicUsize,
    }

    impl SimRdmaComm {
        fn validate_mr(&self, ptr: usize, len: usize, mr: NetMrHandle) -> Result<(), NcclResultT> {
            if len == 0 {
                if mr.0 == 0 || self.mrs.lock().expect("mrs lock").contains_key(&mr.0) {
                    return Ok(());
                }
                return Err(NcclResultT::ncclInvalidArgument);
            }
            let mrs = self.mrs.lock().expect("mrs lock");
            let &(base, size) = mrs.get(&mr.0).ok_or(NcclResultT::ncclInvalidArgument)?;
            let end = ptr
                .checked_add(len)
                .ok_or(NcclResultT::ncclInvalidArgument)?;
            if ptr >= base && end <= base + size {
                Ok(())
            } else {
                Err(NcclResultT::ncclInvalidArgument)
            }
        }

        fn read_device_bytes(&self, ptr: *const c_void, len: usize) -> Result<Vec<u8>, NcclResultT> {
            let mut buf = vec![0u8; len];
            if len == 0 {
                return Ok(buf);
            }
            let mut prev_dev: c_int = 0;
            let _ = amda_cuda::cudaGetDevice(&mut prev_dev);
            if amda_cuda::cudaSetDevice(self.cuda_dev) != amda_cuda::CudaErrorT::CudaSuccess {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
            let rc = amda_cuda::cudaMemcpy(
                buf.as_mut_ptr().cast(),
                ptr,
                len,
                amda_cuda::CudaMemcpyKind::DeviceToHost,
            );
            let _ = amda_cuda::cudaSetDevice(prev_dev);
            if rc != amda_cuda::CudaErrorT::CudaSuccess {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
            Ok(buf)
        }

        fn write_device_bytes(&self, ptr: *mut c_void, data: &[u8]) -> Result<(), NcclResultT> {
            if data.is_empty() {
                return Ok(());
            }
            let mut prev_dev: c_int = 0;
            let _ = amda_cuda::cudaGetDevice(&mut prev_dev);
            if amda_cuda::cudaSetDevice(self.cuda_dev) != amda_cuda::CudaErrorT::CudaSuccess {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
            let rc = amda_cuda::cudaMemcpy(
                ptr,
                data.as_ptr().cast(),
                data.len(),
                amda_cuda::CudaMemcpyKind::HostToDevice,
            );
            let _ = amda_cuda::cudaSetDevice(prev_dev);
            if rc != amda_cuda::CudaErrorT::CudaSuccess {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
            Ok(())
        }
    }

    impl NcclExternalComm for SimRdmaComm {
        fn reg_mr(
            &self,
            ptr: *mut c_void,
            len: usize,
            dmabuf: Option<AmdaDmabufSlice>,
        ) -> Result<NetMrHandle, NcclResultT> {
            if ptr.is_null() || len == 0 {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            // Verify every registered memory region is a genuine DMA-BUF-exported GPU buffer.
            let slice = dmabuf.ok_or(NcclResultT::ncclInvalidArgument)?;
            if slice.fd < 0 || slice.offset.saturating_add(len) > slice.bo_size {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            let mr_id = SIM_RDMA.next_mr_id.fetch_add(1, Ordering::SeqCst);
            self.mrs
                .lock()
                .expect("mrs lock")
                .insert(mr_id, (ptr as usize, len));
            SIM_RDMA.reg_mr_calls.fetch_add(1, Ordering::SeqCst);
            SIM_RDMA.active_mrs.fetch_add(1, Ordering::SeqCst);
            SIM_RDMA.dmabuf_registrations.fetch_add(1, Ordering::SeqCst);
            Ok(NetMrHandle(mr_id))
        }

        fn dereg_mr(&self, mr: NetMrHandle) -> Result<(), NcclResultT> {
            if self.mrs.lock().expect("mrs lock").remove(&mr.0).is_none() {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            SIM_RDMA.dereg_mr_calls.fetch_add(1, Ordering::SeqCst);
            SIM_RDMA.active_mrs.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        }

        fn isend(
            &self,
            peer_rank: usize,
            ptr: *const c_void,
            len: usize,
            mr: NetMrHandle,
            tag: u32,
        ) -> Result<NetRequest, NcclResultT> {
            if peer_rank >= self.nranks {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            self.validate_mr(ptr as usize, len, mr)?;
            let payload = self.read_device_bytes(ptr, len)?;
            let send_done = Arc::new(AtomicBool::new(false));

            {
                let mut mb = self.mailbox.lock().expect("mailbox lock");
                if let Some(idx) = mb.unmatched_recvs.iter().position(|r| {
                    r.src_rank == self.rank && r.dst_rank == peer_rank && r.tag == tag
                }) {
                    let recv = mb.unmatched_recvs.remove(idx).expect("matched recv");
                    if recv.expected_len != len {
                        *recv.slot.lock().expect("recv slot") =
                            Some(Err(NcclResultT::ncclRemoteError));
                        return Err(NcclResultT::ncclRemoteError);
                    }
                    *recv.slot.lock().expect("recv slot") = Some(Ok(payload));
                    send_done.store(true, Ordering::Release);
                } else {
                    mb.unmatched_sends.push_back(PostedSend {
                        src_rank: self.rank,
                        dst_rank: peer_rank,
                        tag,
                        payload,
                        send_done: Arc::clone(&send_done),
                    });
                }
            }

            let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
            self.reqs.lock().expect("reqs lock").insert(
                req_id,
                SimRdmaReq::Send {
                    len,
                    done: send_done,
                    yielded_once: false,
                },
            );
            Ok(NetRequest(req_id))
        }

        fn irecv(
            &self,
            peer_rank: usize,
            ptr: *mut c_void,
            len: usize,
            mr: NetMrHandle,
            tag: u32,
        ) -> Result<NetRequest, NcclResultT> {
            if peer_rank >= self.nranks {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            self.validate_mr(ptr as usize, len, mr)?;
            let slot: RecvSlot = Arc::new(Mutex::new(None));

            {
                let mut mb = self.mailbox.lock().expect("mailbox lock");
                if let Some(idx) = mb.unmatched_sends.iter().position(|s| {
                    s.src_rank == peer_rank && s.dst_rank == self.rank && s.tag == tag
                }) {
                    let send = mb.unmatched_sends.remove(idx).expect("matched send");
                    if send.payload.len() != len {
                        return Err(NcclResultT::ncclRemoteError);
                    }
                    send.send_done.store(true, Ordering::Release);
                    *slot.lock().expect("recv slot") = Some(Ok(send.payload));
                } else {
                    mb.unmatched_recvs.push_back(PostedRecv {
                        src_rank: peer_rank,
                        dst_rank: self.rank,
                        tag,
                        expected_len: len,
                        slot: Arc::clone(&slot),
                    });
                }
            }

            let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
            self.reqs.lock().expect("reqs lock").insert(
                req_id,
                SimRdmaReq::Recv {
                    dst_ptr: ptr as usize,
                    expected_len: len,
                    mr,
                    slot,
                    yielded_once: false,
                },
            );
            Ok(NetRequest(req_id))
        }

        fn poll(&self, req: NetRequest) -> Result<NetPoll, NcclResultT> {
            let mut reqs = self.reqs.lock().expect("reqs lock");
            let entry = reqs.get_mut(&req.0).ok_or(NcclResultT::ncclInvalidArgument)?;
            match entry {
                SimRdmaReq::Send {
                    len,
                    done,
                    yielded_once,
                } => {
                    if !*yielded_once {
                        *yielded_once = true;
                        return Ok(NetPoll::Pending);
                    }
                    if done.load(Ordering::Acquire) {
                        let completed_len = *len;
                        reqs.remove(&req.0);
                        Ok(NetPoll::Complete {
                            bytes: completed_len,
                        })
                    } else {
                        Ok(NetPoll::Pending)
                    }
                }
                SimRdmaReq::Recv {
                    dst_ptr,
                    expected_len,
                    mr,
                    slot,
                    yielded_once,
                } => {
                    if !*yielded_once {
                        *yielded_once = true;
                        return Ok(NetPoll::Pending);
                    }
                    let maybe_payload = slot.lock().expect("recv slot").take();
                    let Some(res) = maybe_payload else {
                        return Ok(NetPoll::Pending);
                    };
                    let dst = *dst_ptr;
                    let exp_len = *expected_len;
                    let mr_handle = *mr;
                    reqs.remove(&req.0);
                    drop(reqs);

                    let payload = res?;
                    // Ensure the receive MR is still live when completion writes GPU memory.
                    self.validate_mr(dst, exp_len, mr_handle)?;
                    self.write_device_bytes(dst as *mut c_void, &payload)?;
                    Ok(NetPoll::Complete {
                        bytes: payload.len(),
                    })
                }
            }
        }
    }

    impl Drop for SimRdmaComm {
        fn drop(&mut self) {
            SIM_RDMA.close_comm_calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl NcclExternalTransport for SimulatedRdmaTransport {
        fn name(&self) -> &'static str {
            "simulated-gpudirect-rdma"
        }

        fn claims_comm(
            &self,
            unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
            _rank: usize,
            _nranks: usize,
        ) -> bool {
            &unique_id[..8] == b"AMDARDMA"
        }

        fn init_comm(
            &self,
            unique_id: &[u8; NCCL_UNIQUE_ID_BYTES],
            rank: usize,
            nranks: usize,
            cuda_dev: c_int,
        ) -> Result<Box<dyn NcclExternalComm>, NcclResultT> {
            let mailbox = {
                let mut g = self.cliques.lock().expect("cliques lock");
                if let Some((_, mb)) = g.iter().find(|(id, _)| id == unique_id) {
                    Arc::clone(mb)
                } else {
                    let mb = Arc::new(Mutex::new(RdmaMailbox::default()));
                    g.push((*unique_id, Arc::clone(&mb)));
                    mb
                }
            };
            self.init_comm_calls.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(SimRdmaComm {
                mailbox,
                rank,
                nranks,
                cuda_dev,
                mrs: Mutex::new(HashMap::new()),
                reqs: Mutex::new(HashMap::new()),
                next_req_id: AtomicUsize::new(1),
            }))
        }
    }

    #[test]
    fn four_rank_simulated_rdma_loopback_p2p_collectives_register_and_split() {
        use amda_cuda::{
            cudaFree, cudaMalloc, cudaMemcpy, cudaSetDevice, install_cuda_runtime_override,
            CudaErrorT, CudaMemcpyKind,
        };

        ensure_test_transport_registered();
        let _guard = crate::tests::NCCL_TEST_LOCK.lock().expect("nccl test lock");

        let backend = Arc::new(amda_hal::MockBackend::with_device_count(
            4,
            amda_elf::IsaTarget::Gfx942,
        ));
        let rt = Arc::new(amda_runtime::Runtime::with_backend(backend));
        install_cuda_runtime_override(Some(rt));
        SIM_RDMA.reset_stats();

        let mut rdma_uid = crate::NcclUniqueId::default();
        for (dst, &b) in rdma_uid.internal.iter_mut().zip(b"AMDARDMA_STAGE2_4RANK".iter()) {
            *dst = b as c_char;
        }

        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            let mut workers = Vec::with_capacity(4);
            for rank in 0..4usize {
                let bar = &barrier;
                workers.push(s.spawn(move || {
                    assert_eq!(cudaSetDevice(rank as c_int), CudaErrorT::CudaSuccess);
                    let mut comm: crate::NcclCommT = core::ptr::null_mut();
                    assert_eq!(
                        crate::ncclCommInitRank(&mut comm, 4, rdma_uid, rank as c_int),
                        NcclResultT::ncclSuccess
                    );

                    let mut d_send: *mut c_void = core::ptr::null_mut();
                    let mut d_recv: *mut c_void = core::ptr::null_mut();
                    assert_eq!(cudaMalloc(&mut d_send, 256), CudaErrorT::CudaSuccess);
                    assert_eq!(cudaMalloc(&mut d_recv, 256), CudaErrorT::CudaSuccess);

                    // 1a. Graceful `size == 0` registration + deregistration (zero plugin MR allocated).
                    let mut zero_h: *mut c_void = core::ptr::null_mut();
                    assert_eq!(
                        crate::ncclCommRegister(comm, d_send, 0, &mut zero_h),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        crate::ncclCommDeregister(comm, zero_h),
                        NcclResultT::ncclSuccess
                    );

                    // 1b. Register 256-byte send and recv device buffers.
                    let mut reg_send: *mut c_void = core::ptr::null_mut();
                    let mut reg_recv: *mut c_void = core::ptr::null_mut();
                    assert_eq!(
                        crate::ncclCommRegister(comm, d_send, 256, &mut reg_send),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        crate::ncclCommRegister(comm, d_recv, 256, &mut reg_recv),
                        NcclResultT::ncclSuccess
                    );

                    bar.wait();
                    if rank == 0 {
                        assert_eq!(SIM_RDMA.reg_mr_calls.load(Ordering::SeqCst), 8);
                        assert_eq!(SIM_RDMA.active_mrs.load(Ordering::SeqCst), 8);
                    }
                    bar.wait();

                    // 2. Grouped bidirectional P2P (`ncclGroupStart(); ncclSend; ncclRecv; ncclGroupEnd()`)
                    // using sub-slices `[base + 64 .. base + 128)` covered by the registered 256B MRs!
                    let p2p_elems = 16usize;
                    let sub_send = ((d_send as usize) + 64) as *mut c_void;
                    let sub_recv = ((d_recv as usize) + 64) as *mut c_void;
                    let p2p_in: Vec<f32> = (0..p2p_elems)
                        .map(|i| (rank as f32) * 100.0 + (i as f32))
                        .collect();
                    assert_eq!(
                        cudaMemcpy(
                            sub_send,
                            p2p_in.as_ptr().cast(),
                            p2p_elems * 4,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );

                    let next = ((rank + 1) % 4) as c_int;
                    let prev = ((rank + 3) % 4) as c_int;
                    let swap_peer = (rank ^ 1) as c_int;
                    assert_eq!(crate::ncclGroupStart(), NcclResultT::ncclSuccess);
                    assert_eq!(
                        crate::ncclSend(
                            sub_send,
                            p2p_elems,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            next,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        crate::ncclRecv(
                            sub_recv,
                            p2p_elems,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            prev,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    // Also include a 0-byte bidirectional rendezvous with `swap_peer` in the same group.
                    assert_eq!(
                        crate::ncclSend(
                            core::ptr::null(),
                            0,
                            crate::NcclDataTypeT::ncclUint8 as c_int,
                            swap_peer,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        crate::ncclRecv(
                            core::ptr::null_mut(),
                            0,
                            crate::NcclDataTypeT::ncclUint8 as c_int,
                            swap_peer,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(crate::ncclGroupEnd(), NcclResultT::ncclSuccess);

                    let mut p2p_out = vec![0.0f32; p2p_elems];
                    assert_eq!(
                        cudaMemcpy(
                            p2p_out.as_mut_ptr().cast(),
                            sub_recv,
                            p2p_elems * 4,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    let expected_prev = ((rank + 3) % 4) as f32;
                    for (i, &v) in p2p_out.iter().enumerate() {
                        assert_eq!(v, expected_prev * 100.0 + (i as f32));
                    }

                    bar.wait();
                    if rank == 0 {
                        // Zero ephemeral MRs were registered because sub-slices reused `reg_send` & `reg_recv`!
                        assert_eq!(SIM_RDMA.reg_mr_calls.load(Ordering::SeqCst), 8);
                    }
                    bar.wait();

                    // 2b. Ungrouped paired `ncclSend` / `ncclRecv` (even -> odd) reusing registered MRs.
                    if rank % 2 == 0 {
                        assert_eq!(
                            crate::ncclSend(
                                sub_send,
                                p2p_elems,
                                crate::NcclDataTypeT::ncclFloat32 as c_int,
                                (rank + 1) as c_int,
                                comm,
                                core::ptr::null_mut(),
                            ),
                            NcclResultT::ncclSuccess
                        );
                    } else {
                        assert_eq!(
                            crate::ncclRecv(
                                d_recv,
                                p2p_elems,
                                crate::NcclDataTypeT::ncclFloat32 as c_int,
                                (rank - 1) as c_int,
                                comm,
                                core::ptr::null_mut(),
                            ),
                            NcclResultT::ncclSuccess
                        );
                        let mut ug_out = vec![0.0f32; p2p_elems];
                        assert_eq!(
                            cudaMemcpy(
                                ug_out.as_mut_ptr().cast(),
                                d_recv,
                                p2p_elems * 4,
                                CudaMemcpyKind::DeviceToHost,
                            ),
                            CudaErrorT::CudaSuccess
                        );
                        assert_eq!(ug_out[0], ((rank - 1) as f32) * 100.0);
                    }

                    // 3a. `ncclAllReduce` (`f32` Sum)
                    let ar_elems = 32usize;
                    let ar_in: Vec<f32> = (0..ar_elems)
                        .map(|i| ((rank + 1) as f32) * 10.0 + (i as f32))
                        .collect();
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            ar_in.as_ptr().cast(),
                            ar_elems * 4,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        crate::ncclAllReduce(
                            d_send,
                            d_recv,
                            ar_elems,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            crate::NcclRedOpT::ncclSum as c_int,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut ar_out = vec![0.0f32; ar_elems];
                    assert_eq!(
                        cudaMemcpy(
                            ar_out.as_mut_ptr().cast(),
                            d_recv,
                            ar_elems * 4,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    for (i, &v) in ar_out.iter().enumerate() {
                        // (10 + 20 + 30 + 40) + 4 * i = 100 + 4 * i
                        assert!((v - (100.0 + 4.0 * (i as f32))).abs() < 1e-5);
                    }

                    // 3b. `ncclAllReduce` (`f16` Sum & `f16` Avg with single-rounding IEEE RNE)
                    // Sum vector: rank 0 has 1.0 (0x3C00), ranks 1..=3 each have 2^-12 (0x0C00 = 0.25 ULP).
                    // Pairwise f16 rounding would lose all three 0.25-ULP increments -> 0x3C00,
                    // whereas f32 accumulation + single RNE rounding yields 1.0 + 0.75 ULP -> 0x3C01!
                    let f16_sum_in: [u16; 4] = if rank == 0 {
                        [0x3C00, 0x3C00, 0x4000, 0x3800]
                    } else {
                        [0x0C00, 0x3C00, 0x4000, 0x3800]
                    };
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            f16_sum_in.as_ptr().cast(),
                            8,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        crate::ncclAllReduce(
                            d_send,
                            d_recv,
                            4,
                            crate::NcclDataTypeT::ncclFloat16 as c_int,
                            crate::NcclRedOpT::ncclSum as c_int,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut f16_sum_out = [0u16; 4];
                    assert_eq!(
                        cudaMemcpy(
                            f16_sum_out.as_mut_ptr().cast(),
                            d_recv,
                            8,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    // [0]: 0x3C01, [1]: 4.0 (0x4400), [2]: 8.0 (0x4800), [3]: 2.0 (0x4000)
                    assert_eq!(f16_sum_out, [0x3C01, 0x4400, 0x4800, 0x4000]);

                    // `f16` Avg RNE ties-to-even across 4 ranks:
                    // idx 0: (1.0 + 1.0 + 1.0 + (1.0 + 4 ULP)) / 4 = 1.0 + 1 ULP -> 0x3C01
                    // idx 1: (1.0 + 1.0 + 1.0 + (1.0 + 2 ULP)) / 4 = 1.0 + 0.5 ULP -> tie to even 0x3C00
                    // idx 2: ((1+1ULP)*3 + (1+3ULP)) / 4 = 1.0 + 1.5 ULP -> tie to even 0x3C02
                    let f16_avg_in: [u16; 3] = if rank < 3 {
                        [0x3C00, 0x3C00, 0x3C01]
                    } else {
                        [0x3C04, 0x3C02, 0x3C03]
                    };
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            f16_avg_in.as_ptr().cast(),
                            6,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        crate::ncclAllReduce(
                            d_send,
                            d_recv,
                            3,
                            crate::NcclDataTypeT::ncclFloat16 as c_int,
                            crate::NcclRedOpT::ncclAvg as c_int,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut f16_avg_out = [0u16; 3];
                    assert_eq!(
                        cudaMemcpy(
                            f16_avg_out.as_mut_ptr().cast(),
                            d_recv,
                            6,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(f16_avg_out, [0x3C01, 0x3C00, 0x3C02]);

                    // 3c. Grouped `ncclAllReduce` (`i32` Max) + `ncclBroadcast` (from root = 2)
                    let i32_in: [i32; 4] = [
                        (rank as i32) * 10 - 50,
                        100 - (rank as i32) * 7,
                        if rank == 2 { 9999 } else { -100 },
                        -(rank as i32),
                    ];
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            i32_in.as_ptr().cast(),
                            16,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    let bcast_src = ((d_send as usize) + 128) as *mut c_void;
                    let bcast_dst = ((d_recv as usize) + 128) as *mut c_void;
                    let bcast_in: [f32; 4] = if rank == 2 {
                        [3.5, -12.25, 42.0, 777.0]
                    } else {
                        [0.0; 4]
                    };
                    assert_eq!(
                        cudaMemcpy(
                            bcast_src,
                            bcast_in.as_ptr().cast(),
                            16,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );

                    assert_eq!(crate::ncclGroupStart(), NcclResultT::ncclSuccess);
                    assert_eq!(
                        crate::ncclAllReduce(
                            d_send,
                            d_recv,
                            4,
                            crate::NcclDataTypeT::ncclInt32 as c_int,
                            crate::NcclRedOpT::ncclMax as c_int,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        crate::ncclBroadcast(
                            bcast_src,
                            bcast_dst,
                            4,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            2,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(crate::ncclGroupEnd(), NcclResultT::ncclSuccess);

                    let mut i32_out = [0i32; 4];
                    let mut bcast_out = [0.0f32; 4];
                    assert_eq!(
                        cudaMemcpy(
                            i32_out.as_mut_ptr().cast(),
                            d_recv,
                            16,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        cudaMemcpy(
                            bcast_out.as_mut_ptr().cast(),
                            bcast_dst,
                            16,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(i32_out, [-20, 100, 9999, 0]);
                    assert_eq!(bcast_out, [3.5, -12.25, 42.0, 777.0]);

                    // 3d. `ncclReduce` (`f32` Sum) to `root = 3` (null `recvbuff` on non-root ranks)
                    let red_in: [f32; 4] = [
                        (rank + 1) as f32,
                        ((rank + 1) * 2) as f32,
                        ((rank + 1) * 3) as f32,
                        ((rank + 1) * 4) as f32,
                    ];
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            red_in.as_ptr().cast(),
                            16,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    let red_recv = if rank == 3 {
                        d_recv
                    } else {
                        core::ptr::null_mut()
                    };
                    assert_eq!(
                        crate::ncclReduce(
                            d_send,
                            red_recv,
                            4,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            crate::NcclRedOpT::ncclSum as c_int,
                            3,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    if rank == 3 {
                        let mut red_out = [0.0f32; 4];
                        assert_eq!(
                            cudaMemcpy(
                                red_out.as_mut_ptr().cast(),
                                d_recv,
                                16,
                                CudaMemcpyKind::DeviceToHost,
                            ),
                            CudaErrorT::CudaSuccess
                        );
                        assert_eq!(red_out, [10.0, 20.0, 30.0, 40.0]);
                    }

                    // 3e. `ncclAllGather` (8 f32 per rank -> 32 f32 on every rank)
                    let ag_in: Vec<f32> =
                        (0..8).map(|i| (rank as f32) * 10.0 + (i as f32)).collect();
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            ag_in.as_ptr().cast(),
                            32,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        crate::ncclAllGather(
                            d_send,
                            d_recv,
                            8,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut ag_out = vec![0.0f32; 32];
                    assert_eq!(
                        cudaMemcpy(
                            ag_out.as_mut_ptr().cast(),
                            d_recv,
                            128,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    for src_r in 0..4 {
                        for j in 0..8 {
                            assert_eq!(ag_out[src_r * 8 + j], (src_r as f32) * 10.0 + (j as f32));
                        }
                    }

                    // 3f. `ncclReduceScatter` (32 f32 per rank -> 8 f32 per rank, Sum)
                    let rs_in: Vec<f32> = (0..32)
                        .map(|idx| ((rank + 1) as f32) * 100.0 + (idx as f32))
                        .collect();
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            rs_in.as_ptr().cast(),
                            128,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        crate::ncclReduceScatter(
                            d_send,
                            d_recv,
                            8,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            crate::NcclRedOpT::ncclSum as c_int,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut rs_out = vec![0.0f32; 8];
                    assert_eq!(
                        cudaMemcpy(
                            rs_out.as_mut_ptr().cast(),
                            d_recv,
                            32,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    for (j, &v) in rs_out.iter().enumerate() {
                        let idx = rank * 8 + j;
                        // sum_{r=0..3} ((r+1)*100 + idx) = 1000 + 4 * idx
                        assert_eq!(v, 1000.0 + 4.0 * (idx as f32));
                    }

                    // 3g. `ncclAlltoAll` & `ncclGather` (root = 1)
                    let a2a_in: Vec<i32> = (0..16i32)
                        .map(|i| (rank as i32) * 100 + i)
                        .collect();
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            a2a_in.as_ptr().cast(),
                            64,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        crate::ncclAlltoAll(
                            d_send,
                            d_recv,
                            4,
                            crate::NcclDataTypeT::ncclInt32 as c_int,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut a2a_out = [0i32; 16];
                    assert_eq!(
                        cudaMemcpy(
                            a2a_out.as_mut_ptr().cast(),
                            d_recv,
                            64,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    for src_r in 0..4 {
                        for j in 0..4 {
                            let expected =
                                (src_r as i32) * 100 + ((rank * 4 + j) as i32);
                            assert_eq!(a2a_out[src_r * 4 + j], expected);
                        }
                    }

                    let gather_recv = if rank == 1 {
                        d_recv
                    } else {
                        core::ptr::null_mut()
                    };
                    assert_eq!(
                        crate::ncclGather(
                            d_send,
                            gather_recv,
                            4,
                            crate::NcclDataTypeT::ncclInt32 as c_int,
                            1,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    if rank == 1 {
                        let mut g_out = [0i32; 16];
                        assert_eq!(
                            cudaMemcpy(
                                g_out.as_mut_ptr().cast(),
                                d_recv,
                                64,
                                CudaMemcpyKind::DeviceToHost,
                            ),
                            CudaErrorT::CudaSuccess
                        );
                        for src_r in 0..4 {
                            for j in 0..4 {
                                assert_eq!(g_out[src_r * 4 + j], (src_r as i32) * 100 + (j as i32));
                            }
                        }
                    }

                    // 4. Explicit `ncclCommDeregister` on `reg_send` + ephemeral MR fallback check
                    // (intentionally leave `reg_recv` registered to verify `ncclCommDestroy` cleans it up!).
                    assert_eq!(
                        crate::ncclCommDeregister(comm, reg_send),
                        NcclResultT::ncclSuccess
                    );
                    bar.wait();
                    let reg_before_ephemeral = SIM_RDMA.reg_mr_calls.load(Ordering::SeqCst);
                    bar.wait();

                    assert_eq!(crate::ncclGroupStart(), NcclResultT::ncclSuccess);
                    assert_eq!(
                        crate::ncclSend(
                            d_send,
                            4,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            next,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        crate::ncclRecv(
                            d_recv,
                            4,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            prev,
                            comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(crate::ncclGroupEnd(), NcclResultT::ncclSuccess);

                    bar.wait();
                    if rank == 0 {
                        // Each rank registered 1 ephemeral MR for `d_send` (4 total) and reused `reg_recv`,
                        // and all 4 ephemeral MRs were immediately deregistered once polling completed!
                        assert_eq!(
                            SIM_RDMA.reg_mr_calls.load(Ordering::SeqCst),
                            reg_before_ephemeral + 4
                        );
                        assert_eq!(SIM_RDMA.active_mrs.load(Ordering::SeqCst), 4);
                    }
                    bar.wait();

                    // 5a. `ncclCommSplit` into two 2-rank RDMA sub-communicators (`{0, 1}` and `{2, 3}`)
                    // with reversed keys (`3 - rank`), then run `ncclAllReduce` on both split comms!
                    let color = (rank / 2) as c_int;
                    let key = (3 - rank) as c_int;
                    let mut sub_comm: crate::NcclCommT = core::ptr::null_mut();
                    assert_eq!(
                        crate::ncclCommSplit(
                            comm,
                            color,
                            key,
                            &mut sub_comm,
                            core::ptr::null()
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert!(!sub_comm.is_null());

                    let mut sub_cnt: c_int = 0;
                    let mut sub_rk: c_int = -1;
                    assert_eq!(
                        crate::ncclCommCount(sub_comm, &mut sub_cnt),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(
                        crate::ncclCommUserRank(sub_comm, &mut sub_rk),
                        NcclResultT::ncclSuccess
                    );
                    assert_eq!(sub_cnt, 2);
                    // Within `{0, 1}`, rank 1 has key 2 < rank 0 key 3 -> sub_rk = 1 - (rank % 2).
                    assert_eq!(sub_rk, (1 - (rank % 2)) as c_int);

                    let split_in: [f32; 4] = [(rank as f32 + 1.0) * 100.0; 4];
                    assert_eq!(
                        cudaMemcpy(
                            d_send,
                            split_in.as_ptr().cast(),
                            16,
                            CudaMemcpyKind::HostToDevice,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(
                        crate::ncclAllReduce(
                            d_send,
                            d_recv,
                            4,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            crate::NcclRedOpT::ncclSum as c_int,
                            sub_comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut split_out = [0.0f32; 4];
                    assert_eq!(
                        cudaMemcpy(
                            split_out.as_mut_ptr().cast(),
                            d_recv,
                            16,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    let expected_split_sum = if color == 0 {
                        300.0 // ranks 0 (100) + 1 (200)
                    } else {
                        700.0 // ranks 2 (300) + 3 (400)
                    };
                    assert_eq!(split_out, [expected_split_sum; 4]);

                    // 5b. `ncclCommSplit` with `NCCL_SPLIT_NOCOLOR` (-1) on odd ranks.
                    let nocolor = if rank % 2 == 0 { 9 } else { -1 };
                    let mut even_comm: crate::NcclCommT = (0xDEADusize) as *mut c_void;
                    assert_eq!(
                        crate::ncclCommSplit(
                            comm,
                            nocolor,
                            rank as c_int,
                            &mut even_comm,
                            core::ptr::null(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    if rank % 2 == 1 {
                        assert!(even_comm.is_null());
                    } else {
                        assert!(!even_comm.is_null());
                        assert_eq!(
                            crate::ncclAllReduce(
                                d_send,
                                d_recv,
                                4,
                                crate::NcclDataTypeT::ncclFloat32 as c_int,
                                crate::NcclRedOpT::ncclSum as c_int,
                                even_comm,
                                core::ptr::null_mut(),
                            ),
                            NcclResultT::ncclSuccess
                        );
                        let mut even_out = [0.0f32; 4];
                        assert_eq!(
                            cudaMemcpy(
                                even_out.as_mut_ptr().cast(),
                                d_recv,
                                16,
                                CudaMemcpyKind::DeviceToHost,
                            ),
                            CudaErrorT::CudaSuccess
                        );
                        // ranks 0 (100) + 2 (300) = 400
                        assert_eq!(even_out, [400.0; 4]);
                        assert_eq!(crate::ncclCommDestroy(even_comm), NcclResultT::ncclSuccess);
                    }

                    // 5c. `ncclCommSplit` into four 1-rank RDMA sub-communicators (`nranks == 1` Avg check).
                    let mut singleton_comm: crate::NcclCommT = core::ptr::null_mut();
                    assert_eq!(
                        crate::ncclCommSplit(
                            comm,
                            rank as c_int,
                            0,
                            &mut singleton_comm,
                            core::ptr::null(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    assert!(!singleton_comm.is_null());
                    assert_eq!(
                        crate::ncclAllReduce(
                            d_send,
                            d_recv,
                            4,
                            crate::NcclDataTypeT::ncclFloat32 as c_int,
                            crate::NcclRedOpT::ncclAvg as c_int,
                            singleton_comm,
                            core::ptr::null_mut(),
                        ),
                        NcclResultT::ncclSuccess
                    );
                    let mut single_out = [0.0f32; 4];
                    assert_eq!(
                        cudaMemcpy(
                            single_out.as_mut_ptr().cast(),
                            d_recv,
                            16,
                            CudaMemcpyKind::DeviceToHost,
                        ),
                        CudaErrorT::CudaSuccess
                    );
                    assert_eq!(single_out, [(rank as f32 + 1.0) * 100.0; 4]);
                    assert_eq!(
                        crate::ncclCommDestroy(singleton_comm),
                        NcclResultT::ncclSuccess
                    );

                    assert_eq!(crate::ncclCommDestroy(sub_comm), NcclResultT::ncclSuccess);
                    assert_eq!(crate::ncclCommDestroy(comm), NcclResultT::ncclSuccess);
                    assert_eq!(cudaFree(d_send), CudaErrorT::CudaSuccess);
                    assert_eq!(cudaFree(d_recv), CudaErrorT::CudaSuccess);
                }));
            }
            for w in workers {
                w.join().expect("rdma worker thread");
            }
        });

        // 4 parent + 4 two-rank split + 2 even split + 4 singleton split = 14 RDMA comms!
        assert_eq!(SIM_RDMA.init_comm_calls.load(Ordering::SeqCst), 14);
        assert_eq!(SIM_RDMA.close_comm_calls.load(Ordering::SeqCst), 14);
        // Zero leaked MRs (including the 4 `reg_recv` handles cleaned up by `ncclCommDestroy`)!
        assert_eq!(SIM_RDMA.active_mrs.load(Ordering::SeqCst), 0);
        assert_eq!(
            SIM_RDMA.reg_mr_calls.load(Ordering::SeqCst),
            SIM_RDMA.dereg_mr_calls.load(Ordering::SeqCst)
        );
        assert_eq!(
            SIM_RDMA.dmabuf_registrations.load(Ordering::SeqCst),
            SIM_RDMA.reg_mr_calls.load(Ordering::SeqCst)
        );

        install_cuda_runtime_override(None);
    }
}
