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
use std::sync::{Mutex, OnceLock};

use crate::{NcclCudaDispatchTable, NcclResultT, CUDA_SUCCESS, NCCL_UNIQUE_ID_BYTES};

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

/// Registers a safe Rust transport adapter for static binaries and tests.
///
/// Returns `false` if a plugin or transport was already registered.
pub fn register_nccl_external_transport(transport: &'static dyn NcclExternalTransport) -> bool {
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

    #[test]
    fn validates_abi_adapter_and_closes_dmabuf_fd() {
        static MOCK: MockTransport = MockTransport;
        let _ = register_nccl_external_transport(&MOCK);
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
        // the external transport plugin, and unrouted collectives/P2P/split on a
        // plugin-claimed communicator must fail fast instead of deadlocking.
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

        let dummy_buf = 0x1000usize as *mut c_void;
        assert_eq!(
            crate::ncclAllReduce(
                dummy_buf,
                dummy_buf,
                4,
                crate::NcclDataTypeT::ncclFloat32 as c_int,
                crate::NcclRedOpT::ncclSum as c_int,
                gcomm,
                core::ptr::null_mut(),
            ),
            NcclResultT::ncclInvalidUsage
        );
        assert_eq!(
            crate::ncclSend(
                dummy_buf,
                4,
                crate::NcclDataTypeT::ncclFloat32 as c_int,
                1,
                gcomm,
                core::ptr::null_mut(),
            ),
            NcclResultT::ncclInvalidUsage
        );
        assert_eq!(
            crate::ncclRecv(
                dummy_buf,
                4,
                crate::NcclDataTypeT::ncclFloat32 as c_int,
                1,
                gcomm,
                core::ptr::null_mut(),
            ),
            NcclResultT::ncclInvalidUsage
        );
        let mut sub_comm: crate::NcclCommT = core::ptr::null_mut();
        assert_eq!(
            crate::ncclCommSplit(gcomm, 0, 0, &mut sub_comm, core::ptr::null()),
            NcclResultT::ncclInvalidUsage
        );
        assert_eq!(crate::ncclCommDestroy(gcomm), NcclResultT::ncclSuccess);
    }
}
