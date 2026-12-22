//! Cross-process GPU memory and event IPC via Unix domain socket `SCM_RIGHTS` fd passing
//! and KFD DMA-BUF export/import.

use crate::context::Context;
use crate::error::RuntimeError;
use core::mem::size_of;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const IPC_HANDLE_BYTES: usize = 64;
const IPC_MAGIC: [u8; 8] = *b"AMDAIPC1";
const IPC_EVENT_MAGIC: [u8; 8] = *b"AMDAIEV1";

/// 64-byte wire representation shared across `cudaIpcMemHandle_t` and `CUipcMemHandle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AmdaIpcMemWireHandle {
    pub magic: [u8; 8],
    pub pid: u32,
    pub device: u32,
    pub token: u64,
    pub bo_size: u64,
    pub offset: u64,
    pub sock_id: u64,
    pub reserved: [u8; 16],
}

const _: () = assert!(size_of::<AmdaIpcMemWireHandle>() == IPC_HANDLE_BYTES);

impl AmdaIpcMemWireHandle {
    pub fn to_bytes(self) -> [u8; IPC_HANDLE_BYTES] {
        unsafe { core::mem::transmute(self) }
    }

    pub fn from_bytes(bytes: &[u8; IPC_HANDLE_BYTES]) -> Option<Self> {
        let h: Self = unsafe { core::mem::transmute(*bytes) };
        (h.magic == IPC_MAGIC && h.bo_size > 0).then_some(h)
    }
}

/// 64-byte wire representation shared across `cudaIpcEventHandle_t` and `CUipcEventHandle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AmdaIpcEventWireHandle {
    pub magic: [u8; 8],
    pub pid: u32,
    pub flags: u32,
    pub event_id: u64,
    pub reserved: [u8; 40],
}

const _: () = assert!(size_of::<AmdaIpcEventWireHandle>() == IPC_HANDLE_BYTES);

impl AmdaIpcEventWireHandle {
    pub fn new(flags: u32, event_id: u64) -> Self {
        Self {
            magic: IPC_EVENT_MAGIC,
            pid: std::process::id(),
            flags,
            event_id,
            reserved: [0u8; 40],
        }
    }

    pub fn to_bytes(self) -> [u8; IPC_HANDLE_BYTES] {
        unsafe { core::mem::transmute(self) }
    }

    pub fn from_bytes(bytes: &[u8; IPC_HANDLE_BYTES]) -> Option<Self> {
        let h: Self = unsafe { core::mem::transmute(*bytes) };
        (h.magic == IPC_EVENT_MAGIC && h.event_id != 0).then_some(h)
    }
}

#[cfg(unix)]
mod unix_scm {
    use super::*;
    use std::os::raw::{c_int, c_void};
    use std::os::unix::io::{AsRawFd, RawFd};
    use std::os::unix::net::{UnixListener, UnixStream};

    #[cfg(target_os = "linux")]
    const SOL_SOCKET: c_int = 1;
    #[cfg(target_os = "macos")]
    const SOL_SOCKET: c_int = 0xFFFF;
    const SCM_RIGHTS: c_int = 1;

    #[repr(C)]
    struct IoVec {
        iov_base: *mut c_void,
        iov_len: usize,
    }

    #[cfg(target_os = "linux")]
    #[repr(C)]
    struct MsgHdr {
        msg_name: *mut c_void,
        msg_namelen: u32,
        _pad0: u32,
        msg_iov: *mut IoVec,
        msg_iovlen: usize,
        msg_control: *mut c_void,
        msg_controllen: usize,
        msg_flags: c_int,
        _pad1: c_int,
    }

    #[cfg(target_os = "linux")]
    #[repr(C)]
    struct CmsgHdr {
        cmsg_len: usize,
        cmsg_level: c_int,
        cmsg_type: c_int,
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct MsgHdr {
        msg_name: *mut c_void,
        msg_namelen: u32,
        _pad0: u32,
        msg_iov: *mut IoVec,
        msg_iovlen: c_int,
        _pad1: c_int,
        msg_control: *mut c_void,
        msg_controllen: u32,
        msg_flags: c_int,
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct CmsgHdr {
        cmsg_len: u32,
        cmsg_level: c_int,
        cmsg_type: c_int,
    }

    #[cfg(target_os = "linux")]
    const _: () = {
        assert!(size_of::<MsgHdr>() == 56);
        assert!(size_of::<CmsgHdr>() == 16);
    };

    #[cfg(target_os = "macos")]
    const _: () = {
        assert!(size_of::<MsgHdr>() == 48);
        assert!(size_of::<CmsgHdr>() == 12);
    };

    const CMSG_HDR_LEN: usize = size_of::<CmsgHdr>();
    const CMSG_DATA_LEN: usize = CMSG_HDR_LEN + size_of::<RawFd>();
    #[cfg(target_os = "linux")]
    const CMSG_BUF_LEN: usize = 24;
    #[cfg(target_os = "macos")]
    const CMSG_BUF_LEN: usize = 16;

    extern "C" {
        fn sendmsg(socket: c_int, msg: *const MsgHdr, flags: c_int) -> isize;
        fn recvmsg(socket: c_int, msg: *mut MsgHdr, flags: c_int) -> isize;
        fn dup(fd: c_int) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    /// Sends `payload` alongside an ancillary `RawFd` via `SCM_RIGHTS` over `sock`.
    pub fn send_fd(sock: &UnixStream, fd: RawFd, payload: &[u8]) -> Result<(), RuntimeError> {
        let mut data = payload.to_vec();
        if data.is_empty() {
            data.push(0);
        }
        let mut iov = IoVec {
            iov_base: data.as_mut_ptr() as *mut c_void,
            iov_len: data.len(),
        };
        #[repr(C, align(8))]
        struct ControlBuf([u8; CMSG_BUF_LEN]);
        let mut cbuf = ControlBuf([0u8; CMSG_BUF_LEN]);

        unsafe {
            let hdr_ptr = cbuf.0.as_mut_ptr() as *mut CmsgHdr;
            (*hdr_ptr).cmsg_len = CMSG_DATA_LEN as _;
            (*hdr_ptr).cmsg_level = SOL_SOCKET;
            (*hdr_ptr).cmsg_type = SCM_RIGHTS;
            core::ptr::copy_nonoverlapping(
                &fd as *const RawFd as *const u8,
                cbuf.0.as_mut_ptr().add(CMSG_HDR_LEN),
                size_of::<RawFd>(),
            );

            let msg = MsgHdr {
                msg_name: core::ptr::null_mut(),
                msg_namelen: 0,
                _pad0: 0,
                msg_iov: &mut iov,
                msg_iovlen: 1,
                _pad1: 0,
                msg_control: cbuf.0.as_mut_ptr() as *mut c_void,
                msg_controllen: CMSG_BUF_LEN as _,
                msg_flags: 0,
            };
            let n = sendmsg(sock.as_raw_fd(), &msg, 0);
            if n < 0 {
                let err = std::io::Error::last_os_error();
                return Err(RuntimeError::InvalidArgument(format!(
                    "IPC sendmsg(SCM_RIGHTS) failed: {err}"
                )));
            }
        }
        Ok(())
    }

    /// Receives `payload` and an ancillary `RawFd` passed via `SCM_RIGHTS` over `sock`.
    pub fn recv_fd(sock: &UnixStream, payload_buf: &mut [u8]) -> Result<(usize, RawFd), RuntimeError> {
        let mut fallback = [0u8; 1];
        let buf = if payload_buf.is_empty() {
            &mut fallback[..]
        } else {
            payload_buf
        };
        let mut iov = IoVec {
            iov_base: buf.as_mut_ptr() as *mut c_void,
            iov_len: buf.len(),
        };
        #[repr(C, align(8))]
        struct ControlBuf([u8; CMSG_BUF_LEN]);
        let mut cbuf = ControlBuf([0u8; CMSG_BUF_LEN]);
        let mut msg = MsgHdr {
            msg_name: core::ptr::null_mut(),
            msg_namelen: 0,
            _pad0: 0,
            msg_iov: &mut iov,
            msg_iovlen: 1,
            _pad1: 0,
            msg_control: cbuf.0.as_mut_ptr() as *mut c_void,
            msg_controllen: CMSG_BUF_LEN as _,
            msg_flags: 0,
        };
        let n = unsafe { recvmsg(sock.as_raw_fd(), &mut msg, 0) };
        if n <= 0 {
            let err = std::io::Error::last_os_error();
            return Err(RuntimeError::InvalidArgument(format!(
                "IPC recvmsg(SCM_RIGHTS) failed: {err}"
            )));
        }
        #[allow(clippy::unnecessary_cast)]
        if (msg.msg_controllen as usize) < CMSG_DATA_LEN {
            return Err(RuntimeError::InvalidHandle("missing SCM_RIGHTS fd in IPC reply"));
        }
        let cmsg = unsafe { &*(cbuf.0.as_ptr() as *const CmsgHdr) };
        if cmsg.cmsg_level != SOL_SOCKET || cmsg.cmsg_type != SCM_RIGHTS {
            return Err(RuntimeError::InvalidHandle("unexpected control message in IPC reply"));
        }
        let mut fd: RawFd = -1;
        unsafe {
            core::ptr::copy_nonoverlapping(
                cbuf.0.as_ptr().add(CMSG_HDR_LEN),
                &mut fd as *mut RawFd as *mut u8,
                size_of::<RawFd>(),
            );
        }
        if fd < 0 {
            return Err(RuntimeError::InvalidHandle("invalid received IPC fd"));
        }
        Ok((n as usize, fd))
    }

    pub fn dup_fd(fd: RawFd) -> Result<RawFd, RuntimeError> {
        let out = unsafe { dup(fd) };
        if out < 0 {
            return Err(RuntimeError::InvalidArgument("dup() on DMA-BUF fd failed".to_owned()));
        }
        Ok(out)
    }

    pub fn close_fd(fd: RawFd) {
        if fd >= 0 {
            unsafe {
                close(fd);
            }
        }
    }

    struct ExportedEntry {
        dmabuf_fd: RawFd,
        _bo_size: usize,
        device: usize,
    }

    struct IpcServerState {
        sock_id: u64,
        exports: Mutex<HashMap<u64, ExportedEntry>>,
    }

    static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
    static IPC_SERVER: OnceLock<Result<IpcServerState, String>> = OnceLock::new();
    static IMPORTED_IPC_BASES: OnceLock<Mutex<HashMap<u64, (usize, u64)>>> = OnceLock::new();

    fn sock_path(pid: u32, sock_id: u64) -> String {
        format!("/tmp/amda-ipc-{pid}-{sock_id}.sock")
    }

    fn ensure_ipc_server() -> Result<&'static IpcServerState, RuntimeError> {
        let res = IPC_SERVER.get_or_init(|| {
            let pid = std::process::id();
            let sock_id = 0x414D_4441_0000_0001u64;
            let path = sock_path(pid, sock_id);
            let _ = std::fs::remove_file(&path);
            let listener = UnixListener::bind(&path)
                .map_err(|e| format!("failed to bind IPC listener {path}: {e}"))?;
            let state = IpcServerState {
                sock_id,
                exports: Mutex::new(HashMap::new()),
            };
            std::thread::Builder::new()
                .name("amda-ipc-broker".to_owned())
                .spawn(move || {
                    for stream in listener.incoming() {
                        let Ok(mut conn) = stream else {
                            continue;
                        };
                        let mut req = [0u8; 8];
                        if conn.read_exact(&mut req).is_err() {
                            continue;
                        }
                        let token = u64::from_le_bytes(req);
                        let fd_to_send = {
                            if let Some(Ok(srv)) = IPC_SERVER.get() {
                                let guard = srv.exports.lock().expect("ipc exports lock");
                                guard.get(&token).map(|e| e.dmabuf_fd)
                            } else {
                                None
                            }
                        };
                        if let Some(fd) = fd_to_send {
                            let _ = send_fd(&conn, fd, &[1u8; 4]);
                        } else {
                            let _ = conn.write_all(&[0u8; 4]);
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn IPC broker thread: {e}"))?;
            Ok(state)
        });
        match res {
            Ok(st) => Ok(st),
            Err(msg) => Err(RuntimeError::InvalidArgument(msg.clone())),
        }
    }

    fn imported_map() -> &'static Mutex<HashMap<u64, (usize, u64)>> {
        IMPORTED_IPC_BASES.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Exports a 64-byte cross-process CUDA IPC memory handle for device allocation `ptr`.
    pub fn export_ipc_mem_handle(
        ctx: &Context,
        ptr: u64,
    ) -> Result<[u8; IPC_HANDLE_BYTES], RuntimeError> {
        if ptr == 0 {
            return Err(RuntimeError::InvalidHandle("null device pointer for IPC export"));
        }
        let exported = ctx.backend().export_dmabuf(ctx.device_index(), ptr)?;
        let srv = match ensure_ipc_server() {
            Ok(s) => s,
            Err(e) => {
                close_fd(exported.dmabuf_fd);
                return Err(e);
            }
        };
        let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
        srv.exports.lock().expect("ipc exports lock").insert(
            token,
            ExportedEntry {
                dmabuf_fd: exported.dmabuf_fd,
                _bo_size: exported.bo_size,
                device: ctx.device_index(),
            },
        );
        ctx.mark_ipc_exported(ptr);
        let wire = AmdaIpcMemWireHandle {
            magic: IPC_MAGIC,
            pid: std::process::id(),
            device: ctx.device_index() as u32,
            token,
            bo_size: exported.bo_size as u64,
            offset: exported.offset as u64,
            sock_id: srv.sock_id,
            reserved: [0u8; 16],
        };
        Ok(wire.to_bytes())
    }

    /// Opens a 64-byte cross-process CUDA IPC memory handle inside `ctx`, returning a mapped GPU VA.
    pub fn open_ipc_mem_handle(
        ctx: &Context,
        handle_bytes: &[u8; IPC_HANDLE_BYTES],
    ) -> Result<u64, RuntimeError> {
        let wire = AmdaIpcMemWireHandle::from_bytes(handle_bytes)
            .ok_or(RuntimeError::InvalidHandle("invalid CUDA IPC memory handle"))?;
        let bo_size = usize::try_from(wire.bo_size)
            .map_err(|_| RuntimeError::InvalidArgument("IPC buffer size overflow".to_owned()))?;

        let fd = if wire.pid == std::process::id() {
            let srv = ensure_ipc_server()?;
            let guard = srv.exports.lock().expect("ipc exports lock");
            let entry = guard
                .get(&wire.token)
                .ok_or(RuntimeError::InvalidHandle("unknown local IPC token"))?;
            let _ = entry.device;
            dup_fd(entry.dmabuf_fd)?
        } else {
            let path = sock_path(wire.pid, wire.sock_id);
            let mut conn = UnixStream::connect(&path).map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed to connect IPC socket {path}: {e}"))
            })?;
            conn.write_all(&wire.token.to_le_bytes()).map_err(|e| {
                RuntimeError::InvalidArgument(format!("failed writing IPC token: {e}"))
            })?;
            let mut ack = [0u8; 4];
            let (_n, fd) = recv_fd(&conn, &mut ack)?;
            fd
        };

        let import_res = ctx
            .backend()
            .import_dmabuf(ctx.device_index(), fd, bo_size, 4096);
        close_fd(fd);
        let base_va = import_res?;
        let user_va = base_va.saturating_add(wire.offset);
        imported_map()
            .lock()
            .expect("imported ipc map lock")
            .insert(user_va, (ctx.device_index(), base_va));
        Ok(user_va)
    }

    /// Closes a GPU pointer previously opened via [`open_ipc_mem_handle`].
    pub fn close_ipc_mem_handle(ctx: &Context, ptr: u64) -> Result<(), RuntimeError> {
        let Some((dev, base_va)) = imported_map()
            .lock()
            .expect("imported ipc map lock")
            .remove(&ptr)
        else {
            return Err(RuntimeError::InvalidHandle("unknown IPC mapped pointer"));
        };
        ctx.backend()
            .close_imported_dmabuf(dev, base_va)
            .map_err(RuntimeError::from)
    }
}

#[cfg(not(unix))]
mod unix_scm {
    use super::*;
    pub fn export_ipc_mem_handle(
        _ctx: &Context,
        _ptr: u64,
    ) -> Result<[u8; IPC_HANDLE_BYTES], RuntimeError> {
        Err(RuntimeError::InvalidArgument(
            "CUDA IPC requires a Unix host".to_owned(),
        ))
    }
    pub fn open_ipc_mem_handle(
        _ctx: &Context,
        _handle_bytes: &[u8; IPC_HANDLE_BYTES],
    ) -> Result<u64, RuntimeError> {
        Err(RuntimeError::InvalidArgument(
            "CUDA IPC requires a Unix host".to_owned(),
        ))
    }
    pub fn close_ipc_mem_handle(_ctx: &Context, _ptr: u64) -> Result<(), RuntimeError> {
        Err(RuntimeError::InvalidArgument(
            "CUDA IPC requires a Unix host".to_owned(),
        ))
    }
}

#[cfg(unix)]
pub use unix_scm::{close_ipc_mem_handle, export_ipc_mem_handle, open_ipc_mem_handle, recv_fd, send_fd};
#[cfg(not(unix))]
pub use unix_scm::{close_ipc_mem_handle, export_ipc_mem_handle, open_ipc_mem_handle};

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::Runtime;
    use amda_elf::IsaTarget;
    use amda_hal::MockBackend;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;

    #[test]
    fn scm_rights_send_recv_fd_roundtrip() {
        let (sock_a, sock_b) = UnixStream::pair().expect("unix socket pair");
        let mut tmpl = b"/tmp/amda_scm_test_XXXXXX\0".to_vec();
        let raw_fd = unsafe { libc_mkstemp(tmpl.as_mut_ptr() as *mut core::ffi::c_char) };
        assert!(raw_fd >= 0);
        unsafe { libc_unlink(tmpl.as_ptr() as *const core::ffi::c_char) };
        let msg = b"hello_dmabuf";
        assert_eq!(
            unsafe { libc_write(raw_fd, msg.as_ptr() as *const core::ffi::c_void, msg.len()) },
            msg.len() as isize
        );

        send_fd(&sock_a, raw_fd, b"META").unwrap();
        let mut ack = [0u8; 8];
        let (n, got_fd) = recv_fd(&sock_b, &mut ack).unwrap();
        assert_eq!(&ack[..n], b"META");
        assert!(got_fd >= 0);

        let mut read_buf = [0u8; 12];
        assert_eq!(
            unsafe {
                libc_pread(
                    got_fd,
                    read_buf.as_mut_ptr() as *mut core::ffi::c_void,
                    read_buf.len(),
                    0,
                )
            },
            12
        );
        assert_eq!(&read_buf, msg);
        unsafe {
            libc_close(raw_fd);
            libc_close(got_fd);
        }
    }

    #[test]
    fn gfx1201_system_release_is_limited_to_live_exported_copy_destinations() {
        use crate::launch::DTOD_KERNEL_NAME;
        for isa in [IsaTarget::Gfx1201, IsaTarget::Gfx942] {
            let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(isa)));
            let ctx = rt.create_context(0).unwrap();
            let ptr = ctx.alloc(8192).unwrap();
            let private = ctx.alloc(8192).unwrap();
            let publish = |addr: u64| ctx.publish_ipc_copy(DTOD_KERNEL_NAME, &addr.to_le_bytes());
            assert!(!publish(ptr));
            export_ipc_mem_handle(&ctx, ptr + 256).unwrap();
            assert_eq!(publish(ptr), isa == IsaTarget::Gfx1201);
            assert_eq!(publish(ptr + 8176), isa == IsaTarget::Gfx1201);
            assert!(!publish(ptr + 8192));
            assert!(!publish(private));
            assert!(!ctx.publish_ipc_copy("another_kernel", &ptr.to_le_bytes()));
            ctx.free(ptr).unwrap();
            let reused = ctx.alloc(8192).unwrap();
            assert_eq!(reused, ptr);
            assert!(!publish(reused));
            ctx.free(reused).unwrap();
            ctx.free(private).unwrap();
        }
    }

    #[test]
    fn ipc_mem_handle_export_open_close_roundtrip() {
        let rt = Runtime::with_backend(Arc::new(MockBackend::with_isa(IsaTarget::Gfx942)));
        let ctx = rt.create_context(0).unwrap();
        let dev_ptr = ctx.alloc(8192).unwrap();
        let payload = [0xDEu8, 0xAD, 0xBE, 0xEF, 0x42, 0x13, 0x37, 0x99];
        ctx.copy_htod(dev_ptr + 256, &payload).unwrap();

        let handle = export_ipc_mem_handle(&ctx, dev_ptr + 256).unwrap();
        let imported = open_ipc_mem_handle(&ctx, &handle).unwrap();
        assert_ne!(imported, 0);

        let mut readback = [0u8; 8];
        ctx.copy_dtoh(&mut readback, imported).unwrap();
        assert_eq!(readback, payload);

        close_ipc_mem_handle(&ctx, imported).unwrap();
        ctx.free(dev_ptr).unwrap();
    }

    extern "C" {
        #[link_name = "mkstemp"]
        fn libc_mkstemp(template: *mut core::ffi::c_char) -> i32;
        #[link_name = "unlink"]
        fn libc_unlink(path: *const core::ffi::c_char) -> i32;
        #[link_name = "write"]
        fn libc_write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
        #[link_name = "pread"]
        fn libc_pread(fd: i32, buf: *mut core::ffi::c_void, count: usize, offset: i64) -> isize;
        #[link_name = "close"]
        fn libc_close(fd: i32) -> i32;
    }
}
