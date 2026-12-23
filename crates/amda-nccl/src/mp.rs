//! Multi-process communicator rendezvous, KFD DMA-BUF xGMI4 peer mapping,
//! and Unix-socket control fallback (`OP_SLOW_COLL`, `OP_P2P_BATCH`, `OP_SPLIT`).

use crate::{
    get_fn_sym, NcclCudaDispatchTable, NcclDataTypeT, NcclIpcMemHandle, NcclRedOpT, NcclResultT,
    NcclUniqueId, CUDA_SUCCESS, CUfunction, CUmodule, CUstream, CudaStreamT,
};
use core::ffi::{c_int, c_void};
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

const XGMI_MODULE_REQUEST: &[u8] = b"; AMDA_NCCL_XGMI_MODULE v1\0";
const XGMI_ONESHOT_WGS: u32 = 32;
const XGMI_BLOCK_THREADS: u32 = 256;
const XGMI_CTRL_BYTES: usize = 64 * 1024;
const XGMI_STAGE_PTRS_BYTE_OFF: usize = 61440;

const OP_BYE: u8 = 0;
const OP_SLOW_COLL: u8 = 1;
const OP_P2P_BATCH: u8 = 2;
const OP_SPLIT: u8 = 3;

const MODE_INPROC: u8 = 1;
const MODE_MULTIPROC: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MpCollectiveKind {
    AllReduce { op: NcclRedOpT },
    Reduce { op: NcclRedOpT, root: usize },
    Broadcast { root: usize },
    AllGather,
    ReduceScatter { op: NcclRedOpT },
    AlltoAll,
    Gather { root: usize },
}

#[derive(Clone, Copy)]
pub struct MpP2pItem {
    pub is_send: bool,
    pub ptr: u64,
    pub bytes: usize,
    pub peer: usize,
    pub stream: usize,
}

#[derive(Clone, Copy)]
struct MpXgmiRankFuncs {
    module: usize,
    oneshot: [usize; 3],       // f32, f16, bf16
    twoshot: [usize; 3],       // f32, f16, bf16
    allgather: usize,          // b128
    reducescatter: [usize; 3], // f32, f16, bf16
}

struct MpHwXgmi {
    oneshot_max_bytes: usize,
    mp_stage_bytes: usize,
    sym_self: u64,
    ctrl_self: u64,
    mp_send_self: u64,
    mp_recv_self: u64,
    stage_self: u64,
    peer_sym: [u64; 8],
    peer_ctrl: [u64; 8],
    peer_mp_send: [u64; 8],
    peer_mp_recv: [u64; 8],
    imported_vas: Vec<u64>,
    rf: MpXgmiRankFuncs,
    stage_chunk_vec16: u64,
}

pub struct MpCommState {
    pub _key: [u8; 32],
    pub rank: usize,
    pub nranks: usize,
    pub cuda_dev: c_int,
    split_seq: AtomicU32,
    ctrl_sock: Mutex<UnixStream>,
    hw_xgmi: Option<MpHwXgmi>,
    coord_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
    sock_path: PathBuf,
}

pub enum RendezvousResult {
    InProcess,
    MultiProcess(Box<MpCommState>),
}

fn fnv1a_key_hex(key: &[u8; 32]) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0xaf63bd4c8601b7df;
    for (i, &b) in key.iter().enumerate() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= u64::from(b) ^ ((i as u64).wrapping_mul(31));
        h2 = h2.wrapping_mul(0x100000001b3);
    }
    format!("{h1:016x}{h2:016x}")
}

fn sock_path_for_key(key: &[u8; 32]) -> PathBuf {
    PathBuf::from(format!("/tmp/amda-nccl-{}.sock", fnv1a_key_hex(key)))
}

fn oneshot_max_bytes() -> usize {
    std::env::var("AMDA_NCCL_ONESHOT_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(2 * 1024 * 1024)
        .clamp(64 * 1024, 16 * 1024 * 1024)
        .div_ceil(4096)
        * 4096
}

fn mp_stage_bytes() -> usize {
    let mb = std::env::var("AMDA_NCCL_MP_STAGE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(64)
        .clamp(1, 256);
    mb * 1024 * 1024
}

fn xgmi_wgs_for(default_wgs: u32) -> u32 {
    std::env::var("AMDA_NCCL_TWOSHOT_WGS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .map_or(default_wgs, |v| v.clamp(16, 512))
}

fn xgmi_twoshot_mode_flag() -> u32 {
    if std::env::var("AMDA_NCCL_TWOSHOT_MODE").as_deref() == Ok("1") {
        2
    } else {
        0
    }
}

fn xgmi_reducescatter_mode_flag() -> u32 {
    if std::env::var("AMDA_NCCL_RS_MODE").as_deref() == Ok("pull") {
        4
    } else {
        0
    }
}

fn xgmi_dtype_index(dt: NcclDataTypeT) -> Option<usize> {
    match dt {
        NcclDataTypeT::ncclFloat32 => Some(0),
        NcclDataTypeT::ncclFloat16 => Some(1),
        NcclDataTypeT::ncclBfloat16 => Some(2),
        _ => None,
    }
}

fn write_u8(s: &mut UnixStream, v: u8) -> Result<(), NcclResultT> {
    s.write_all(&[v]).map_err(|_| NcclResultT::ncclSystemError)
}

fn read_u8(s: &mut UnixStream) -> Result<u8, NcclResultT> {
    let mut b = [0u8; 1];
    s.read_exact(&mut b).map_err(|_| NcclResultT::ncclSystemError)?;
    Ok(b[0])
}

fn write_u32(s: &mut UnixStream, v: u32) -> Result<(), NcclResultT> {
    s.write_all(&v.to_le_bytes())
        .map_err(|_| NcclResultT::ncclSystemError)
}

fn read_u32(s: &mut UnixStream) -> Result<u32, NcclResultT> {
    let mut b = [0u8; 4];
    s.read_exact(&mut b).map_err(|_| NcclResultT::ncclSystemError)?;
    Ok(u32::from_le_bytes(b))
}

fn write_u64(s: &mut UnixStream, v: u64) -> Result<(), NcclResultT> {
    s.write_all(&v.to_le_bytes())
        .map_err(|_| NcclResultT::ncclSystemError)
}

fn read_u64(s: &mut UnixStream) -> Result<u64, NcclResultT> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).map_err(|_| NcclResultT::ncclSystemError)?;
    Ok(u64::from_le_bytes(b))
}

fn write_bytes_frame(s: &mut UnixStream, data: &[u8]) -> Result<(), NcclResultT> {
    write_u64(s, data.len() as u64)?;
    if !data.is_empty() {
        s.write_all(data).map_err(|_| NcclResultT::ncclSystemError)?;
    }
    Ok(())
}

fn read_bytes_frame(s: &mut UnixStream) -> Result<Vec<u8>, NcclResultT> {
    let len = read_u64(s)? as usize;
    let mut buf = vec![0u8; len];
    if len > 0 {
        s.read_exact(&mut buf)
            .map_err(|_| NcclResultT::ncclSystemError)?;
    }
    Ok(buf)
}

fn connect_with_retry(path: &PathBuf) -> Result<UnixStream, NcclResultT> {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut backoff_us = 200u64;
    loop {
        match UnixStream::connect(path) {
            Ok(s) => return Ok(s),
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(match e.kind() {
                        std::io::ErrorKind::ConnectionRefused => NcclResultT::ncclRemoteError,
                        _ => NcclResultT::ncclSystemError,
                    });
                }
                std::thread::sleep(Duration::from_micros(backoff_us));
                backoff_us = (backoff_us * 2).min(20_000);
            }
        }
    }
}

pub fn rendezvous_init(
    api: &NcclCudaDispatchTable,
    key: [u8; 32],
    nranks: usize,
    rank: usize,
    cuda_dev: c_int,
) -> Result<RendezvousResult, NcclResultT> {
    if nranks <= 1 || std::env::var("AMDA_NCCL_INPROC_ONLY").as_deref() == Ok("1") {
        return Ok(RendezvousResult::InProcess);
    }

    let path = sock_path_for_key(&key);
    let my_pid = std::process::id();

    let (mut sock, mut peer_conns_for_coord) = if rank == 0 {
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).map_err(|_| NcclResultT::ncclSystemError)?;
        let (c0, s0) = UnixStream::pair().map_err(|_| NcclResultT::ncclSystemError)?;
        let mut slots: Vec<Option<(UnixStream, u32, c_int)>> = (0..nranks).map(|_| None).collect();
        slots[0] = Some((s0, my_pid, cuda_dev));
        let mut collected = 1usize;
        while collected < nranks {
            let (mut cli, _) = listener
                .accept()
                .map_err(|_| NcclResultT::ncclSystemError)?;
            let r = read_u32(&mut cli)? as usize;
            let n = read_u32(&mut cli)? as usize;
            let pid = read_u32(&mut cli)?;
            let dev = read_u32(&mut cli)? as c_int;
            if n != nranks || r == 0 || r >= nranks || slots[r].is_some() {
                let _ = write_u8(&mut cli, 0);
                let _ = std::fs::remove_file(&path);
                return Err(NcclResultT::ncclInvalidArgument);
            }
            slots[r] = Some((cli, pid, dev));
            collected += 1;
        }
        drop(listener);

        let all_pids_same = slots
            .iter()
            .all(|s| s.as_ref().is_some_and(|x| x.1 == my_pid));
        if all_pids_same && std::env::var("AMDA_NCCL_FORCE_MP").as_deref() != Ok("1") {
            for (ref mut cli, _, _) in slots.iter_mut().skip(1).flatten() {
                let _ = write_u8(cli, MODE_INPROC);
            }
            for (ref mut cli, _, _) in slots.iter_mut().skip(1).flatten() {
                let _ = read_u8(cli);
            }
            let _ = std::fs::remove_file(&path);
            return Ok(RendezvousResult::InProcess);
        }

        for (ref mut cli, _, _) in slots.iter_mut().skip(1).flatten() {
            write_u8(cli, MODE_MULTIPROC)?;
        }
        let conns: Vec<UnixStream> = slots.into_iter().map(|s| s.unwrap().0).collect();
        (c0, Some(conns))
    } else {
        let mut cli = connect_with_retry(&path)?;
        write_u32(&mut cli, rank as u32)?;
        write_u32(&mut cli, nranks as u32)?;
        write_u32(&mut cli, my_pid)?;
        write_u32(&mut cli, cuda_dev as u32)?;
        let mode = read_u8(&mut cli)?;
        if mode == MODE_INPROC {
            let _ = write_u8(&mut cli, 1);
            return Ok(RendezvousResult::InProcess);
        }
        if mode != MODE_MULTIPROC {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        (cli, None)
    };

    // Phase 2: Exchange hardware IPC handles (or zero markers when Mock/SW).
    let hw_enabled = is_hardware_backend(api)
        && std::env::var("AMDA_NCCL_DISABLE_XGMI").as_deref() != Ok("1")
        && (2..=8).contains(&nranks)
        && api.amda_alloc_coherent_peer_vram.is_some()
        && api.cu_ipc_get_mem_handle.is_some()
        && api.cu_ipc_open_mem_handle.is_some();

    let (local_allocs, my_bundle) = if hw_enabled {
        allocate_and_export_local_xgmi(api, nranks, cuda_dev)?
    } else {
        (None, vec![0u8; 4])
    };

    let all_bundles = if let Some(ref mut conns) = peer_conns_for_coord {
        let mut gathered = vec![Vec::new(); nranks];
        gathered[0] = my_bundle;
        for r in 1..nranks {
            gathered[r] = read_bytes_frame(&mut conns[r])?;
        }
        let mut blob = Vec::new();
        blob.extend_from_slice(&(nranks as u32).to_le_bytes());
        for g in &gathered {
            blob.extend_from_slice(&(g.len() as u32).to_le_bytes());
            blob.extend_from_slice(g);
        }
        for conn in conns.iter_mut().take(nranks).skip(1) {
            write_bytes_frame(conn, &blob)?;
        }
        gathered
    } else {
        write_bytes_frame(&mut sock, &my_bundle)?;
        let blob = read_bytes_frame(&mut sock)?;
        unpack_bundles(&blob, nranks)?
    };

    let hw_xgmi = if let Some(allocs) = local_allocs {
        if all_bundles.iter().all(|b| b.len() >= 324) {
            Some(import_peer_xgmi(api, rank, nranks, cuda_dev, allocs, &all_bundles)?)
        } else {
            free_local_allocs(api, cuda_dev, allocs);
            None
        }
    } else {
        None
    };

    let coord_handle = if let Some(conns) = peer_conns_for_coord {
        let sp = path.clone();
        let h = std::thread::Builder::new()
            .name(format!("amda-nccl-mp-coord-{}", fnv1a_key_hex(&key)))
            .spawn(move || run_coordinator_loop(conns, &sp))
            .map_err(|_| NcclResultT::ncclSystemError)?;
        Mutex::new(Some(h))
    } else {
        Mutex::new(None)
    };

    Ok(RendezvousResult::MultiProcess(Box::new(MpCommState {
        _key: key,
        rank,
        nranks,
        cuda_dev,
        split_seq: AtomicU32::new(1),
        ctrl_sock: Mutex::new(sock),
        hw_xgmi,
        coord_handle,
        sock_path: path,
    })))
}

fn is_hardware_backend(api: &NcclCudaDispatchTable) -> bool {
    let Some(f) = api.amda_is_hardware_backend else {
        return false;
    };
    let mut is_hw: c_int = 0;
    (f)(&mut is_hw) == CUDA_SUCCESS && is_hw != 0
}

struct LocalXgmiAllocs {
    oneshot_max_bytes: usize,
    mp_stage_bytes: usize,
    sym: u64,
    ctrl: u64,
    mp_send: u64,
    mp_recv: u64,
    stage: u64,
    rf: MpXgmiRankFuncs,
}

fn free_local_allocs(api: &NcclCudaDispatchTable, cuda_dev: c_int, a: LocalXgmiAllocs) {
    let _ = (api.cuda_set_device)(cuda_dev);
    if a.rf.module != 0 {
        let _ = (api.cu_module_unload)(a.rf.module as CUmodule);
    }
    if let Some(f) = api.amda_free_coherent_peer_vram {
        if a.sym != 0 {
            let _ = (f)(a.sym as *mut c_void);
        }
        if a.ctrl != 0 {
            let _ = (f)(a.ctrl as *mut c_void);
        }
    }
    if a.mp_send != 0 {
        let _ = (api.cuda_free)(a.mp_send as *mut c_void);
    }
    if a.mp_recv != 0 {
        let _ = (api.cuda_free)(a.mp_recv as *mut c_void);
    }
    if a.stage != 0 {
        let _ = (api.cuda_free)(a.stage as *mut c_void);
    }
}

fn allocate_and_export_local_xgmi(
    api: &NcclCudaDispatchTable,
    nranks: usize,
    cuda_dev: c_int,
) -> Result<(Option<LocalXgmiAllocs>, Vec<u8>), NcclResultT> {
    if (api.cuda_set_device)(cuda_dev) != CUDA_SUCCESS {
        return Ok((None, vec![0u8; 4]));
    }
    let (Some(alloc_coh), Some(free_coh), Some(ipc_get)) = (
        api.amda_alloc_coherent_peer_vram,
        api.amda_free_coherent_peer_vram,
        api.cu_ipc_get_mem_handle,
    ) else {
        return Ok((None, vec![0u8; 4]));
    };

    let os_max = oneshot_max_bytes();
    let sym_bytes = os_max.saturating_mul(4);
    let stage_bytes = mp_stage_bytes();

    let mut sym_p: *mut c_void = core::ptr::null_mut();
    let mut ctrl_p: *mut c_void = core::ptr::null_mut();
    if (alloc_coh)(&mut sym_p, sym_bytes) != CUDA_SUCCESS || sym_p.is_null() {
        return Ok((None, vec![0u8; 4]));
    }
    if (alloc_coh)(&mut ctrl_p, XGMI_CTRL_BYTES) != CUDA_SUCCESS || ctrl_p.is_null() {
        let _ = (free_coh)(sym_p);
        return Ok((None, vec![0u8; 4]));
    }
    let mut mps_p: *mut c_void = core::ptr::null_mut();
    let mut mpr_p: *mut c_void = core::ptr::null_mut();
    if (api.cuda_malloc)(&mut mps_p, stage_bytes) != CUDA_SUCCESS || mps_p.is_null() {
        let _ = (free_coh)(sym_p);
        let _ = (free_coh)(ctrl_p);
        return Ok((None, vec![0u8; 4]));
    }
    if (api.cuda_malloc)(&mut mpr_p, stage_bytes) != CUDA_SUCCESS || mpr_p.is_null() {
        let _ = (api.cuda_free)(mps_p);
        let _ = (free_coh)(sym_p);
        let _ = (free_coh)(ctrl_p);
        return Ok((None, vec![0u8; 4]));
    }

    let mut stage_ptr = 0u64;
    let mut stage_chunk_bytes = 0usize;
    if nranks == 8 {
        for cb in [16 * 1024 * 1024usize, 4 * 1024 * 1024, 1024 * 1024] {
            let mut sp: *mut c_void = core::ptr::null_mut();
            if (api.cuda_malloc)(&mut sp, cb * 16) == CUDA_SUCCESS && !sp.is_null() {
                stage_ptr = sp as u64;
                stage_chunk_bytes = cb;
                break;
            }
        }
    }

    let mut module: CUmodule = core::ptr::null_mut();
    if (api.cu_module_load_data)(&mut module, XGMI_MODULE_REQUEST.as_ptr().cast()) != CUDA_SUCCESS
        || module.is_null()
    {
        if stage_ptr != 0 {
            let _ = (api.cuda_free)(stage_ptr as *mut c_void);
        }
        let _ = (api.cuda_free)(mps_p);
        let _ = (api.cuda_free)(mpr_p);
        let _ = (free_coh)(sym_p);
        let _ = (free_coh)(ctrl_p);
        return Ok((None, vec![0u8; 4]));
    }

    let Some((os0, os1, os2, ts0, ts1, ts2, ag, rs0, rs1, rs2)) = (|| {
        Some((
            get_fn_sym(api, module, c"amda_nccl_xgmi_oneshot_f32")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_oneshot_f16")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_oneshot_bf16")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_twoshot_f32")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_twoshot_f16")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_twoshot_bf16")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_allgather_b128")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_reducescatter_f32")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_reducescatter_f16")?,
            get_fn_sym(api, module, c"amda_nccl_xgmi_reducescatter_bf16")?,
        ))
    })() else {
        let _ = (api.cu_module_unload)(module);
        if stage_ptr != 0 {
            let _ = (api.cuda_free)(stage_ptr as *mut c_void);
        }
        let _ = (api.cuda_free)(mps_p);
        let _ = (api.cuda_free)(mpr_p);
        let _ = (free_coh)(sym_p);
        let _ = (free_coh)(ctrl_p);
        return Ok((None, vec![0u8; 4]));
    };

    let mut h_sym = NcclIpcMemHandle { bytes: [0u8; 64] };
    let mut h_ctrl = NcclIpcMemHandle { bytes: [0u8; 64] };
    let mut h_mps = NcclIpcMemHandle { bytes: [0u8; 64] };
    let mut h_mpr = NcclIpcMemHandle { bytes: [0u8; 64] };
    let mut h_stg = NcclIpcMemHandle { bytes: [0u8; 64] };
    if (ipc_get)(&mut h_sym, sym_p as u64) != CUDA_SUCCESS
        || (ipc_get)(&mut h_ctrl, ctrl_p as u64) != CUDA_SUCCESS
        || (ipc_get)(&mut h_mps, mps_p as u64) != CUDA_SUCCESS
        || (ipc_get)(&mut h_mpr, mpr_p as u64) != CUDA_SUCCESS
        || (stage_ptr != 0 && (ipc_get)(&mut h_stg, stage_ptr) != CUDA_SUCCESS)
    {
        let allocs = LocalXgmiAllocs {
            oneshot_max_bytes: os_max,
            mp_stage_bytes: stage_bytes,
            sym: sym_p as u64,
            ctrl: ctrl_p as u64,
            mp_send: mps_p as u64,
            mp_recv: mpr_p as u64,
            stage: stage_ptr,
            rf: MpXgmiRankFuncs {
                module: module as usize,
                oneshot: [os0, os1, os2],
                twoshot: [ts0, ts1, ts2],
                allgather: ag,
                reducescatter: [rs0, rs1, rs2],
            },
        };
        free_local_allocs(api, cuda_dev, allocs);
        return Ok((None, vec![0u8; 4]));
    }

    let mut bundle = Vec::with_capacity(324);
    bundle.extend_from_slice(&(stage_chunk_bytes as u32).to_le_bytes());
    bundle.extend_from_slice(&h_sym.bytes);
    bundle.extend_from_slice(&h_ctrl.bytes);
    bundle.extend_from_slice(&h_mps.bytes);
    bundle.extend_from_slice(&h_mpr.bytes);
    bundle.extend_from_slice(&h_stg.bytes);

    Ok((
        Some(LocalXgmiAllocs {
            oneshot_max_bytes: os_max,
            mp_stage_bytes: stage_bytes,
            sym: sym_p as u64,
            ctrl: ctrl_p as u64,
            mp_send: mps_p as u64,
            mp_recv: mpr_p as u64,
            stage: stage_ptr,
            rf: MpXgmiRankFuncs {
                module: module as usize,
                oneshot: [os0, os1, os2],
                twoshot: [ts0, ts1, ts2],
                allgather: ag,
                reducescatter: [rs0, rs1, rs2],
            },
        }),
        bundle,
    ))
}

fn unpack_bundles(blob: &[u8], nranks: usize) -> Result<Vec<Vec<u8>>, NcclResultT> {
    if blob.len() < 4 {
        return Err(NcclResultT::ncclInternalError);
    }
    let n = u32::from_le_bytes(blob[0..4].try_into().unwrap()) as usize;
    if n != nranks {
        return Err(NcclResultT::ncclInternalError);
    }
    let mut off = 4usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if off + 4 > blob.len() {
            return Err(NcclResultT::ncclInternalError);
        }
        let len = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + len > blob.len() {
            return Err(NcclResultT::ncclInternalError);
        }
        out.push(blob[off..off + len].to_vec());
        off += len;
    }
    Ok(out)
}

fn import_peer_xgmi(
    api: &NcclCudaDispatchTable,
    rank: usize,
    nranks: usize,
    cuda_dev: c_int,
    allocs: LocalXgmiAllocs,
    bundles: &[Vec<u8>],
) -> Result<MpHwXgmi, NcclResultT> {
    let ipc_open = api.cu_ipc_open_mem_handle.ok_or(NcclResultT::ncclInternalError)?;
    let _ = (api.cuda_set_device)(cuda_dev);

    let mut peer_sym = [0u64; 8];
    let mut peer_ctrl = [0u64; 8];
    let mut peer_mp_send = [0u64; 8];
    let mut peer_mp_recv = [0u64; 8];
    let mut peer_stage = [0u64; 8];
    let mut imported_vas = Vec::new();

    let min_scb = bundles
        .iter()
        .map(|b| u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize)
        .min()
        .unwrap_or(0);
    let use_stage = nranks == 8 && min_scb > 0;

    let open_h = |slice: &[u8], imported: &mut Vec<u64>| -> Result<u64, NcclResultT> {
        let mut h = NcclIpcMemHandle { bytes: [0u8; 64] };
        h.bytes.copy_from_slice(slice);
        let mut va: u64 = 0;
        if (ipc_open)(&mut va, h, 1) != CUDA_SUCCESS || va == 0 {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        imported.push(va);
        Ok(va)
    };

    for p in 0..nranks {
        if p == rank {
            peer_sym[p] = allocs.sym;
            peer_ctrl[p] = allocs.ctrl;
            peer_mp_send[p] = allocs.mp_send;
            peer_mp_recv[p] = allocs.mp_recv;
            peer_stage[p] = if use_stage { allocs.stage } else { 0 };
        } else {
            let b = &bundles[p];
            peer_sym[p] = open_h(&b[4..68], &mut imported_vas)?;
            peer_ctrl[p] = open_h(&b[68..132], &mut imported_vas)?;
            peer_mp_send[p] = open_h(&b[132..196], &mut imported_vas)?;
            peer_mp_recv[p] = open_h(&b[196..260], &mut imported_vas)?;
            if use_stage {
                peer_stage[p] = open_h(&b[260..324], &mut imported_vas)?;
            }
        }
    }
    for p in nranks..8 {
        peer_sym[p] = peer_sym[0];
        peer_ctrl[p] = peer_ctrl[0];
        peer_mp_send[p] = peer_mp_send[0];
        peer_mp_recv[p] = peer_mp_recv[0];
    }

    let stage_chunk_vec16 = if use_stage { (min_scb / 16) as u64 } else { 0 };
    let mut stage_hdr = [0u64; 9];
    stage_hdr[..8].copy_from_slice(&peer_stage);
    stage_hdr[8] = stage_chunk_vec16;
    let dst = (allocs.ctrl + XGMI_STAGE_PTRS_BYTE_OFF as u64) as *mut c_void;
    let _ = (api.cuda_memcpy)(
        dst,
        stage_hdr.as_ptr().cast(),
        core::mem::size_of_val(&stage_hdr),
        CUDA_MEMCPY_HOST_TO_DEVICE,
    );

    Ok(MpHwXgmi {
        oneshot_max_bytes: allocs.oneshot_max_bytes,
        mp_stage_bytes: allocs.mp_stage_bytes,
        sym_self: allocs.sym,
        ctrl_self: allocs.ctrl,
        mp_send_self: allocs.mp_send,
        mp_recv_self: allocs.mp_recv,
        stage_self: allocs.stage,
        peer_sym,
        peer_ctrl,
        peer_mp_send,
        peer_mp_recv,
        imported_vas,
        rf: allocs.rf,
        stage_chunk_vec16,
    })
}

impl MpCommState {
    #[allow(clippy::too_many_arguments)]
    pub fn execute_collective(
        &self,
        api: &NcclCudaDispatchTable,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        dtype: NcclDataTypeT,
        stream: CudaStreamT,
        kind: MpCollectiveKind,
    ) -> Result<(), NcclResultT> {
        if count == 0 {
            return Ok(());
        }
        let elem_sz = dtype.elem_bytes();
        let elem_bytes = count
            .checked_mul(elem_sz)
            .ok_or(NcclResultT::ncclInvalidArgument)?;

        if self
            .try_hw_xgmi_collective(api, send_ptr, recv_ptr, count, elem_bytes, dtype, stream, kind)?
        {
            return Ok(());
        }

        self.execute_slow_collective(api, send_ptr, recv_ptr, count, elem_bytes, dtype, stream, kind)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_hw_xgmi_collective(
        &self,
        api: &NcclCudaDispatchTable,
        send_ptr: u64,
        recv_ptr: u64,
        _count: usize,
        elem_bytes: usize,
        dtype: NcclDataTypeT,
        stream: CudaStreamT,
        kind: MpCollectiveKind,
    ) -> Result<bool, NcclResultT> {
        let Some(ref xgmi) = self.hw_xgmi else {
            return Ok(false);
        };
        if (elem_bytes & 15) != 0 || ((send_ptr | recv_ptr) & 15) != 0 {
            return Ok(false);
        }
        let nvec16 = (elem_bytes / 16) as u64;
        if (api.cuda_set_device)(self.cuda_dev) != CUDA_SUCCESS {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }

        match kind {
            MpCollectiveKind::AllReduce { op }
                if matches!(op, NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg) =>
            {
                let Some(dt_idx) = xgmi_dtype_index(dtype) else {
                    return Ok(false);
                };
                let is_avg_flag = u32::from(op == NcclRedOpT::ncclAvg);
                if elem_bytes <= xgmi.oneshot_max_bytes {
                    let mut s_ptr = send_ptr;
                    let mut r_ptr = recv_ptr;
                    let mut syms = xgmi.peer_sym;
                    let mut ctrls = xgmi.peer_ctrl;
                    let mut rank_u32 = self.rank as u32;
                    let mut nr_u32 = self.nranks as u32;
                    let mut nv = nvec16;
                    let mut opf = is_avg_flag;
                    let mut stride = xgmi.oneshot_max_bytes as u64;
                    let mut params: [*mut c_void; 23] = [
                        (&mut s_ptr as *mut u64).cast(),
                        (&mut r_ptr as *mut u64).cast(),
                        (&mut syms[0] as *mut u64).cast(),
                        (&mut syms[1] as *mut u64).cast(),
                        (&mut syms[2] as *mut u64).cast(),
                        (&mut syms[3] as *mut u64).cast(),
                        (&mut syms[4] as *mut u64).cast(),
                        (&mut syms[5] as *mut u64).cast(),
                        (&mut syms[6] as *mut u64).cast(),
                        (&mut syms[7] as *mut u64).cast(),
                        (&mut ctrls[0] as *mut u64).cast(),
                        (&mut ctrls[1] as *mut u64).cast(),
                        (&mut ctrls[2] as *mut u64).cast(),
                        (&mut ctrls[3] as *mut u64).cast(),
                        (&mut ctrls[4] as *mut u64).cast(),
                        (&mut ctrls[5] as *mut u64).cast(),
                        (&mut ctrls[6] as *mut u64).cast(),
                        (&mut ctrls[7] as *mut u64).cast(),
                        (&mut rank_u32 as *mut u32).cast(),
                        (&mut nr_u32 as *mut u32).cast(),
                        (&mut nv as *mut u64).cast(),
                        (&mut opf as *mut u32).cast(),
                        (&mut stride as *mut u64).cast(),
                    ];
                    if (api.cu_launch_kernel)(
                        xgmi.rf.oneshot[dt_idx] as CUfunction,
                        XGMI_ONESHOT_WGS,
                        1,
                        1,
                        XGMI_BLOCK_THREADS,
                        1,
                        1,
                        0,
                        stream as CUstream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    return Ok(true);
                }

                let Some(mcpy_async) = api.cuda_memcpy_async else {
                    return Ok(false);
                };
                let max_chunk = (xgmi.mp_stage_bytes / 16) * 16;
                let twoshot_wgs = xgmi_wgs_for(24);
                let mut opf = is_avg_flag | xgmi_twoshot_mode_flag();
                let mut nr_u32 = self.nranks as u32;
                let mut off = 0usize;
                while off < elem_bytes {
                    let chunk = (elem_bytes - off).min(max_chunk);
                    let mut nv = (chunk / 16) as u64;
                    if (mcpy_async)(
                        xgmi.mp_send_self as *mut c_void,
                        (send_ptr + off as u64) as *const c_void,
                        chunk,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    let mut s_a = xgmi.peer_mp_send;
                    let mut r_a = xgmi.peer_mp_recv;
                    let mut ctrls = xgmi.peer_ctrl;
                    let mut rank_u32 = self.rank as u32;
                    let mut params: [*mut c_void; 28] = [
                        (&mut s_a[0] as *mut u64).cast(),
                        (&mut s_a[1] as *mut u64).cast(),
                        (&mut s_a[2] as *mut u64).cast(),
                        (&mut s_a[3] as *mut u64).cast(),
                        (&mut s_a[4] as *mut u64).cast(),
                        (&mut s_a[5] as *mut u64).cast(),
                        (&mut s_a[6] as *mut u64).cast(),
                        (&mut s_a[7] as *mut u64).cast(),
                        (&mut r_a[0] as *mut u64).cast(),
                        (&mut r_a[1] as *mut u64).cast(),
                        (&mut r_a[2] as *mut u64).cast(),
                        (&mut r_a[3] as *mut u64).cast(),
                        (&mut r_a[4] as *mut u64).cast(),
                        (&mut r_a[5] as *mut u64).cast(),
                        (&mut r_a[6] as *mut u64).cast(),
                        (&mut r_a[7] as *mut u64).cast(),
                        (&mut ctrls[0] as *mut u64).cast(),
                        (&mut ctrls[1] as *mut u64).cast(),
                        (&mut ctrls[2] as *mut u64).cast(),
                        (&mut ctrls[3] as *mut u64).cast(),
                        (&mut ctrls[4] as *mut u64).cast(),
                        (&mut ctrls[5] as *mut u64).cast(),
                        (&mut ctrls[6] as *mut u64).cast(),
                        (&mut ctrls[7] as *mut u64).cast(),
                        (&mut rank_u32 as *mut u32).cast(),
                        (&mut nr_u32 as *mut u32).cast(),
                        (&mut nv as *mut u64).cast(),
                        (&mut opf as *mut u32).cast(),
                    ];
                    if (api.cu_launch_kernel)(
                        xgmi.rf.twoshot[dt_idx] as CUfunction,
                        twoshot_wgs,
                        1,
                        1,
                        XGMI_BLOCK_THREADS,
                        1,
                        1,
                        0,
                        stream as CUstream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    if (mcpy_async)(
                        (recv_ptr + off as u64) as *mut c_void,
                        xgmi.mp_recv_self as *const c_void,
                        chunk,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    off += chunk;
                }
                let _ = xgmi.stage_chunk_vec16;
                Ok(true)
            }
            MpCollectiveKind::AllGather => {
                let Some(mcpy_async) = api.cuda_memcpy_async else {
                    return Ok(false);
                };
                let max_slice = ((xgmi.mp_stage_bytes / self.nranks) / 16) * 16;
                if max_slice == 0 {
                    return Ok(false);
                }
                let wgs = xgmi_wgs_for(48);
                let mut nr_u32 = self.nranks as u32;
                let mut opf = 0u32;
                let mut off = 0usize;
                while off < elem_bytes {
                    let chunk = (elem_bytes - off).min(max_slice);
                    let mut slice_nv = (chunk / 16) as u64;
                    if (mcpy_async)(
                        xgmi.mp_send_self as *mut c_void,
                        (send_ptr + off as u64) as *const c_void,
                        chunk,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    let mut s_a = xgmi.peer_mp_send;
                    let mut r_a = xgmi.peer_mp_recv;
                    let mut ctrls = xgmi.peer_ctrl;
                    let mut rank_u32 = self.rank as u32;
                    let mut params: [*mut c_void; 28] = [
                        (&mut s_a[0] as *mut u64).cast(),
                        (&mut s_a[1] as *mut u64).cast(),
                        (&mut s_a[2] as *mut u64).cast(),
                        (&mut s_a[3] as *mut u64).cast(),
                        (&mut s_a[4] as *mut u64).cast(),
                        (&mut s_a[5] as *mut u64).cast(),
                        (&mut s_a[6] as *mut u64).cast(),
                        (&mut s_a[7] as *mut u64).cast(),
                        (&mut r_a[0] as *mut u64).cast(),
                        (&mut r_a[1] as *mut u64).cast(),
                        (&mut r_a[2] as *mut u64).cast(),
                        (&mut r_a[3] as *mut u64).cast(),
                        (&mut r_a[4] as *mut u64).cast(),
                        (&mut r_a[5] as *mut u64).cast(),
                        (&mut r_a[6] as *mut u64).cast(),
                        (&mut r_a[7] as *mut u64).cast(),
                        (&mut ctrls[0] as *mut u64).cast(),
                        (&mut ctrls[1] as *mut u64).cast(),
                        (&mut ctrls[2] as *mut u64).cast(),
                        (&mut ctrls[3] as *mut u64).cast(),
                        (&mut ctrls[4] as *mut u64).cast(),
                        (&mut ctrls[5] as *mut u64).cast(),
                        (&mut ctrls[6] as *mut u64).cast(),
                        (&mut ctrls[7] as *mut u64).cast(),
                        (&mut rank_u32 as *mut u32).cast(),
                        (&mut nr_u32 as *mut u32).cast(),
                        (&mut slice_nv as *mut u64).cast(),
                        (&mut opf as *mut u32).cast(),
                    ];
                    if (api.cu_launch_kernel)(
                        xgmi.rf.allgather as CUfunction,
                        wgs,
                        1,
                        1,
                        XGMI_BLOCK_THREADS,
                        1,
                        1,
                        0,
                        stream as CUstream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    if off == 0 && chunk == elem_bytes {
                        if (mcpy_async)(
                            recv_ptr as *mut c_void,
                            xgmi.mp_recv_self as *const c_void,
                            chunk * self.nranks,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ) != CUDA_SUCCESS
                        {
                            return Err(NcclResultT::ncclUnhandledCudaError);
                        }
                    } else {
                        for src_r in 0..self.nranks {
                            if (mcpy_async)(
                                (recv_ptr + (src_r * elem_bytes + off) as u64) as *mut c_void,
                                (xgmi.mp_recv_self + (src_r * chunk) as u64) as *const c_void,
                                chunk,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            ) != CUDA_SUCCESS
                            {
                                return Err(NcclResultT::ncclUnhandledCudaError);
                            }
                        }
                    }
                    off += chunk;
                }
                Ok(true)
            }
            MpCollectiveKind::ReduceScatter { op }
                if matches!(op, NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg) =>
            {
                let Some(dt_idx) = xgmi_dtype_index(dtype) else {
                    return Ok(false);
                };
                let Some(mcpy_async) = api.cuda_memcpy_async else {
                    return Ok(false);
                };
                let max_slice = ((xgmi.mp_stage_bytes / self.nranks) / 16) * 16;
                if max_slice == 0 {
                    return Ok(false);
                }
                let rs_mode_flag = xgmi_reducescatter_mode_flag();
                let default_wgs = if elem_bytes <= 2 * 1024 * 1024 || rs_mode_flag != 0 {
                    24
                } else {
                    48
                };
                let wgs = xgmi_wgs_for(default_wgs);
                let mut nr_u32 = self.nranks as u32;
                let mut opf = u32::from(op == NcclRedOpT::ncclAvg) | rs_mode_flag;
                let mut off = 0usize;
                while off < elem_bytes {
                    let chunk = (elem_bytes - off).min(max_slice);
                    let mut slice_nv = (chunk / 16) as u64;
                    if off == 0 && chunk == elem_bytes {
                        if (mcpy_async)(
                            xgmi.mp_send_self as *mut c_void,
                            send_ptr as *const c_void,
                            chunk * self.nranks,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ) != CUDA_SUCCESS
                        {
                            return Err(NcclResultT::ncclUnhandledCudaError);
                        }
                    } else {
                        for dst_r in 0..self.nranks {
                            if (mcpy_async)(
                                (xgmi.mp_send_self + (dst_r * chunk) as u64) as *mut c_void,
                                (send_ptr + (dst_r * elem_bytes + off) as u64) as *const c_void,
                                chunk,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            ) != CUDA_SUCCESS
                            {
                                return Err(NcclResultT::ncclUnhandledCudaError);
                            }
                        }
                    }
                    let mut s_a = xgmi.peer_mp_send;
                    let mut r_a = xgmi.peer_mp_recv;
                    let mut ctrls = xgmi.peer_ctrl;
                    let mut rank_u32 = self.rank as u32;
                    let mut params: [*mut c_void; 28] = [
                        (&mut s_a[0] as *mut u64).cast(),
                        (&mut s_a[1] as *mut u64).cast(),
                        (&mut s_a[2] as *mut u64).cast(),
                        (&mut s_a[3] as *mut u64).cast(),
                        (&mut s_a[4] as *mut u64).cast(),
                        (&mut s_a[5] as *mut u64).cast(),
                        (&mut s_a[6] as *mut u64).cast(),
                        (&mut s_a[7] as *mut u64).cast(),
                        (&mut r_a[0] as *mut u64).cast(),
                        (&mut r_a[1] as *mut u64).cast(),
                        (&mut r_a[2] as *mut u64).cast(),
                        (&mut r_a[3] as *mut u64).cast(),
                        (&mut r_a[4] as *mut u64).cast(),
                        (&mut r_a[5] as *mut u64).cast(),
                        (&mut r_a[6] as *mut u64).cast(),
                        (&mut r_a[7] as *mut u64).cast(),
                        (&mut ctrls[0] as *mut u64).cast(),
                        (&mut ctrls[1] as *mut u64).cast(),
                        (&mut ctrls[2] as *mut u64).cast(),
                        (&mut ctrls[3] as *mut u64).cast(),
                        (&mut ctrls[4] as *mut u64).cast(),
                        (&mut ctrls[5] as *mut u64).cast(),
                        (&mut ctrls[6] as *mut u64).cast(),
                        (&mut ctrls[7] as *mut u64).cast(),
                        (&mut rank_u32 as *mut u32).cast(),
                        (&mut nr_u32 as *mut u32).cast(),
                        (&mut slice_nv as *mut u64).cast(),
                        (&mut opf as *mut u32).cast(),
                    ];
                    if (api.cu_launch_kernel)(
                        xgmi.rf.reducescatter[dt_idx] as CUfunction,
                        wgs,
                        1,
                        1,
                        XGMI_BLOCK_THREADS,
                        1,
                        1,
                        0,
                        stream as CUstream,
                        params.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    if (mcpy_async)(
                        (recv_ptr + off as u64) as *mut c_void,
                        xgmi.mp_recv_self as *const c_void,
                        chunk,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ) != CUDA_SUCCESS
                    {
                        return Err(NcclResultT::ncclUnhandledCudaError);
                    }
                    off += chunk;
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_slow_collective(
        &self,
        api: &NcclCudaDispatchTable,
        send_ptr: u64,
        recv_ptr: u64,
        count: usize,
        elem_bytes: usize,
        dtype: NcclDataTypeT,
        stream: CudaStreamT,
        kind: MpCollectiveKind,
    ) -> Result<(), NcclResultT> {
        if (api.cuda_set_device)(self.cuda_dev) != CUDA_SUCCESS
            || (api.cuda_stream_synchronize)(stream) != CUDA_SUCCESS
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }

        let send_bytes = match kind {
            MpCollectiveKind::Broadcast { root } => {
                if self.rank == root {
                    elem_bytes
                } else {
                    0
                }
            }
            MpCollectiveKind::ReduceScatter { .. } | MpCollectiveKind::AlltoAll => {
                elem_bytes * self.nranks
            }
            MpCollectiveKind::AllReduce { .. }
            | MpCollectiveKind::Reduce { .. }
            | MpCollectiveKind::AllGather
            | MpCollectiveKind::Gather { .. } => elem_bytes,
        };
        let mut h_send = vec![0u8; send_bytes];
        if send_bytes > 0
            && (api.cuda_memcpy)(
                h_send.as_mut_ptr().cast(),
                send_ptr as *const c_void,
                send_bytes,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            ) != CUDA_SUCCESS
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }

        let (ktag, rop_raw, root_u32) = match kind {
            MpCollectiveKind::AllReduce { op } => (0u8, op as u8, 0u32),
            MpCollectiveKind::Reduce { op, root } => (1u8, op as u8, root as u32),
            MpCollectiveKind::Broadcast { root } => (2u8, 0u8, root as u32),
            MpCollectiveKind::AllGather => (3u8, 0u8, 0u32),
            MpCollectiveKind::ReduceScatter { op } => (4u8, op as u8, 0u32),
            MpCollectiveKind::AlltoAll => (5u8, 0u8, 0u32),
            MpCollectiveKind::Gather { root } => (6u8, 0u8, root as u32),
        };

        let h_recv = {
            let mut sock = self.ctrl_sock.lock().expect("ctrl_sock lock");
            write_u8(&mut sock, OP_SLOW_COLL)?;
            write_u8(&mut sock, ktag)?;
            write_u8(&mut sock, dtype as u8)?;
            write_u8(&mut sock, rop_raw)?;
            write_u32(&mut sock, root_u32)?;
            write_u64(&mut sock, count as u64)?;
            write_bytes_frame(&mut sock, &h_send)?;
            let status = read_u8(&mut sock)?;
            if status != 0 {
                return Err(NcclResultT::ncclInvalidArgument);
            }
            read_bytes_frame(&mut sock)?
        };

        if !h_recv.is_empty()
            && (api.cuda_memcpy)(
                recv_ptr as *mut c_void,
                h_recv.as_ptr().cast(),
                h_recv.len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            ) != CUDA_SUCCESS
        {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        Ok(())
    }

    pub fn execute_p2p_batch(
        &self,
        api: &NcclCudaDispatchTable,
        items: &[MpP2pItem],
    ) -> Result<(), NcclResultT> {
        if items.is_empty() {
            return Ok(());
        }
        if (api.cuda_set_device)(self.cuda_dev) != CUDA_SUCCESS {
            return Err(NcclResultT::ncclUnhandledCudaError);
        }
        for item in items {
            if (api.cuda_stream_synchronize)(item.stream as CudaStreamT) != CUDA_SUCCESS {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
        }

        let mut send_payloads = Vec::new();
        let mut recv_slots = Vec::new();
        for item in items {
            if item.is_send {
                let mut buf = vec![0u8; item.bytes];
                if item.bytes > 0
                    && (api.cuda_memcpy)(
                        buf.as_mut_ptr().cast(),
                        item.ptr as *const c_void,
                        item.bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                    ) != CUDA_SUCCESS
                {
                    return Err(NcclResultT::ncclUnhandledCudaError);
                }
                send_payloads.push((item.peer as u32, buf));
            } else {
                recv_slots.push((item.peer as u32, item.ptr, item.bytes));
            }
        }

        let recv_datas = {
            let mut sock = self.ctrl_sock.lock().expect("ctrl_sock lock");
            write_u8(&mut sock, OP_P2P_BATCH)?;
            write_u32(&mut sock, send_payloads.len() as u32)?;
            for (peer, data) in &send_payloads {
                write_u32(&mut sock, *peer)?;
                write_bytes_frame(&mut sock, data)?;
            }
            write_u32(&mut sock, recv_slots.len() as u32)?;
            for (peer, _, bytes) in &recv_slots {
                write_u32(&mut sock, *peer)?;
                write_u64(&mut sock, *bytes as u64)?;
            }
            let st = read_u8(&mut sock)?;
            if st != 0 {
                return Err(NcclResultT::ncclInvalidUsage);
            }
            let mut out = Vec::with_capacity(recv_slots.len());
            for _ in 0..recv_slots.len() {
                out.push(read_bytes_frame(&mut sock)?);
            }
            out
        };

        for ((_, ptr, expected_len), data) in recv_slots.into_iter().zip(recv_datas) {
            if data.len() != expected_len {
                return Err(NcclResultT::ncclInvalidUsage);
            }
            if expected_len > 0
                && (api.cuda_memcpy)(
                    ptr as *mut c_void,
                    data.as_ptr().cast(),
                    expected_len,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                ) != CUDA_SUCCESS
            {
                return Err(NcclResultT::ncclUnhandledCudaError);
            }
        }
        Ok(())
    }

    pub fn exchange_split(&self, color: c_int, key: c_int) -> Result<Option<(NcclUniqueId, usize, usize)>, NcclResultT> {
        let seq = self.split_seq.fetch_add(1, Ordering::Relaxed);
        let mut sock = self.ctrl_sock.lock().expect("ctrl_sock lock");
        write_u8(&mut sock, OP_SPLIT)?;
        write_u32(&mut sock, seq)?;
        write_u32(&mut sock, color as u32)?;
        write_u32(&mut sock, key as u32)?;
        let st = read_u8(&mut sock)?;
        if st != 0 {
            return Err(NcclResultT::ncclInvalidArgument);
        }
        let active = read_u8(&mut sock)?;
        if active == 0 {
            return Ok(None);
        }
        let sub_rank = read_u32(&mut sock)? as usize;
        let sub_nranks = read_u32(&mut sock)? as usize;
        let id_bytes = read_bytes_frame(&mut sock)?;
        let mut uid = NcclUniqueId::default();
        for (dst, &b) in uid.internal.iter_mut().zip(id_bytes.iter()) {
            *dst = b as core::ffi::c_char;
        }
        Ok(Some((uid, sub_rank, sub_nranks)))
    }

    pub fn shutdown(&self, api: Option<&NcclCudaDispatchTable>) {
        if let Ok(mut sock) = self.ctrl_sock.lock() {
            let _ = write_u8(&mut sock, OP_BYE);
            let _ = read_u8(&mut sock);
        }
        if let Some(h) = self.coord_handle.lock().expect("coord lock").take() {
            let _ = h.join();
        }
        if self.rank == 0 {
            let _ = std::fs::remove_file(&self.sock_path);
        }
        if let (Some(api), Some(xg)) = (api, self.hw_xgmi.as_ref()) {
            let _ = (api.cuda_set_device)(self.cuda_dev);
            if let Some(ipc_close) = api.cu_ipc_close_mem_handle {
                for &va in &xg.imported_vas {
                    let _ = (ipc_close)(va);
                }
            }
            if xg.rf.module != 0 {
                let _ = (api.cu_module_unload)(xg.rf.module as CUmodule);
            }
            if let Some(free_coh) = api.amda_free_coherent_peer_vram {
                if xg.sym_self != 0 {
                    let _ = (free_coh)(xg.sym_self as *mut c_void);
                }
                if xg.ctrl_self != 0 {
                    let _ = (free_coh)(xg.ctrl_self as *mut c_void);
                }
            }
            if xg.mp_send_self != 0 {
                let _ = (api.cuda_free)(xg.mp_send_self as *mut c_void);
            }
            if xg.mp_recv_self != 0 {
                let _ = (api.cuda_free)(xg.mp_recv_self as *mut c_void);
            }
            if xg.stage_self != 0 {
                let _ = (api.cuda_free)(xg.stage_self as *mut c_void);
            }
        }
    }
}

fn run_coordinator_loop(mut conns: Vec<UnixStream>, sock_path: &std::path::Path) {
    let n = conns.len();
    loop {
        let mut cmds = Vec::with_capacity(n);
        let mut any_closed = false;
        for c in &mut conns {
            match read_u8(c) {
                Ok(cmd) => cmds.push(cmd),
                Err(_) => {
                    any_closed = true;
                    break;
                }
            }
        }
        if any_closed {
            break;
        }
        let first = cmds[0];
        if first == OP_BYE || cmds.contains(&OP_BYE) {
            for c in &mut conns {
                let _ = write_u8(c, 0);
            }
            break;
        }
        if cmds.iter().any(|&c| c != first) {
            for c in &mut conns {
                let _ = write_u8(c, 1);
            }
            continue;
        }

        match first {
            OP_SLOW_COLL => {
                if handle_coord_slow_coll(&mut conns).is_err() {
                    break;
                }
            }
            OP_P2P_BATCH => {
                if handle_coord_p2p_batch(&mut conns).is_err() {
                    break;
                }
            }
            OP_SPLIT => {
                if handle_coord_split(&mut conns, sock_path).is_err() {
                    break;
                }
            }
            _ => {
                for c in &mut conns {
                    let _ = write_u8(c, 1);
                }
            }
        }
    }
    let _ = std::fs::remove_file(sock_path);
}

fn handle_coord_slow_coll(conns: &mut [UnixStream]) -> Result<(), NcclResultT> {
    let n = conns.len();
    let mut ktag0 = 0u8;
    let mut dt0 = 0u8;
    let mut op0 = 0u8;
    let mut root0 = 0u32;
    let mut count0 = 0u64;
    let mut payloads = Vec::with_capacity(n);

    for (r, c) in conns.iter_mut().enumerate() {
        let ktag = read_u8(c)?;
        let dt = read_u8(c)?;
        let rop = read_u8(c)?;
        let root = read_u32(c)?;
        let count = read_u64(c)?;
        let data = read_bytes_frame(c)?;
        if r == 0 {
            ktag0 = ktag;
            dt0 = dt;
            op0 = rop;
            root0 = root;
            count0 = count;
        }
        payloads.push(data);
    }

    let Some(dtype) = NcclDataTypeT::from_raw(c_int::from(dt0)) else {
        for c in conns.iter_mut() {
            let _ = write_u8(c, 1);
        }
        return Ok(());
    };
    let count = count0 as usize;
    let elem_bytes = count * dtype.elem_bytes();

    let mut replies: Vec<Vec<u8>> = vec![Vec::new(); n];
    match ktag0 {
        0 | 1 => {
            // AllReduce (0) / Reduce (1)
            let Some(rop) = NcclRedOpT::from_raw(c_int::from(op0)) else {
                for c in conns.iter_mut() {
                    let _ = write_u8(c, 1);
                }
                return Ok(());
            };
            let reduced = reduce_host_slices(&payloads, count, dtype, rop);
            if ktag0 == 0 {
                for r in replies.iter_mut() {
                    *r = reduced.clone();
                }
            } else if (root0 as usize) < n {
                replies[root0 as usize] = reduced;
            }
        }
        2 => {
            // Broadcast
            if (root0 as usize) < n {
                let src = payloads[root0 as usize].clone();
                for r in replies.iter_mut() {
                    *r = src.clone();
                }
            }
        }
        3 => {
            // AllGather
            let mut full = Vec::with_capacity(elem_bytes * n);
            for p in &payloads {
                full.extend_from_slice(p);
            }
            for r in replies.iter_mut() {
                *r = full.clone();
            }
        }
        4 => {
            // ReduceScatter
            let Some(rop) = NcclRedOpT::from_raw(c_int::from(op0)) else {
                for c in conns.iter_mut() {
                    let _ = write_u8(c, 1);
                }
                return Ok(());
            };
            for (dst_r, rep) in replies.iter_mut().enumerate() {
                let off = dst_r * elem_bytes;
                let chunks: Vec<Vec<u8>> = payloads
                    .iter()
                    .map(|p| p[off..off + elem_bytes].to_vec())
                    .collect();
                *rep = reduce_host_slices(&chunks, count, dtype, rop);
            }
        }
        5 => {
            // AlltoAll
            for (dst_r, rep) in replies.iter_mut().enumerate() {
                let mut buf = Vec::with_capacity(elem_bytes * n);
                let off = dst_r * elem_bytes;
                for p in &payloads {
                    buf.extend_from_slice(&p[off..off + elem_bytes]);
                }
                *rep = buf;
            }
        }
        6 => {
            // Gather
            if (root0 as usize) < n {
                let mut full = Vec::with_capacity(elem_bytes * n);
                for p in &payloads {
                    full.extend_from_slice(p);
                }
                replies[root0 as usize] = full;
            }
        }
        _ => {}
    }

    for (r, c) in conns.iter_mut().enumerate() {
        write_u8(c, 0)?;
        write_bytes_frame(c, &replies[r])?;
    }
    Ok(())
}

fn handle_coord_p2p_batch(conns: &mut [UnixStream]) -> Result<(), NcclResultT> {
    let n = conns.len();
    // (src_rank, dst_rank, data, used)
    let mut sends: Vec<(usize, usize, Vec<u8>, bool)> = Vec::new();
    // (dst_rank, src_rank, expected_len)
    let mut recvs: Vec<(usize, usize, usize)> = Vec::new();

    for (r, c) in conns.iter_mut().enumerate() {
        let ns = read_u32(c)? as usize;
        for _ in 0..ns {
            let peer = read_u32(c)? as usize;
            let data = read_bytes_frame(c)?;
            sends.push((r, peer, data, false));
        }
        let nr = read_u32(c)? as usize;
        for _ in 0..nr {
            let peer = read_u32(c)? as usize;
            let bytes = read_u64(c)? as usize;
            recvs.push((r, peer, bytes));
        }
    }

    let mut per_rank_replies: Vec<Vec<Vec<u8>>> = vec![Vec::new(); n];
    for (dst_r, src_r, expected_bytes) in recvs {
        if let Some(slot) = sends
            .iter_mut()
            .find(|(sr, dr, d, used)| !*used && *sr == src_r && *dr == dst_r && d.len() == expected_bytes)
        {
            slot.3 = true;
            per_rank_replies[dst_r].push(slot.2.clone());
        } else {
            for c in conns.iter_mut() {
                let _ = write_u8(c, 1);
            }
            return Ok(());
        }
    }

    for (r, c) in conns.iter_mut().enumerate() {
        write_u8(c, 0)?;
        for d in &per_rank_replies[r] {
            write_bytes_frame(c, d)?;
        }
    }
    Ok(())
}

fn handle_coord_split(
    conns: &mut [UnixStream],
    parent_sock_path: &std::path::Path,
) -> Result<(), NcclResultT> {
    let n = conns.len();
    let mut infos = Vec::with_capacity(n);
    let mut seq0 = 0u32;
    for (r, c) in conns.iter_mut().enumerate() {
        let seq = read_u32(c)?;
        let color = read_u32(c)? as c_int;
        let key = read_u32(c)? as c_int;
        if r == 0 {
            seq0 = seq;
        }
        infos.push((r, color, key));
    }

    for (r, c) in conns.iter_mut().enumerate() {
        let color = infos[r].1;
        write_u8(c, 0)?;
        if color < 0 {
            write_u8(c, 0)?;
            continue;
        }
        let mut group: Vec<(c_int, usize)> = infos
            .iter()
            .filter(|(_, col, _)| *col == color)
            .map(|&(rk, _, ky)| (ky, rk))
            .collect();
        group.sort();
        let sub_rank = group.iter().position(|(_, rk)| *rk == r).unwrap_or(0);
        let sub_nranks = group.len();
        let mut id = [0u8; crate::NCCL_UNIQUE_ID_BYTES];
        id[0..8].copy_from_slice(b"AMDASPLT");
        let path_bytes = parent_sock_path.to_string_lossy();
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in path_bytes.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        id[8..16].copy_from_slice(&h.to_le_bytes());
        id[16..20].copy_from_slice(&seq0.to_le_bytes());
        id[20..24].copy_from_slice(&(color as u32).to_le_bytes());
        write_u8(c, 1)?;
        write_u32(c, sub_rank as u32)?;
        write_u32(c, sub_nranks as u32)?;
        write_bytes_frame(c, &id)?;
    }
    Ok(())
}

pub(crate) fn reduce_host_slices(
    inputs: &[Vec<u8>],
    count: usize,
    dtype: NcclDataTypeT,
    op: NcclRedOpT,
) -> Vec<u8> {
    let elem_sz = dtype.elem_bytes();
    let n = inputs.len();
    let mut out = vec![0u8; count * elem_sz];
    for idx in 0..count {
        let off = idx * elem_sz;
        match dtype {
            NcclDataTypeT::ncclFloat32 => {
                let mut acc = f32::from_le_bytes(inputs[0][off..off + 4].try_into().unwrap());
                for p in &inputs[1..] {
                    let v = f32::from_le_bytes(p[off..off + 4].try_into().unwrap());
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc + v,
                        NcclRedOpT::ncclProd => acc * v,
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as f32;
                }
                out[off..off + 4].copy_from_slice(&acc.to_le_bytes());
            }
            NcclDataTypeT::ncclFloat64 => {
                let mut acc = f64::from_le_bytes(inputs[0][off..off + 8].try_into().unwrap());
                for p in &inputs[1..] {
                    let v = f64::from_le_bytes(p[off..off + 8].try_into().unwrap());
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc + v,
                        NcclRedOpT::ncclProd => acc * v,
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as f64;
                }
                out[off..off + 8].copy_from_slice(&acc.to_le_bytes());
            }
            NcclDataTypeT::ncclFloat16 => {
                let mut acc = f16_to_f32(u16::from_le_bytes(
                    inputs[0][off..off + 2].try_into().unwrap(),
                ));
                for p in &inputs[1..] {
                    let v = f16_to_f32(u16::from_le_bytes(p[off..off + 2].try_into().unwrap()));
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc + v,
                        NcclRedOpT::ncclProd => acc * v,
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as f32;
                }
                out[off..off + 2].copy_from_slice(&f32_to_f16(acc).to_le_bytes());
            }
            NcclDataTypeT::ncclBfloat16 => {
                let mut acc = bf16_to_f32(u16::from_le_bytes(
                    inputs[0][off..off + 2].try_into().unwrap(),
                ));
                for p in &inputs[1..] {
                    let v = bf16_to_f32(u16::from_le_bytes(p[off..off + 2].try_into().unwrap()));
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc + v,
                        NcclRedOpT::ncclProd => acc * v,
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as f32;
                }
                out[off..off + 2].copy_from_slice(&f32_to_bf16(acc).to_le_bytes());
            }
            NcclDataTypeT::ncclInt32 => {
                let mut acc = i32::from_le_bytes(inputs[0][off..off + 4].try_into().unwrap());
                for p in &inputs[1..] {
                    let v = i32::from_le_bytes(p[off..off + 4].try_into().unwrap());
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc.wrapping_add(v),
                        NcclRedOpT::ncclProd => acc.wrapping_mul(v),
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as i32;
                }
                out[off..off + 4].copy_from_slice(&acc.to_le_bytes());
            }
            NcclDataTypeT::ncclUint32 => {
                let mut acc = u32::from_le_bytes(inputs[0][off..off + 4].try_into().unwrap());
                for p in &inputs[1..] {
                    let v = u32::from_le_bytes(p[off..off + 4].try_into().unwrap());
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc.wrapping_add(v),
                        NcclRedOpT::ncclProd => acc.wrapping_mul(v),
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as u32;
                }
                out[off..off + 4].copy_from_slice(&acc.to_le_bytes());
            }
            NcclDataTypeT::ncclInt64 => {
                let mut acc = i64::from_le_bytes(inputs[0][off..off + 8].try_into().unwrap());
                for p in &inputs[1..] {
                    let v = i64::from_le_bytes(p[off..off + 8].try_into().unwrap());
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc.wrapping_add(v),
                        NcclRedOpT::ncclProd => acc.wrapping_mul(v),
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as i64;
                }
                out[off..off + 8].copy_from_slice(&acc.to_le_bytes());
            }
            NcclDataTypeT::ncclUint64 => {
                let mut acc = u64::from_le_bytes(inputs[0][off..off + 8].try_into().unwrap());
                for p in &inputs[1..] {
                    let v = u64::from_le_bytes(p[off..off + 8].try_into().unwrap());
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc.wrapping_add(v),
                        NcclRedOpT::ncclProd => acc.wrapping_mul(v),
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as u64;
                }
                out[off..off + 8].copy_from_slice(&acc.to_le_bytes());
            }
            NcclDataTypeT::ncclInt8 => {
                let mut acc = inputs[0][off] as i8;
                for p in &inputs[1..] {
                    let v = p[off] as i8;
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc.wrapping_add(v),
                        NcclRedOpT::ncclProd => acc.wrapping_mul(v),
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as i8;
                }
                out[off] = acc as u8;
            }
            NcclDataTypeT::ncclUint8 => {
                let mut acc = inputs[0][off];
                for p in &inputs[1..] {
                    let v = p[off];
                    acc = match op {
                        NcclRedOpT::ncclSum | NcclRedOpT::ncclAvg => acc.wrapping_add(v),
                        NcclRedOpT::ncclProd => acc.wrapping_mul(v),
                        NcclRedOpT::ncclMax => acc.max(v),
                        NcclRedOpT::ncclMin => acc.min(v),
                    };
                }
                if op == NcclRedOpT::ncclAvg {
                    acc /= n as u8;
                }
                out[off] = acc;
            }
        }
    }
    out
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return 0x7FC0;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF).wrapping_add(lsb) >> 16) as u16
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00;
    }
    let e16 = exp - 112;
    if e16 >= 31 {
        return sign | 0x7C00;
    }
    if e16 < -10 {
        return sign;
    }

    // Round once after the FP32 reduction. For subnormals the implicit
    // leading bit participates in rounding. Adding to the packed magnitude
    // carries across both the subnormal boundary and powers of two.
    let (magnitude, shift) = if e16 <= 0 {
        (mant | 0x0080_0000, 14 - e16)
    } else {
        (((e16 as u32) << 23) | mant, 13)
    };
    let halfway = 1u32 << (shift - 1);
    let truncated = magnitude >> shift;
    let remainder = magnitude & ((halfway << 1) - 1);
    let up = remainder > halfway || (remainder == halfway && truncated & 1 != 0);
    sign | (truncated as u16 + u16::from(up))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_rounding_including_ties_and_exponent_carries() {
        for lo in 0u16..0x7bff {
            let a = f16_to_f32(lo);
            let b = f16_to_f32(lo + 1);
            let mid = (a + b) * 0.5;
            for sign in [0, 0x8000] {
                let signed = |x: f32| if sign == 0 { x } else { -x };
                let round = |x| f32_to_f16(signed(x));
                assert_eq!(round(a), sign | lo);
                assert_eq!(round(f32::from_bits(mid.to_bits() - 1)), sign | lo);
                assert_eq!(round(mid), sign | (lo + (lo & 1)));
                assert_eq!(round(f32::from_bits(mid.to_bits() + 1)), sign | (lo + 1));
            }
        }
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn host_fp16_sum_and_average_round_once() {
        let inputs = [0x3c00u16, 0x1200].map(|v| v.to_le_bytes().to_vec());
        for (op, expected) in [(NcclRedOpT::ncclSum, 0x3c01u16), (NcclRedOpT::ncclAvg, 0x3801)] {
            assert_eq!(
                reduce_host_slices(&inputs, 1, NcclDataTypeT::ncclFloat16, op),
                expected.to_le_bytes()
            );
        }
    }
}
