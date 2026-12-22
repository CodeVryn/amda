//! Linux `/dev/kfd` ioctl ABI definitions, `/sys/class/kfd` topology parser,
//! GPUVM virtual address management, hardware signal layout, and native Linux KFD backend.

use crate::aql::AqlPacketType;
use crate::device::{DeviceInfo, HardwareFeatures, PciAddress};
use crate::error::HalError;
use amda_elf::{HsacoImage, IsaTarget, KernelMetadata};
use core::mem::size_of;
use core::sync::atomic::AtomicI64;
use std::collections::{BTreeMap, HashMap};

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;

const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;

const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> u32 {
    (dir << IOC_DIRSHIFT)
        | ((ty as u32) << IOC_TYPESHIFT)
        | ((nr as u32) << IOC_NRSHIFT)
        | ((size as u32) << IOC_SIZESHIFT)
}

const fn iow<T>(ty: u8, nr: u8) -> u32 {
    ioc(IOC_WRITE, ty, nr, size_of::<T>())
}

const fn ior<T>(ty: u8, nr: u8) -> u32 {
    ioc(IOC_READ, ty, nr, size_of::<T>())
}

const fn iowr<T>(ty: u8, nr: u8) -> u32 {
    ioc(IOC_READ | IOC_WRITE, ty, nr, size_of::<T>())
}

pub const KFD_IOCTL_BASE: u8 = b'K';

// KFD memory allocation flags (`uapi/linux/kfd_ioctl.h`)
pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
pub const KFD_IOC_ALLOC_MEM_FLAGS_USERPTR: u32 = 1 << 2;
pub const KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL: u32 = 1 << 3;
pub const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;
pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
pub const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
pub const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
pub const KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM: u32 = 1 << 27;
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT: u32 = 1 << 24;

// KFD queue types
pub const KFD_IOC_QUEUE_TYPE_COMPUTE: u32 = 0;
pub const KFD_IOC_QUEUE_TYPE_SDMA: u32 = 1;
pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 2;

// KFD event types, doorbell slice, amd_queue_t offsets, & signal slot limits (`uapi/linux/kfd_ioctl.h`)
pub const PAGE_SIZE: usize = 4096;
pub const KFD_DOORBELL_PROCESS_SLICE: usize = 2 * PAGE_SIZE; // 8192
pub const KFD_IOC_EVENT_SIGNAL: u32 = 0;
pub const KFD_SIGNAL_EVENT_LIMIT: usize = 4096;

// HSA user-mode `amd_queue_t` (192B) layout & profiling flag
pub const AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET: usize = 64;
pub const AMD_QUEUE_GROUP_APERTURE_BASE_HI_OFFSET: usize = 72;
pub const AMD_QUEUE_PRIVATE_APERTURE_BASE_HI_OFFSET: usize = 76;
pub const AMD_QUEUE_MAX_CU_ID_OFFSET: usize = 80;
pub const AMD_QUEUE_MAX_WAVE_ID_OFFSET: usize = 84;
pub const AMD_QUEUE_READ_DISPATCH_ID_OFFSET: usize = 128;
pub const AMD_QUEUE_READ_DISPATCH_ID_FIELD_BASE_OFFSET: usize = 136;
pub const AMD_QUEUE_COMPUTE_TMPRING_SIZE_OFFSET: usize = 140;
pub const AMD_QUEUE_SCRATCH_RESOURCE_DESCRIPTOR_OFFSET: usize = 144;
pub const AMD_QUEUE_SCRATCH_BACKING_MEMORY_LOCATION_OFFSET: usize = 160;
pub const AMD_QUEUE_SCRATCH_BACKING_MEMORY_BYTE_SIZE_OFFSET: usize = 168;
pub const AMD_QUEUE_SCRATCH_WAVE64_LANE_BYTE_SIZE_OFFSET: usize = 176;
pub const AMD_QUEUE_PROPERTIES_OFFSET: usize = 180;
pub const AMD_QUEUE_STRUCT_SIZE: usize = 192;
pub const AMD_QUEUE_PROPERTIES_IS_PTR64: u32 = 1 << 1;
pub const AMD_QUEUE_PROPERTIES_ENABLE_PROFILING: u32 = 1 << 3;

// Default hardware scratch wave slots per XCC (`32` covers two full 1024-thread workgroups per XCC)
pub const KFD_DEFAULT_SCRATCH_WAVES_PER_XCC: usize = 32;
// Default per-SE scratch wave slots on GFX12 (4 SEs × 64 = 256 waves on gfx1201).
pub const KFD_GFX12_SCRATCH_WAVES_PER_SE: usize = 64;
// Default per-lane scratch bytes on GFX12 (256 waves × 4 KiB × 64 = 64 MiB on 4-SE gfx1201).
pub const KFD_GFX12_SCRATCH_LANE_BYTES: usize = 4_096;
// Wave32 waves in one maximal (1024-thread) workgroup.
pub const KFD_MAX_WAVE32_WAVES_PER_WORKGROUP: usize = 32;
pub const KFD_SCRATCH_ALIGNMENT: usize = 65_536;
// 2 MiB GPUVM L0 PDE size so queue control pointers occupy their own isolated page table.
#[cfg(target_os = "linux")]
const GPUVM_PDE_SIZE: usize = 2 * 1024 * 1024;

// KFD user-mode SDMA queue pointer offsets inside the coherent 4 KiB pointers page
pub const KFD_SDMA_RING_WPTR_OFFSET: usize = 0;
pub const KFD_SDMA_RING_RPTR_OFFSET: usize = 64;

/// `AMD_SIGNAL_KIND_USER` (HSA user-mode coherent signal).
pub const AMD_SIGNAL_KIND_USER: i64 = 1;

/// Spec-accurate 64-byte HSA signal structure read/decremented by the GPU Command Processor.
#[repr(C, align(64))]
pub struct HsaSignalStruct {
    pub kind: i64,
    pub value: AtomicI64,
    pub event_mailbox_ptr: u64,
    pub event_id: u32,
    pub reserved1: u32,
    pub start_ts: u64,
    pub end_ts: u64,
    pub queue_ptr: u64,
    pub reserved3: [u32; 2],
}

const _: () = assert!(size_of::<HsaSignalStruct>() == 64);
const _: () = assert!(core::mem::align_of::<HsaSignalStruct>() == 64);

/// `kfd_ioctl_get_version_args`
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}

/// `kfd_ioctl_create_queue_args`
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,
    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,
    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    /// `sdma_engine_id` (only meaningful for SDMA queues).
    pub sdma_engine_id: u32,
    /// Trailing field of `kfd_ioctl_create_queue_args` in current UAPI headers (`pad` on older
    /// kernels). Must be present so the ioctl argument size matches the kernel's: with an 88-byte
    /// struct, `amdkfd` copied only 88 bytes and then read `sdma_engine_id` from uninitialized
    /// kernel memory.
    pub metadata_ring_size: u32,
}

/// `kfd_ioctl_destroy_queue_args`
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}

/// `kfd_ioctl_create_event_args` (32 bytes; `include/uapi/linux/kfd_ioctl.h`)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct KfdIoctlCreateEventArgs {
    pub event_page_offset: u64,
    pub event_trigger_data: u32,
    pub event_type: u32,
    pub auto_reset: u32,
    pub node_id: u32,
    pub event_id: u32,
    pub event_slot_index: u32,
}

/// `kfd_ioctl_destroy_event_args` (8 bytes)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlDestroyEventArgs {
    pub event_id: u32,
    pub pad: u32,
}

/// `kfd_ioctl_set_event_args` (8 bytes)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlSetEventArgs {
    pub event_id: u32,
    pub pad: u32,
}

/// `kfd_event_data` (48 bytes; `uapi/linux/kfd_ioctl.h`)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdEventData {
    pub payload: [u64; 4],
    pub kfd_event_data_ext: u64,
    pub event_id: u32,
    pub pad: u32,
}

/// `kfd_ioctl_wait_events_args` (24 bytes)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlWaitEventsArgs {
    pub events_ptr: u64,
    pub num_events: u32,
    pub wait_for_all: u32,
    pub timeout: u32,
    pub wait_result: u32,
}

/// `kfd_ioctl_set_scratch_backing_va_args` (16 bytes; `uapi/linux/kfd_ioctl.h`)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct KfdIoctlSetScratchBackingVaArgs {
    pub va_addr: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

/// `kfd_process_device_apertures` (56 bytes)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdProcessDeviceApertures {
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

/// `kfd_ioctl_get_process_apertures_new_args` (16 bytes)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlGetProcessAperturesNewArgs {
    pub kfd_process_device_apertures_ptr: u64,
    pub num_of_nodes: u32,
    pub pad: u32,
}

/// `kfd_ioctl_acquire_vm_args`
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}

/// `kfd_ioctl_alloc_memory_of_gpu_args`
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlAllocMemoryOfGpuArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

/// `kfd_ioctl_free_memory_of_gpu_args`
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlFreeMemoryOfGpuArgs {
    pub handle: u64,
}

/// `kfd_ioctl_map_memory_to_gpu_args`
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlMapMemoryToGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

/// `kfd_ioctl_unmap_memory_from_gpu_args` (24 bytes)
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct KfdIoctlUnmapMemoryFromGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

/// `kfd_ioctl_import_dmabuf_args` (24 bytes; `include/uapi/linux/kfd_ioctl.h`)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct KfdIoctlImportDmabufArgs {
    pub va_addr: u64,
    pub handle: u64,
    pub gpu_id: u32,
    pub dmabuf_fd: u32,
}

/// `kfd_ioctl_export_dmabuf_args` (16 bytes; `include/uapi/linux/kfd_ioctl.h`)
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct KfdIoctlExportDmabufArgs {
    pub handle: u64,
    pub flags: u32,
    pub dmabuf_fd: u32,
}

const _: () = assert!(size_of::<KfdIoctlCreateEventArgs>() == 32);
const _: () = assert!(core::mem::align_of::<KfdIoctlCreateEventArgs>() == 8);
const _: () = assert!(core::mem::offset_of!(KfdIoctlCreateEventArgs, event_page_offset) == 0);
const _: () = assert!(core::mem::offset_of!(KfdIoctlCreateEventArgs, event_trigger_data) == 8);
const _: () = assert!(core::mem::offset_of!(KfdIoctlCreateEventArgs, event_type) == 12);
const _: () = assert!(core::mem::offset_of!(KfdIoctlCreateEventArgs, auto_reset) == 16);
const _: () = assert!(core::mem::offset_of!(KfdIoctlCreateEventArgs, node_id) == 20);
const _: () = assert!(core::mem::offset_of!(KfdIoctlCreateEventArgs, event_id) == 24);
const _: () = assert!(core::mem::offset_of!(KfdIoctlCreateEventArgs, event_slot_index) == 28);
const _: () = assert!(size_of::<KfdIoctlDestroyEventArgs>() == 8);
const _: () = assert!(size_of::<KfdIoctlSetEventArgs>() == 8);
const _: () = assert!(size_of::<KfdEventData>() == 48);
const _: () = assert!(core::mem::offset_of!(KfdEventData, event_id) == 40);
const _: () = assert!(size_of::<KfdIoctlWaitEventsArgs>() == 24);
const _: () = assert!(size_of::<KfdIoctlSetScratchBackingVaArgs>() == 16);
const _: () = assert!(size_of::<KfdProcessDeviceApertures>() == 56);
const _: () = assert!(size_of::<KfdIoctlGetProcessAperturesNewArgs>() == 16);
const _: () = assert!(size_of::<KfdIoctlUnmapMemoryFromGpuArgs>() == 24);
const _: () = assert!(size_of::<KfdIoctlImportDmabufArgs>() == 24);
const _: () = assert!(core::mem::offset_of!(KfdIoctlImportDmabufArgs, va_addr) == 0);
const _: () = assert!(core::mem::offset_of!(KfdIoctlImportDmabufArgs, handle) == 8);
const _: () = assert!(core::mem::offset_of!(KfdIoctlImportDmabufArgs, gpu_id) == 16);
const _: () = assert!(core::mem::offset_of!(KfdIoctlImportDmabufArgs, dmabuf_fd) == 20);
const _: () = assert!(size_of::<KfdIoctlExportDmabufArgs>() == 16);
const _: () = assert!(core::mem::offset_of!(KfdIoctlExportDmabufArgs, handle) == 0);
const _: () = assert!(core::mem::offset_of!(KfdIoctlExportDmabufArgs, flags) == 8);
const _: () = assert!(core::mem::offset_of!(KfdIoctlExportDmabufArgs, dmabuf_fd) == 12);

pub const AMDKFD_IOC_GET_VERSION: u32 = ior::<KfdIoctlGetVersionArgs>(KFD_IOCTL_BASE, 0x01);
pub const AMDKFD_IOC_CREATE_QUEUE: u32 = iowr::<KfdIoctlCreateQueueArgs>(KFD_IOCTL_BASE, 0x02);
pub const AMDKFD_IOC_DESTROY_QUEUE: u32 = iowr::<KfdIoctlDestroyQueueArgs>(KFD_IOCTL_BASE, 0x03);
pub const AMDKFD_IOC_CREATE_EVENT: u32 = iowr::<KfdIoctlCreateEventArgs>(KFD_IOCTL_BASE, 0x08);
pub const AMDKFD_IOC_DESTROY_EVENT: u32 = iow::<KfdIoctlDestroyEventArgs>(KFD_IOCTL_BASE, 0x09);
pub const AMDKFD_IOC_SET_EVENT: u32 = iow::<KfdIoctlSetEventArgs>(KFD_IOCTL_BASE, 0x0A);
pub const AMDKFD_IOC_WAIT_EVENTS: u32 = iowr::<KfdIoctlWaitEventsArgs>(KFD_IOCTL_BASE, 0x0C);
pub const AMDKFD_IOC_SET_SCRATCH_BACKING_VA: u32 =
    iowr::<KfdIoctlSetScratchBackingVaArgs>(KFD_IOCTL_BASE, 0x11);
pub const AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: u32 =
    iowr::<KfdIoctlGetProcessAperturesNewArgs>(KFD_IOCTL_BASE, 0x14);
pub const AMDKFD_IOC_ACQUIRE_VM: u32 = iow::<KfdIoctlAcquireVmArgs>(KFD_IOCTL_BASE, 0x15);
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: u32 =
    iowr::<KfdIoctlAllocMemoryOfGpuArgs>(KFD_IOCTL_BASE, 0x16);
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: u32 =
    iow::<KfdIoctlFreeMemoryOfGpuArgs>(KFD_IOCTL_BASE, 0x17);
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: u32 =
    iowr::<KfdIoctlMapMemoryToGpuArgs>(KFD_IOCTL_BASE, 0x18);
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: u32 =
    iowr::<KfdIoctlUnmapMemoryFromGpuArgs>(KFD_IOCTL_BASE, 0x19);
pub const AMDKFD_IOC_IMPORT_DMABUF: u32 =
    iowr::<KfdIoctlImportDmabufArgs>(KFD_IOCTL_BASE, 0x1D);
pub const AMDKFD_IOC_EXPORT_DMABUF: u32 =
    iowr::<KfdIoctlExportDmabufArgs>(KFD_IOCTL_BASE, 0x24);

// Keep IOC_NONE referenced without dead-code warnings across targets.
const _: u32 = ioc(IOC_NONE, KFD_IOCTL_BASE, 0, 0);

/// Computes `kfd_ioctl_alloc_memory_of_gpu_args.size` according to Linux `amdgpu_amdkfd_gpuvm.c`:
/// when `KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM` is set, the kernel halves `args->size` when
/// allocating the physical GEM BO (`size >>= 1`) and double-maps it across `va_reserve_len`
/// (`2 * ring_bytes`), whereas host `mmap` still maps `map_len` (`ring_bytes`).
pub const fn compute_kfd_ioc_alloc_size(
    map_len: usize,
    va_reserve_len: usize,
    flags: u32,
) -> u64 {
    if (flags & KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM) != 0 {
        va_reserve_len as u64
    } else {
        map_len as u64
    }
}

/// Selects `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` flags for APU vs discrete GPU and coherent/executable uses.
pub const fn select_kfd_alloc_flags(
    is_apu: bool,
    executable: bool,
    host_coherent_gtt: bool,
) -> u32 {
    let mut flags = KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
    if is_apu || host_coherent_gtt {
        flags |= KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
    } else {
        flags |= KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
    }
    if executable {
        flags |= KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
    }
    flags
}

/// Returns `true` when missing `HDP_MEM_FLUSH_CNTL` MMIO remap should fall back to coherent GTT.
///
/// RDNA discrete GPUs (`gfx1030` in PR #88/#91) fall back to coherent GTT when the kernel does
/// not expose `KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP`, avoiding stale HDP lines across BAR/SDMA
/// transfers. On CDNA3/CDNA4 (`gfx942`/`gfx950`), `MMIO_REMAP` returns `ENOMEM` on stock MI300X
/// kernels; forcing every allocation into coherent GTT collapses HBM3 bandwidth and GEMM
/// throughput by >100× (e.g. `662 -> 5.95 TF/s` FP16 on MI300X).
pub const fn fallback_to_gtt_without_hdp(isa: IsaTarget, has_hdp_mmio: bool) -> bool {
    !has_hdp_mmio && !matches!(isa, IsaTarget::Gfx942 | IsaTarget::Gfx950)
}

/// Returns `true` when pushing at `write_idx` will not overwrite an unread AQL ring slot.
pub const fn aql_ring_has_space(write_idx: u64, read_idx: u64, ring_cap: usize) -> bool {
    write_idx.wrapping_sub(read_idx) < (ring_cap as u64)
}

/// Builds `KfdIoctlCreateQueueArgs` for a user-mode `KFD_IOC_QUEUE_TYPE_SDMA` queue.
///
/// Per Linux `amdkfd` (`kfd_queue_acquire_buffers` in `kfd_queue.c`), SDMA queues acquire only
/// `wptr_bo` (`ptrs_gpu_va + 0`), `rptr_bo` (`ptrs_gpu_va + 64`), and `ring_bo` (`1x` GTT mapping),
/// requiring `eop_buffer_*`, `ctx_save_restore_*`, and `ctl_stack_size` to be zero.
pub const fn build_kfd_sdma_create_queue_args(
    gpu_id: u32,
    ring_gpu_va: u64,
    ring_bytes: u32,
    ptrs_gpu_va: u64,
) -> KfdIoctlCreateQueueArgs {
    KfdIoctlCreateQueueArgs {
        ring_base_address: ring_gpu_va,
        write_pointer_address: ptrs_gpu_va + KFD_SDMA_RING_WPTR_OFFSET as u64,
        read_pointer_address: ptrs_gpu_va + KFD_SDMA_RING_RPTR_OFFSET as u64,
        doorbell_offset: 0,
        ring_size: ring_bytes,
        gpu_id,
        queue_type: KFD_IOC_QUEUE_TYPE_SDMA,
        queue_percentage: 100,
        queue_priority: 7,
        queue_id: 0,
        eop_buffer_address: 0,
        eop_buffer_size: 0,
        ctx_save_restore_address: 0,
        ctx_save_restore_size: 0,
        ctl_stack_size: 0,
        sdma_engine_id: 0,
        metadata_ring_size: 0,
    }
}

/// Returns the scratch wave budget for one XCC (the `WAVES` value before encoding).
///
/// On gfx1030 and gfx11xx, the `WAVES` count is shared across shader engines: with the flat
/// default of 32 and 3–6 SEs, a 512-thread Wave32 workgroup (16 waves) that uses private memory
/// cannot fit on a single SE (`32 / 3 = 10` on RX 7800 XT gfx1101, `32 / 6 = 5` on gfx1100) and
/// the dispatch hangs silently (RX 6800 XT: `WAVES=60` hangs, `WAVES=64` runs). Reserve one full
/// 1024-thread Wave32 workgroup per SE instead.
///
/// On gfx1200/gfx1201, `WAVES` is per-SE: reserving 64 waves/SE gives 256 total waves on a
/// 4-SE gfx1201 (vs. 32 with the flat default), avoiding severe serialization on any kernel
/// that uses private scratch. Other targets keep the default.
pub const fn kfd_scratch_waves_per_xcc(isa: IsaTarget, num_shader_engines: usize) -> usize {
    let se = if num_shader_engines > 0 {
        num_shader_engines
    } else {
        1
    };
    match isa {
        IsaTarget::Gfx1030
        | IsaTarget::Gfx1100
        | IsaTarget::Gfx1101
        | IsaTarget::Gfx1102
        | IsaTarget::Gfx1103
        | IsaTarget::Gfx1150
        | IsaTarget::Gfx1151 => {
            let waves = KFD_MAX_WAVE32_WAVES_PER_WORKGROUP.saturating_mul(se);
            if waves > KFD_DEFAULT_SCRATCH_WAVES_PER_XCC {
                waves
            } else {
                KFD_DEFAULT_SCRATCH_WAVES_PER_XCC
            }
        }
        IsaTarget::Gfx1200 | IsaTarget::Gfx1201 => {
            let waves = KFD_GFX12_SCRATCH_WAVES_PER_SE.saturating_mul(se);
            if waves > KFD_DEFAULT_SCRATCH_WAVES_PER_XCC {
                waves
            } else {
                KFD_DEFAULT_SCRATCH_WAVES_PER_XCC
            }
        }
        _ => KFD_DEFAULT_SCRATCH_WAVES_PER_XCC,
    }
}

/// Returns the default per-lane private scratch size in bytes for `isa` and device memory class.
///
/// On GFX12 (`gfx1200`/`gfx1201`), pairing `4 KiB/lane` with [`KFD_GFX12_SCRATCH_WAVES_PER_SE`]
/// keeps scratch VRAM at `64 MiB` on a 4-SE `gfx1201` (`256` waves) and `32 MiB` on a 2-SE
/// `gfx1200` (`128` waves). Other discrete GPUs default to `32 KiB/lane` (covers `16416 B`
/// kernels observed on `gfx1101` with headroom; costs `+95.8 MiB` VRAM/queue vs `16 KiB/lane`
/// on a 3-SE `gfx1101`). Kernels requiring more than the configured lane size fail fast in
/// [`validate_aql_packet_scratch`] unless `AMDA_SCRATCH_LANE_BYTES` is raised.
pub const fn kfd_scratch_default_lane_bytes(
    isa: IsaTarget,
    vram_bytes: u64,
    is_apu: bool,
) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    match isa {
        IsaTarget::Gfx1200 | IsaTarget::Gfx1201 => KFD_GFX12_SCRATCH_LANE_BYTES,
        IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950 => 65_536,
        _ if !is_apu && vram_bytes >= 32 * GIB => 65_536,
        _ if !is_apu && vram_bytes >= 12 * GIB => 36_864,
        _ if !is_apu => 32_768,
        _ => 8_192,
    }
}

/// Updates `prev` with the latest `(queue_id, rptr)` readings and returns `true` if any active
/// queue's read pointer advanced (progress-aware watchdog timer reset).
pub fn watchdog_rptr_progressed(prev: &mut Vec<(u64, u64)>, current: &[(u64, u64)]) -> bool {
    let mut progressed = false;
    for &(qid, rptr) in current {
        if let Some((_, prev_rptr)) = prev.iter_mut().find(|(id, _)| *id == qid) {
            if rptr > *prev_rptr {
                *prev_rptr = rptr;
                progressed = true;
            }
        } else {
            prev.push((qid, rptr));
        }
    }
    prev.retain(|(id, _)| current.iter().any(|(cur_id, _)| cur_id == id));
    progressed
}

/// Validates that a kernel dispatch AQL packet's `private_segment_size` fits inside the
/// queue's configured per-lane scratch slot so a kernel cannot silently overwrite adjacent
/// scratch slots.
pub fn validate_aql_packet_scratch(
    packet: &[u8; 64],
    scratch_per_lane_bytes: usize,
) -> Result<(), HalError> {
    if packet[0] != AqlPacketType::KernelDispatch as u8 {
        return Ok(());
    }
    let private_segment_size = u32::from_le_bytes([packet[24], packet[25], packet[26], packet[27]]);
    if private_segment_size as usize > scratch_per_lane_bytes {
        return Err(HalError::ExecutionError(format!(
            "kernel dispatch requires {private_segment_size} B private scratch per lane, \
             exceeding queue scratch lane size {scratch_per_lane_bytes} B \
             (set AMDA_SCRATCH_LANE_BYTES >= {private_segment_size})"
        )));
    }
    Ok(())
}

/// Encodes `amd_queue_t.compute_tmpring_size` (`COMPUTE_TMPRING_SIZE` register) for `num_shader_engines`:
/// - `WAVES` in bits `[11:0]` (per-SE on GFX11/GFX12, per-XCC on GFX9/GFX10)
/// - `WAVESIZE` in bits `[24:12]` on GFX9/GFX10 (`1024`-byte Wave64 granularity) or
///   bits `[27:12]` on GFX11/GFX12 (`256`-byte granularity).
pub const fn compute_amd_queue_tmpring_size_for_se(
    isa: IsaTarget,
    waves_per_xcc: u32,
    per_wave64_bytes: usize,
    num_shader_engines: u32,
) -> u32 {
    let unit = match isa {
        IsaTarget::Gfx908
        | IsaTarget::Gfx90a
        | IsaTarget::Gfx942
        | IsaTarget::Gfx950
        | IsaTarget::Gfx1030 => 1024usize,
        IsaTarget::Gfx1100
        | IsaTarget::Gfx1101
        | IsaTarget::Gfx1102
        | IsaTarget::Gfx1103
        | IsaTarget::Gfx1150
        | IsaTarget::Gfx1151
        | IsaTarget::Gfx1200
        | IsaTarget::Gfx1201 => 256usize,
    };
    let wavesize = per_wave64_bytes.div_ceil(unit) as u32;
    let waves = match isa {
        IsaTarget::Gfx1100
        | IsaTarget::Gfx1101
        | IsaTarget::Gfx1102
        | IsaTarget::Gfx1103
        | IsaTarget::Gfx1150
        | IsaTarget::Gfx1151
        | IsaTarget::Gfx1200
        | IsaTarget::Gfx1201 => {
            let se = if num_shader_engines > 0 {
                num_shader_engines
            } else {
                1
            };
            let per_se = waves_per_xcc / se;
            if per_se == 0 {
                1
            } else if per_se > 0xFFF {
                0xFFF
            } else {
                per_se
            }
        }
        IsaTarget::Gfx908
        | IsaTarget::Gfx90a
        | IsaTarget::Gfx942
        | IsaTarget::Gfx950
        | IsaTarget::Gfx1030 => {
            if waves_per_xcc > 0xFFF {
                0xFFF
            } else {
                waves_per_xcc
            }
        }
    };
    (wavesize << 12) | waves
}

/// Returns the Pass 1 -> Pass 2 `AMDKFD_IOC_ACQUIRE_VM` settle wait in milliseconds.
pub const fn compute_kfd_vm_acquire_settle_ms(has_apu: bool) -> u64 {
    if has_apu {
        50
    } else {
        15
    }
}

/// Encodes `amd_queue_t.compute_tmpring_size` (`COMPUTE_TMPRING_SIZE` register):
/// - `WAVES` in bits `[11:0]`
/// - `WAVESIZE` in bits `[24:12]` on GFX9/GFX10 (`1024`-byte Wave64 granularity) or
///   bits `[27:12]` on GFX11/GFX12 (`256`-byte granularity).
pub const fn compute_amd_queue_tmpring_size(
    isa: IsaTarget,
    waves_per_xcc: u32,
    per_wave64_bytes: usize,
) -> u32 {
    compute_amd_queue_tmpring_size_for_se(isa, waves_per_xcc, per_wave64_bytes, 1)
}

/// Builds the 4-dword `SQ_BUF_RSRC` descriptor (`amd_queue_t.scratch_resource_descriptor`)
/// for pre-gfx940 wavefront-swizzled private scratch (`SWIZZLE_ENABLE = 1`, `ADD_TID_ENABLE = 1`,
/// `INDEX_STRIDE = 64`, `ELEMENT_SIZE = 4B`).
pub const fn build_scratch_resource_descriptor(
    scratch_gpu_va: u64,
    scratch_bytes: usize,
) -> [u32; 4] {
    let num_records = if scratch_bytes > u32::MAX as usize {
        u32::MAX
    } else {
        scratch_bytes as u32
    };
    [
        scratch_gpu_va as u32,
        (((scratch_gpu_va >> 32) as u32) & 0xFFFF) | (1u32 << 30),
        num_records,
        0x00EA_4FAC,
    ]
}

pub(crate) const fn scratch_descriptor_for_isa(
    isa: IsaTarget,
    address: u64,
    bytes: usize,
) -> [u32; 4] {
    let mut descriptor = build_scratch_resource_descriptor(address, bytes);
    if matches!(isa, IsaTarget::Gfx1030) {
        // GFX10 buffer resource (V#) layout, per the public ROCR-Runtime register definitions.
        // Word 1: SWIZZLE_ENABLE moved to bit 31 (bit 30 is CACHE_SWIZZLE on GFX10).
        // Word 3: GFX10 FORMAT / RESOURCE_LEVEL / OOB_SELECT; the CP supplies INDEX_STRIDE.
        descriptor[1] = ((address >> 32) as u32 & 0xffff) | (1 << 31);
        descriptor[3] = 0xfac // XYZW
            | (0x14 << 12) // FORMAT_32_UINT
            | (1 << 23) // ADD_TID_ENABLE
            | (1 << 24) // RESOURCE_LEVEL
            | (2 << 28); // OOB_SELECT
    }
    descriptor
}

/// Patches a 64-byte `AmdhsaKernelDescriptor` so `kernel_code_entry_byte_offset` (`[16..24]`)
/// points from `kd_gpu_va` directly to `text_entry_gpu_va` in GPU virtual memory.
pub fn patch_kernel_descriptor_entry_offset(
    kd_bytes: &mut [u8; 64],
    kd_gpu_va: u64,
    text_entry_gpu_va: u64,
) -> Result<(), HalError> {
    let diff = i128::from(text_entry_gpu_va) - i128::from(kd_gpu_va);
    let off = i64::try_from(diff).map_err(|_| {
        HalError::InvalidCodeObject("kernel code entry offset overflows i64".to_owned())
    })?;
    kd_bytes[16..24].copy_from_slice(&off.to_le_bytes());
    Ok(())
}

/// Page-aligned GPUVM virtual address allocator operating inside a KFD process aperture `[base, limit)`.
#[derive(Debug, Clone)]
pub struct KfdGpuVaAllocator {
    base: u64,
    limit: u64,
    cursor: u64,
    free_blocks: BTreeMap<u64, u64>,
}

impl KfdGpuVaAllocator {
    /// Creates an allocator over `[base, limit)` aligned to 4096-byte pages.
    pub fn new(base: u64, limit: u64) -> Self {
        let aligned_base = (base.max(0x1_0000)).div_ceil(4096) * 4096;
        let aligned_limit = (limit / 4096) * 4096;
        Self {
            base: aligned_base,
            limit: aligned_limit.max(aligned_base),
            cursor: aligned_base,
            free_blocks: BTreeMap::new(),
        }
    }

    /// Creates an allocator seeded exclusively with disjoint page-aligned `[start, end)` ranges.
    pub fn from_ranges(ranges: &[(u64, u64)]) -> Self {
        let mut raw_blocks = BTreeMap::new();
        let mut min_base = u64::MAX;
        let mut max_limit = 0u64;
        for &(raw_base, raw_limit) in ranges {
            let aligned_base = (raw_base.max(0x1_0000)).div_ceil(4096) * 4096;
            let aligned_limit = (raw_limit / 4096) * 4096;
            if aligned_limit > aligned_base {
                min_base = min_base.min(aligned_base);
                max_limit = max_limit.max(aligned_limit);
                raw_blocks.insert(aligned_base, aligned_limit - aligned_base);
            }
        }
        if min_base == u64::MAX {
            min_base = 0x1_0000;
            max_limit = 0x1_0000;
        }
        let mut merged: BTreeMap<u64, u64> = BTreeMap::new();
        for (s, len) in raw_blocks {
            if let Some((&prev_s, &prev_len)) = merged.range(..s).next_back() {
                if prev_s + prev_len == s {
                    merged.insert(prev_s, prev_len + len);
                    continue;
                }
            }
            merged.insert(s, len);
        }
        Self {
            base: min_base,
            limit: max_limit,
            // Disable bump cursor so allocations draw strictly from the assigned disjoint ranges.
            cursor: max_limit,
            free_blocks: merged,
        }
    }

    /// Allocates at least `size` bytes (rounded up to 4096B pages) aligned to `align.max(4096)`.
    pub fn alloc(&mut self, size: usize, align: usize) -> Result<u64, HalError> {
        let alloc_size = u64::try_from(size.max(1).div_ceil(4096) * 4096)
            .map_err(|_| HalError::OutOfMemory("GPUVM allocation size overflow".to_owned()))?;
        let req_align = u64::try_from(align.max(4096).next_power_of_two())
            .map_err(|_| HalError::OutOfMemory("GPUVM alignment overflow".to_owned()))?;

        // Check reusable freed blocks first.
        let mut chosen: Option<(u64, u64, u64)> = None;
        for (&blk_start, &blk_len) in &self.free_blocks {
            let aligned_va = blk_start.div_ceil(req_align) * req_align;
            let prefix = aligned_va - blk_start;
            if blk_len >= prefix.saturating_add(alloc_size) {
                chosen = Some((blk_start, blk_len, aligned_va));
                break;
            }
        }
        if let Some((blk_start, blk_len, aligned_va)) = chosen {
            self.free_blocks.remove(&blk_start);
            let prefix = aligned_va - blk_start;
            if prefix > 0 {
                self.free_blocks.insert(blk_start, prefix);
            }
            let suffix_start = aligned_va + alloc_size;
            let suffix_len = (blk_start + blk_len) - suffix_start;
            if suffix_len > 0 {
                self.free_blocks.insert(suffix_start, suffix_len);
            }
            return Ok(aligned_va);
        }

        // Bump from cursor.
        let aligned_cursor = self.cursor.div_ceil(req_align) * req_align;
        let end = aligned_cursor
            .checked_add(alloc_size)
            .ok_or_else(|| HalError::OutOfMemory("GPUVM aperture address overflow".to_owned()))?;
        if end > self.limit || aligned_cursor < self.base {
            return Err(HalError::OutOfMemory(format!(
                "GPUVM aperture exhausted (requested {alloc_size}B in [0x{:x}..0x{:x}))",
                self.base, self.limit
            )));
        }
        if aligned_cursor > self.cursor {
            self.free_blocks
                .insert(self.cursor, aligned_cursor - self.cursor);
        }
        self.cursor = end;
        Ok(aligned_cursor)
    }

    /// Allocates a monotonically fresh GPUVM range without reusing previously freed low-address
    /// blocks so unloaded executable code object VAs never collide with stale SQC I-cache lines.
    pub fn alloc_fresh(&mut self, size: usize, align: usize) -> Result<u64, HalError> {
        let alloc_size = u64::try_from(size.max(1).div_ceil(4096) * 4096)
            .map_err(|_| HalError::OutOfMemory("GPUVM allocation size overflow".to_owned()))?;
        let req_align = u64::try_from(align.max(4096).next_power_of_two())
            .map_err(|_| HalError::OutOfMemory("GPUVM alignment overflow".to_owned()))?;

        // Prefer bumping from cursor so free_blocks from unloaded buffers/objects are skipped.
        let aligned_cursor = self.cursor.div_ceil(req_align) * req_align;
        if let Some(end) = aligned_cursor.checked_add(alloc_size) {
            if end <= self.limit && aligned_cursor >= self.base {
                if aligned_cursor > self.cursor {
                    self.free_blocks
                        .insert(self.cursor, aligned_cursor - self.cursor);
                }
                self.cursor = end;
                return Ok(aligned_cursor);
            }
        }

        // For pre-seeded `from_ranges` allocators (`cursor == limit`), carve from the tail of the
        // highest fitting free block so fresh executable VAs descend away from normal allocations.
        let mut chosen: Option<(u64, u64, u64)> = None;
        for (&blk_start, &blk_len) in self.free_blocks.iter().rev() {
            let blk_end = blk_start.saturating_add(blk_len);
            if let Some(raw_tail) = blk_end.checked_sub(alloc_size) {
                let tail_va = (raw_tail / req_align) * req_align;
                if tail_va >= blk_start {
                    chosen = Some((blk_start, blk_len, tail_va));
                    break;
                }
            }
        }
        if let Some((blk_start, blk_len, tail_va)) = chosen {
            self.free_blocks.remove(&blk_start);
            let prefix = tail_va - blk_start;
            if prefix > 0 {
                self.free_blocks.insert(blk_start, prefix);
            }
            let suffix_start = tail_va + alloc_size;
            let suffix_len = (blk_start + blk_len) - suffix_start;
            if suffix_len > 0 {
                self.free_blocks.insert(suffix_start, suffix_len);
            }
            return Ok(tail_va);
        }

        Err(HalError::OutOfMemory(format!(
            "GPUVM aperture exhausted (requested {alloc_size}B in [0x{:x}..0x{:x}))",
            self.base, self.limit
        )))
    }

    /// Returns a previously allocated GPUVM block to the free list and coalesces neighbors.
    pub fn free(&mut self, va: u64, size: usize) {
        let free_size = (size.max(1).div_ceil(4096) * 4096) as u64;
        let mut start = va;
        let mut len = free_size;

        // Merge with preceding neighbor if adjacent.
        if let Some((&prev_start, &prev_len)) = self.free_blocks.range(..start).next_back() {
            if prev_start + prev_len == start {
                self.free_blocks.remove(&prev_start);
                start = prev_start;
                len += prev_len;
            }
        }
        // Merge with following neighbor if adjacent.
        let next_key = start + len;
        if let Some(next_len) = self.free_blocks.remove(&next_key) {
            len += next_len;
        }
        self.free_blocks.insert(start, len);
    }
}

/// Parsed GPU properties from `/sys/class/kfd/kfd/topology/nodes/<n>/properties`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KfdNodeProps {
    pub domain: Option<u16>,
    pub location_id: Option<u32>,
    pub unique_id: Option<u64>,
    pub gpu_id: u32,
    pub simd_count: u32,
    pub simd_per_cu: u32,
    pub max_waves_per_simd: u32,
    pub lds_size_in_kb: u32,
    pub gfx_target_version: u32,
    pub capability: u32,
    pub drm_render_minor: u32,
    pub num_xcc: u32,
    pub array_count: u32,
    pub simd_arrays_per_engine: u32,
    pub cwsr_size: u32,
    pub ctl_stack_size: u32,
    pub vram_bytes: u64,
    pub unified_mem_bytes: u64,
    pub name: String,
}

/// Decodes Linux KFD `gfx_target_version` (`major * 10000 + minor * 100 + stepping`) into [`IsaTarget`]
/// with zero-allowlist architectural family fallback across compute dGPUs and APUs so unlisted minor
/// steppings work without `HSA_OVERRIDE_GFX_VERSION`, while keeping non-compute desktop display iGPUs
/// (such as Ryzen Raphael/Granite Ridge `gfx1036` = `100306`) excluded so workstation `dev_idx 0`
/// resolves to the discrete compute GPU.
pub fn decode_gfx_target_version(ver: u32) -> Result<IsaTarget, HalError> {
    match ver {
        90008 => Ok(IsaTarget::Gfx908),
        90010 => Ok(IsaTarget::Gfx90a),
        90400..=90402 => Ok(IsaTarget::Gfx942),
        90500..=90509 => Ok(IsaTarget::Gfx950),
        100300..=100304 => Ok(IsaTarget::Gfx1030),
        110000 => Ok(IsaTarget::Gfx1100),
        110001 => Ok(IsaTarget::Gfx1101),
        110002 => Ok(IsaTarget::Gfx1102),
        110003 | 110004 => Ok(IsaTarget::Gfx1103),
        110500 => Ok(IsaTarget::Gfx1150),
        110501..=110503 => Ok(IsaTarget::Gfx1151),
        120000 => Ok(IsaTarget::Gfx1200),
        120001 => Ok(IsaTarget::Gfx1201),
        other => Err(HalError::KfdError(format!(
            "unrecognized KFD gfx_target_version {other}"
        ))),
    }
}

/// Parses a KFD sysfs `properties` text block. Returns `None` for CPU-only topology nodes.
pub fn parse_kfd_topology_properties(text: &str) -> Option<KfdNodeProps> {
    let mut domain = None;
    let mut location_id = None;
    let mut unique_id = None;
    let mut gpu_id = 0u32;
    let mut simd_count = 0u32;
    let mut simd_per_cu = 2u32;
    let mut max_waves_per_simd = 16u32;
    let mut lds_size_in_kb = 64u32;
    let mut gfx_target_version = 0u32;
    let mut capability = 0u32;
    let mut drm_render_minor = 0u32;
    let mut num_xcc = 1u32;
    let mut array_count = 0u32;
    let mut simd_arrays_per_engine = 1u32;
    let mut cwsr_size = 0u32;
    let mut ctl_stack_size = 0u32;
    let mut vram_bytes = 0u64;
    let mut marketing_name = None::<String>;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let key = parts.next()?.trim();
        let val_str = parts.next().unwrap_or("").trim();

        match key {
            "domain" => domain = val_str.parse().ok(),
            "location_id" => location_id = val_str.parse().ok(),
            "unique_id" => unique_id = val_str.parse::<u64>().ok().filter(|&v| v != 0),
            "gpu_id" => gpu_id = val_str.parse().unwrap_or(0),
            "simd_count" => simd_count = val_str.parse().unwrap_or(0),
            "simd_per_cu" => simd_per_cu = val_str.parse().unwrap_or(2).max(1),
            "max_waves_per_simd" => max_waves_per_simd = val_str.parse().unwrap_or(16),
            "lds_size_in_kb" => lds_size_in_kb = val_str.parse().unwrap_or(64),
            "gfx_target_version" => gfx_target_version = val_str.parse().unwrap_or(0),
            "capability" => capability = val_str.parse().unwrap_or(0),
            "drm_render_minor" => drm_render_minor = val_str.parse().unwrap_or(0),
            "num_xcc" => num_xcc = val_str.parse().unwrap_or(1).max(1),
            "array_count" => array_count = val_str.parse().unwrap_or(0),
            "simd_arrays_per_engine" => {
                simd_arrays_per_engine = val_str.parse().unwrap_or(1).max(1);
            }
            "cwsr_size" => cwsr_size = val_str.parse().unwrap_or(0),
            "ctl_stack_size" => ctl_stack_size = val_str.parse().unwrap_or(0),
            "local_mem_size" => vram_bytes = val_str.parse().unwrap_or(0),
            "marketing_name" if !val_str.is_empty() => {
                marketing_name = Some(val_str.to_owned());
            }
            _ => {}
        }
    }

    if simd_count == 0 || gfx_target_version == 0 {
        return None;
    }

    let isa_name = decode_gfx_target_version(gfx_target_version)
        .map(|i| i.as_str().to_owned())
        .unwrap_or_else(|_| format!("gfx{gfx_target_version}"));

    Some(KfdNodeProps {
        domain,
        location_id,
        unique_id,
        gpu_id,
        simd_count,
        simd_per_cu,
        max_waves_per_simd,
        lds_size_in_kb,
        gfx_target_version,
        capability,
        drm_render_minor,
        num_xcc,
        array_count,
        simd_arrays_per_engine,
        cwsr_size,
        ctl_stack_size,
        vram_bytes,
        unified_mem_bytes: 0,
        name: marketing_name.unwrap_or_else(|| format!("AMD GPU ({isa_name})")),
    })
}

/// Parses a KFD `mem_banks/<n>/properties` file and returns `(vram_bytes, system_unified_bytes)`:
/// - `heap_type` 1 (`FB_PUBLIC`) or 2 (`FB_PRIVATE`) -> `(size_in_bytes, 0)`
/// - `heap_type` 0 (`HSA_HEAPTYPE_SYSTEM`) -> `(0, size_in_bytes)`
/// - all other banks (LDS / scratch / GDS) -> `(0, 0)`.
pub fn parse_kfd_mem_bank_sizes(text: &str) -> (u64, u64) {
    let mut heap_type: Option<u32> = None;
    let mut size_in_bytes: u64 = 0;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let Some(key) = parts.next().map(str::trim) else {
            continue;
        };
        let val_str = parts.next().unwrap_or("").trim();
        match key {
            "heap_type" => heap_type = val_str.parse().ok(),
            "size_in_bytes" => size_in_bytes = val_str.parse().unwrap_or(0),
            _ => {}
        }
    }

    match heap_type {
        Some(1 | 2) => (size_in_bytes, 0),
        Some(0) => (0, size_in_bytes),
        _ => (0, 0),
    }
}

/// Parses a KFD `mem_banks/<n>/properties` file and returns device-local VRAM bytes
/// (`heap_type` 1 = `FB_PUBLIC` or 2 = `FB_PRIVATE`), returning `0` for system/LDS/scratch banks.
pub fn parse_kfd_mem_bank_properties(text: &str) -> u64 {
    parse_kfd_mem_bank_sizes(text).0
}

/// HSA `io_links` interconnect type code for PCI Express P2P (`HSA_IOLINKTYPE_PCIEXPRESS`).
pub const KFD_IOLINK_TYPE_PCIE: u32 = 2;
/// HSA `io_links` interconnect type code for AMD Infinity Fabric xGMI (`HSA_IOLINKTYPE_XGMI`).
pub const KFD_IOLINK_TYPE_XGMI: u32 = 11;

/// Parsed KFD sysfs `/sys/class/kfd/kfd/topology/nodes/<n>/io_links/<k>/properties` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KfdIoLink {
    pub link_type: u32,
    pub node_from: u32,
    pub node_to: u32,
    pub weight: u32,
    pub min_bandwidth_mbps: u32,
    pub max_bandwidth_mbps: u32,
}

impl KfdIoLink {
    /// Returns `true` when this link is a coherent Infinity Fabric xGMI interconnect (`type 11`).
    pub const fn is_xgmi(&self) -> bool {
        self.link_type == KFD_IOLINK_TYPE_XGMI
    }

    /// Human-readable interconnect family label.
    pub const fn kind_str(&self) -> &'static str {
        match self.link_type {
            KFD_IOLINK_TYPE_XGMI => "xGMI",
            KFD_IOLINK_TYPE_PCIE => "PCIe",
            _ => "IO-Link",
        }
    }
}

/// Parses a KFD `io_links/<k>/properties` sysfs file.
pub fn parse_kfd_io_link_properties(text: &str) -> Option<KfdIoLink> {
    let mut link_type: Option<u32> = None;
    let mut node_from: Option<u32> = None;
    let mut node_to: Option<u32> = None;
    let mut weight = 0u32;
    let mut min_bw = 0u32;
    let mut max_bw = 0u32;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let Some(key) = parts.next().map(str::trim) else {
            continue;
        };
        let val = parts.next().unwrap_or("").trim();
        match key {
            "type" => link_type = val.parse().ok(),
            "node_from" => node_from = val.parse().ok(),
            "node_to" => node_to = val.parse().ok(),
            "weight" => weight = val.parse().unwrap_or(0),
            "min_bandwidth" => min_bw = val.parse().unwrap_or(0),
            "max_bandwidth" => max_bw = val.parse().unwrap_or(0),
            _ => {}
        }
    }

    Some(KfdIoLink {
        link_type: link_type?,
        node_from: node_from?,
        node_to: node_to?,
        weight,
        min_bandwidth_mbps: min_bw,
        max_bandwidth_mbps: max_bw,
    })
}

const TOPOLOGY_NODES: &str = "/sys/class/kfd/kfd/topology/nodes";

/// Discovers directed GPU links from both KFD topology directories.
pub fn discover_kfd_gpu_io_links() -> Vec<(usize, usize, KfdIoLink)> {
    discover_gpu_links_at(std::path::Path::new(TOPOLOGY_NODES))
        .into_iter()
        .map(|(from, to, link, _)| (from, to, link))
        .collect()
}

// The final field distinguishes a direct io_links edge from an indirect
// p2p_links route. A reported route alone does not grant peer access.
fn discover_gpu_links_at(topo_root: &std::path::Path) -> Vec<(usize, usize, KfdIoLink, bool)> {
    let Ok(entries) = std::fs::read_dir(topo_root) else {
        return Vec::new();
    };
    let mut sorted_paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    sorted_paths.sort_by(|a, b| {
        let ka = a
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(u32::MAX);
        let kb = b
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(u32::MAX);
        ka.cmp(&kb).then_with(|| a.cmp(b))
    });

    let mut node_to_gpu_idx = std::collections::HashMap::new();
    let mut gpu_ord = 0usize;
    for path in &sorted_paths {
        let Some(node_id) = path
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if let Ok(text) = std::fs::read_to_string(path.join("properties")) {
            if let Some(mut props) = parse_kfd_topology_properties(&text) {
                if props.gpu_id == 0 {
                    if let Ok(gid_text) = std::fs::read_to_string(path.join("gpu_id")) {
                        props.gpu_id = gid_text.trim().parse().unwrap_or(0);
                    }
                }
                if props.gpu_id != 0 && decode_gfx_target_version(props.gfx_target_version).is_ok()
                {
                    node_to_gpu_idx.insert(node_id, gpu_ord);
                    gpu_ord += 1;
                }
            }
        }
    }

    let mut edges = BTreeMap::new();
    for path in &sorted_paths {
        let Some(node) = path.file_name().and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let Some(&from) = node_to_gpu_idx.get(&node) else {
            continue;
        };
        for (dir, direct) in [("io_links", true), ("p2p_links", false)] {
            let Ok(links) = std::fs::read_dir(path.join(dir)) else {
                continue;
            };
            for entry in links.flatten() {
                let Some(link) = std::fs::read_to_string(entry.path().join("properties"))
                    .ok().and_then(|s| parse_kfd_io_link_properties(&s)) else {
                    continue;
                };
                let Some(&to) = node_to_gpu_idx.get(&link.node_to) else {
                    continue;
                };
                if link.node_from != node || from == to {
                    continue;
                }
                // Prefer direct links, then xGMI and the highest reported bandwidth.
                let key = (direct, link.is_xgmi(), link.max_bandwidth_mbps);
                let best = edges.entry((from, to)).or_insert((key, link));
                if key > best.0 {
                    *best = (key, link);
                }
            }
        }
    }
    edges.into_iter()
        .map(|((from, to), ((direct, _, _), link))| (from, to, link, direct))
        .collect()
}

/// Hardware queue auxiliary buffer sizes required by KFD/MEC across `num_xcc` XCCs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KfdQueueBufferSizes {
    pub eop_bytes: usize,
    pub ctl_stack_bytes: usize,
    pub ctx_save_restore_bytes: usize,
}

/// Computes multi-XCC page-aligned EOP, control-stack, and CWSR context save/restore sizes.
pub fn compute_kfd_queue_buffer_sizes(
    cu_count: u32,
    max_waves_per_cu: u32,
    num_xcc: u32,
) -> KfdQueueBufferSizes {
    const KFD_PAGE: usize = 4096;
    let xccs = (num_xcc as usize).max(1);
    let page_per_xcc = KFD_PAGE * xccs;
    let align_up_xcc = |n: usize| n.max(page_per_xcc).div_ceil(page_per_xcc) * page_per_xcc;

    let eop_bytes = align_up_xcc(KFD_PAGE * xccs);
    let wave_slots = (cu_count as usize).max(1) * (max_waves_per_cu as usize).max(1);
    let ctl_stack_bytes = align_up_xcc(wave_slots * 16 + KFD_PAGE * xccs);
    // Reserve ~1152 KiB per CU (covers CDNA3 VGPR+AGPR+SGPR+64KiB LDS save state) plus control stack.
    let cwsr_save_bytes = (cu_count as usize).max(1) * 1152 * 1024;
    let ctx_save_restore_bytes = align_up_xcc(ctl_stack_bytes + cwsr_save_bytes);

    KfdQueueBufferSizes {
        eop_bytes,
        ctl_stack_bytes,
        ctx_save_restore_bytes,
    }
}

/// Computes exact kernel-expected `(eop_bytes, ctl_stack_bytes, total_cwsr_bo_bytes, per_xcc_cwsr_arg)`
/// from a KFD topology node's properties (`kfd_queue_ctx_save_restore_size` in Linux `kfd_queue.c`),
/// supporting both kernels that publish `cwsr_size` / `ctl_stack_size` in sysfs (ROCm 7.x+) and
/// kernels that omit them from sysfs (ROCm 6.x / Linux 6.12).
pub fn compute_kfd_queue_sizes_from_props(props: &KfdNodeProps) -> (KfdQueueBufferSizes, u32) {
    const KFD_PAGE: usize = 4096;
    const SGPR_SIZE_PER_CU: usize = 0x4000;
    const LDS_SIZE_PER_CU: usize = 0x10000;
    const HWREG_SIZE_PER_CU: usize = 0x1000;
    const SIZEOF_HSA_USER_CONTEXT_SAVE_AREA_HEADER: usize = 40;
    const DEBUGGER_BYTES_PER_WAVE: usize = 32;
    const DEBUGGER_BYTES_ALIGN: usize = 64;

    let xccs = (props.num_xcc as usize).max(1);
    let total_cus = ((props.simd_count / props.simd_per_cu.max(1)).max(1)) as usize;
    let gfxv = props.gfx_target_version;

    if (props.cwsr_size > 0 && props.ctl_stack_size > 0) || gfxv >= 80_001 {
        let cu_per_xcc = (total_cus / xccs).max(1);
        let wave_num = if gfxv < 100_100 {
            if props.array_count > 0 {
                let array_cap =
                    (props.array_count as usize / (props.simd_arrays_per_engine.max(1) as usize))
                        * 512;
                (cu_per_xcc * 40).min(array_cap)
            } else {
                cu_per_xcc * 40
            }
        } else if gfxv < 120_500 {
            cu_per_xcc * 32
        } else {
            cu_per_xcc * 64
        };

        let (ctl_stack_bytes, per_xcc_cwsr) = if props.cwsr_size > 0 && props.ctl_stack_size > 0 {
            (props.ctl_stack_size as usize, props.cwsr_size)
        } else {
            let vgpr_per_cu = if (gfxv / 100) * 100 == 90_400
                || matches!(gfxv, 90_008 | 90_010 | 90_500)
            {
                0x80_000usize
            } else if matches!(gfxv, 110_000 | 110_001 | 110_501 | 120_000 | 120_001) {
                0x60_000usize
            } else {
                0x40_000usize
            };
            let lds_per_cu = if gfxv == 90_500 {
                (props.lds_size_in_kb as usize) << 10
            } else {
                LDS_SIZE_PER_CU
            };
            let wg_data_per_cu = vgpr_per_cu + SGPR_SIZE_PER_CU + lds_per_cu + HWREG_SIZE_PER_CU;
            let wg_data_size = (cu_per_xcc * wg_data_per_cu).div_ceil(KFD_PAGE) * KFD_PAGE;
            let cntl_per_wave = if gfxv >= 100_100 { 12usize } else { 8usize };
            let mut ctl_stack =
                (SIZEOF_HSA_USER_CONTEXT_SAVE_AREA_HEADER + wave_num * cntl_per_wave + 8)
                    .div_ceil(KFD_PAGE)
                    * KFD_PAGE;
            if (gfxv / 10_000) * 10_000 == 100_000 {
                ctl_stack = ctl_stack.min(0x7000);
            }
            let cwsr = (ctl_stack + wg_data_size) as u32;
            (ctl_stack, cwsr)
        };

        let debug_mem =
            (wave_num * DEBUGGER_BYTES_PER_WAVE).div_ceil(DEBUGGER_BYTES_ALIGN) * DEBUGGER_BYTES_ALIGN;
        let total_cwsr = (((per_xcc_cwsr as usize) + debug_mem) * xccs).div_ceil(KFD_PAGE) * KFD_PAGE;
        let eop_bytes = if gfxv == 80_002 {
            0x8000
        } else if props.cwsr_size > 0 {
            KFD_PAGE * xccs
        } else {
            KFD_PAGE
        };
        (
            KfdQueueBufferSizes {
                eop_bytes,
                ctl_stack_bytes,
                ctx_save_restore_bytes: total_cwsr,
            },
            per_xcc_cwsr,
        )
    } else {
        let max_waves = props.max_waves_per_simd.saturating_mul(props.simd_per_cu);
        let fallback = compute_kfd_queue_buffer_sizes(total_cus as u32, max_waves, props.num_xcc);
        let per_xcc = (fallback.ctx_save_restore_bytes / xccs) as u32;
        (fallback, per_xcc)
    }
}

/// Partitioned GPUVM `[base, limit)` aperture result: `(shared_common_aperture, per_device_disjoint_ranges)`.
pub type KfdAperturePartition = (Option<(u64, u64)>, Vec<Vec<(u64, u64)>>);

/// Partitions per-device KFD GPUVM `[base, limit)` apertures across a single host process.
///
/// Returns `(shared_common_aperture, disjoint_per_device_ranges)`. When all devices share at least
/// 1 GiB of common GPUVM VA space (or there is a single device), `shared_common_aperture` is `Some`
/// so all devices draw from one unified allocator. Even when `shared_common_aperture` is `None`,
/// `disjoint_per_device_ranges` splits any overlapping sub-intervals into strictly pairwise-disjoint
/// page-aligned slices so two devices never hand out colliding `gpu_va` / host `MAP_FIXED` addresses.
pub fn partition_kfd_device_apertures(ap_bounds: &[(u64, u64)]) -> KfdAperturePartition {
    if ap_bounds.is_empty() {
        return (None, Vec::new());
    }

    let norm: Vec<(u64, u64)> = ap_bounds
        .iter()
        .map(|&(b, l)| {
            let ab = (b.max(0x1_0000)).div_ceil(4096) * 4096;
            let al = (l / 4096) * 4096;
            (ab, al.max(ab))
        })
        .collect();

    let common_base = norm.iter().map(|&(b, _)| b).max().unwrap_or(0x1_0000);
    let common_limit = norm.iter().map(|&(_, l)| l).min().unwrap_or(0x1_0000);

    let shared = if (norm.len() == 1 && common_limit > common_base)
        || common_limit > common_base.saturating_add(1 << 30)
    {
        Some((common_base, common_limit))
    } else {
        None
    };

    let mut endpoints = Vec::with_capacity(norm.len() * 2);
    for &(b, l) in &norm {
        if l > b {
            endpoints.push(b);
            endpoints.push(l);
        }
    }
    endpoints.sort_unstable();
    endpoints.dedup();

    let mut per_dev: Vec<Vec<(u64, u64)>> = vec![Vec::new(); norm.len()];
    for win in endpoints.windows(2) {
        let (seg_start, seg_end) = (win[0], win[1]);
        if seg_end <= seg_start {
            continue;
        }
        let owners: Vec<usize> = (0..norm.len())
            .filter(|&i| norm[i].0 <= seg_start && seg_end <= norm[i].1)
            .collect();
        if owners.is_empty() {
            continue;
        }
        let total_pages = (seg_end - seg_start) / 4096;
        let k = owners.len() as u64;
        let base_pages = total_pages / k;
        let rem_pages = total_pages % k;
        let mut cursor = seg_start;
        for (ord, &dev_idx) in owners.iter().enumerate() {
            let pages = base_pages + u64::from((ord as u64) < rem_pages);
            if pages > 0 {
                let next = cursor + pages * 4096;
                if let Some(last) = per_dev[dev_idx].last_mut() {
                    if last.1 == cursor {
                        last.1 = next;
                        cursor = next;
                        continue;
                    }
                }
                per_dev[dev_idx].push((cursor, next));
                cursor = next;
            }
        }
    }

    (shared, per_dev)
}

/// Computed GPU memory placement for an HSACO ELF64 code object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HsacoLoadLayout {
    /// Total byte size to allocate for the code object in GPU memory.
    pub total_size: usize,
    /// Page-aligned base virtual address subtracted from section `sh_addr`s when `preserve_vaddr` is true.
    pub vaddr_base: u64,
    /// Whether `SHF_ALLOC` sections are placed at `sec.addr - vaddr_base`, preserving relative VAs.
    pub preserve_vaddr: bool,
    /// Byte offset inside the allocation where `.rodata` (or synthetic descriptor space) begins.
    pub rodata_alloc_offset: usize,
    /// Available byte capacity at `rodata_alloc_offset` for `.rodata` / kernel descriptors.
    pub rodata_capacity: usize,
    /// Byte offset inside the allocation where `.text` begins.
    pub text_alloc_offset: usize,
}

/// Computes the GPU memory layout for `image`, preserving exact relative virtual addresses between
/// `.rodata`, `.text`, and other `SHF_ALLOC` sections whenever non-zero `sh_addr`s are present
/// so PC-relative `.rodata` constant loads in Tier 1 `llc` kernels resolve accurately.
pub fn compute_hsaco_load_layout(image: &HsacoImage) -> Result<HsacoLoadLayout, HalError> {
    const SHF_ALLOC_FLAG: u64 = 0x2;
    const MAX_VADDR_SPAN: u64 = 256 * 1024 * 1024;

    let rodata_sec = image.sections.iter().find(|s| s.name == ".rodata");
    let text_sec = image.sections.iter().find(|s| s.name == ".text");

    let rodata_bytes = rodata_sec.map(|s| s.data.as_slice()).unwrap_or(&[]);
    let text_bytes = text_sec.map(|s| s.data.as_slice()).unwrap_or(&[]);
    if text_bytes.is_empty() {
        return Err(HalError::InvalidCodeObject(
            "HSACO lacks .text machine code section".to_owned(),
        ));
    }
    if amda_compiler::hsaco_requires_ir_interpreter(image) {
        return Err(HalError::InvalidCodeObject(
            "HSACO requires the MockBackend IR interpreter and cannot run on KFD hardware"
                .to_owned(),
        ));
    }

    let text_sh_addr = text_sec.map_or(0, |s| s.addr);
    let rodata_sh_addr = rodata_sec.map_or(0, |s| s.addr);

    let sections_non_overlapping = if !rodata_bytes.is_empty() && text_sh_addr > 0 && rodata_sh_addr > 0
    {
        let t_end = text_sh_addr.saturating_add(text_bytes.len() as u64);
        let r_end = rodata_sh_addr.saturating_add(rodata_bytes.len() as u64);
        t_end <= rodata_sh_addr || r_end <= text_sh_addr
    } else {
        true
    };

    if text_sh_addr > 0
        && (rodata_bytes.is_empty() || rodata_sh_addr > 0)
        && sections_non_overlapping
    {
        let alloc_secs: Vec<_> = image
            .sections
            .iter()
            .filter(|s| {
                !s.data.is_empty()
                    && s.addr > 0
                    && ((s.sh_flags & SHF_ALLOC_FLAG) != 0
                        || s.name == ".text"
                        || s.name == ".rodata")
            })
            .collect();

        if let Some(min_addr) = alloc_secs.iter().map(|s| s.addr).min() {
            let vaddr_base = min_addr & !((PAGE_SIZE as u64) - 1);
            let max_end = alloc_secs
                .iter()
                .map(|s| s.addr.saturating_add(s.data.len() as u64))
                .max()
                .unwrap_or(min_addr);
            let span = max_end.saturating_sub(vaddr_base);
            if span > 0 && span <= MAX_VADDR_SPAN {
                let text_alloc_offset = (text_sh_addr - vaddr_base) as usize;
                if !rodata_bytes.is_empty() {
                    let rodata_alloc_offset = (rodata_sh_addr - vaddr_base) as usize;
                    return Ok(HsacoLoadLayout {
                        total_size: span as usize,
                        vaddr_base,
                        preserve_vaddr: true,
                        rodata_alloc_offset,
                        rodata_capacity: rodata_bytes.len(),
                        text_alloc_offset,
                    });
                }
                let rodata_alloc_offset = (span as usize).div_ceil(64) * 64;
                let rodata_capacity = 64 * image.kernels.len().max(1);
                return Ok(HsacoLoadLayout {
                    total_size: rodata_alloc_offset + rodata_capacity,
                    vaddr_base,
                    preserve_vaddr: true,
                    rodata_alloc_offset,
                    rodata_capacity,
                    text_alloc_offset,
                });
            }
        }
    }

    let rodata_padded = if rodata_bytes.is_empty() {
        64 * image.kernels.len().max(1)
    } else {
        rodata_bytes.len().div_ceil(256) * 256
    };
    Ok(HsacoLoadLayout {
        total_size: rodata_padded + text_bytes.len(),
        vaddr_base: 0,
        preserve_vaddr: false,
        rodata_alloc_offset: 0,
        rodata_capacity: rodata_padded,
        text_alloc_offset: rodata_padded,
    })
}

/// Resolved `.rodata` descriptor offset and optional `.text` symbol offset for an HSACO kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedKernelSymbol {
    /// Byte offset of `<kernel>.kd` relative to the start of `.rodata`.
    pub kd_offset_in_rodata: usize,
    /// Optional `.text`-relative byte offset resolved from `<kernel>` in `.symtab` / `.dynsym`.
    pub text_symbol_offset: Option<u64>,
}

/// Resolves `<kernel>.kd` descriptor offsets in `.rodata` (and optional `<kernel>` entry symbols
/// in `.text`) from the ELF64 symbol tables (`.symtab` / `.dynsym`), falling back to `idx * 64`
/// when no symbol table is present.
pub fn resolve_hsaco_kernel_symbols(
    hsaco: &[u8],
    kernels: &[KernelMetadata],
    rodata_sh_addr: u64,
    rodata_len: usize,
    text_sh_addr: u64,
    text_len: u64,
) -> Vec<ResolvedKernelSymbol> {
    const SHT_SYMTAB: u32 = 2;
    const SHT_DYNSYM: u32 = 11;

    let read_u16 = |b: &[u8], off: usize| -> Option<u16> {
        let s = b.get(off..off + 2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    };
    let read_u32 = |b: &[u8], off: usize| -> Option<u32> {
        let s = b.get(off..off + 4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_u64 = |b: &[u8], off: usize| -> Option<u64> {
        let s = b.get(off..off + 8)?;
        Some(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };
    fn read_cstr(tab: &[u8], off: usize) -> Option<&str> {
        let tail = tab.get(off..)?;
        let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
        core::str::from_utf8(&tail[..end]).ok()
    }

    let mut symbols: Vec<(String, u64, u16)> = Vec::new();
    let mut rodata_shndx: Option<u16> = None;
    let mut text_shndx: Option<u16> = None;

    if hsaco.len() >= 64 && &hsaco[0..4] == b"\x7FELF" && hsaco[4] == 2 && hsaco[5] == 1 {
        if let (Some(e_shoff), Some(e_shentsize), Some(e_shnum), Some(e_shstrndx)) = (
            read_u64(hsaco, 40).map(|v| v as usize),
            read_u16(hsaco, 58).map(usize::from),
            read_u16(hsaco, 60).map(usize::from),
            read_u16(hsaco, 62).map(usize::from),
        ) {
            if e_shnum > 0 && e_shentsize >= 64 {
                type Shdr = (u32, u32, u64, usize, usize, usize, usize);
                let mut shdrs: Vec<Shdr> = Vec::with_capacity(e_shnum);
                let mut valid_shdrs = true;
                for i in 0..e_shnum {
                    let Some(off) = i.checked_mul(e_shentsize).and_then(|v| e_shoff.checked_add(v))
                    else {
                        valid_shdrs = false;
                        break;
                    };
                    if off.checked_add(64).is_none_or(|end| end > hsaco.len()) {
                        valid_shdrs = false;
                        break;
                    }
                    let sh_name = read_u32(hsaco, off).unwrap_or(0);
                    let sh_type = read_u32(hsaco, off + 4).unwrap_or(0);
                    let sh_addr = read_u64(hsaco, off + 16).unwrap_or(0);
                    let sh_offset = read_u64(hsaco, off + 24).unwrap_or(0) as usize;
                    let sh_size = read_u64(hsaco, off + 32).unwrap_or(0) as usize;
                    let sh_link = read_u32(hsaco, off + 40).unwrap_or(0) as usize;
                    let sh_entsize = read_u64(hsaco, off + 56).unwrap_or(0) as usize;
                    shdrs.push((
                        sh_name, sh_type, sh_addr, sh_offset, sh_size, sh_link, sh_entsize,
                    ));
                }

                if valid_shdrs {
                    if let Some(&(_, _, _, str_off, str_sz, _, _)) = shdrs.get(e_shstrndx) {
                        if let Some(shstrtab) =
                            str_off.checked_add(str_sz).and_then(|end| hsaco.get(str_off..end))
                        {
                            for (idx, &(sh_name, _, _, _, _, _, _)) in shdrs.iter().enumerate() {
                                if let Some(sec_name) = read_cstr(shstrtab, sh_name as usize) {
                                    if sec_name == ".rodata" {
                                        rodata_shndx = u16::try_from(idx).ok();
                                    } else if sec_name == ".text" {
                                        text_shndx = u16::try_from(idx).ok();
                                    }
                                }
                            }
                        }
                    }

                    // Prefer SHT_SYMTAB first, then SHT_DYNSYM.
                    for target_type in [SHT_SYMTAB, SHT_DYNSYM] {
                        for &(_, sh_type, _, sym_off, sym_sz, sh_link, sh_entsize) in &shdrs {
                            if sh_type != target_type || sym_sz == 0 {
                                continue;
                            }
                            let Some(&(_, _, _, str_off, str_sz, _, _)) = shdrs.get(sh_link) else {
                                continue;
                            };
                            let (Some(symtab), Some(strtab)) = (
                                sym_off.checked_add(sym_sz).and_then(|e| hsaco.get(sym_off..e)),
                                str_off.checked_add(str_sz).and_then(|e| hsaco.get(str_off..e)),
                            ) else {
                                continue;
                            };
                            let step = sh_entsize.max(24);
                            let mut pos = 0usize;
                            while pos.saturating_add(24) <= symtab.len() {
                                let st_name = read_u32(symtab, pos).unwrap_or(0) as usize;
                                let st_shndx = read_u16(symtab, pos + 6).unwrap_or(0);
                                let st_value = read_u64(symtab, pos + 8).unwrap_or(0);
                                if st_shndx != 0 {
                                    if let Some(name) = read_cstr(strtab, st_name) {
                                        if !name.is_empty() {
                                            symbols.push((name.to_owned(), st_value, st_shndx));
                                        }
                                    }
                                }
                                pos = pos.saturating_add(step);
                            }
                        }
                    }
                }
            }
        }
    }

    let kd_count = (rodata_len / 64).max(kernels.len());
    kernels
        .iter()
        .enumerate()
        .map(|(idx, meta)| {
            let fallback_kd = idx.min(kd_count.saturating_sub(1)) * 64;
            let alt_kd_name = format!("{}.kd", meta.name);

            let kd_offset_in_rodata = symbols
                .iter()
                .find_map(|(sym_name, st_value, st_shndx)| {
                    if sym_name != &meta.symbol && sym_name != &alt_kd_name {
                        return None;
                    }
                    if rodata_sh_addr > 0 && *st_value >= rodata_sh_addr {
                        let rel = st_value - rodata_sh_addr;
                        if rel.saturating_add(64) <= rodata_len as u64 {
                            return usize::try_from(rel).ok();
                        }
                    } else if rodata_sh_addr == 0
                        && Some(*st_shndx) == rodata_shndx
                        && st_value.saturating_add(64) <= rodata_len as u64
                    {
                        return usize::try_from(*st_value).ok();
                    }
                    None
                })
                .unwrap_or(fallback_kd);

            let text_symbol_offset = symbols.iter().find_map(|(sym_name, st_value, st_shndx)| {
                if sym_name != &meta.name {
                    return None;
                }
                if text_sh_addr > 0
                    && *st_value >= text_sh_addr
                    && *st_value < text_sh_addr.saturating_add(text_len)
                {
                    return Some(*st_value - text_sh_addr);
                }
                if text_sh_addr == 0 && Some(*st_shndx) == text_shndx && *st_value < text_len {
                    return Some(*st_value);
                }
                None
            });

            ResolvedKernelSymbol {
                kd_offset_in_rodata,
                text_symbol_offset,
            }
        })
        .collect()
}

/// Resolves a kernel descriptor's `kernel_code_entry_byte_offset` into a `.text`-relative byte
/// offset for both raw `ld.lld` HSACOs (where `.rodata` precedes `.text` and offset is VA delta)
/// and repacked AMDA HSACOs (where `kernel_code_entry_byte_offset` is already `.text`-relative).
pub fn resolve_kernel_text_entry_offset(
    rodata_sh_addr: u64,
    text_sh_addr: u64,
    text_len: u64,
    kd_off: usize,
    orig_entry_off: i64,
) -> u64 {
    if text_sh_addr > 0 && rodata_sh_addr > 0 {
        let cand =
            i128::from(rodata_sh_addr) + i128::from(kd_off as u64) + i128::from(orig_entry_off);
        let t_start = i128::from(text_sh_addr);
        let t_end = t_start + i128::from(text_len);
        if cand >= t_start && cand < t_end {
            return (cand - t_start) as u64;
        }
    }
    let rel = orig_entry_off.max(0) as u64;
    if text_len > 0 && rel >= text_len {
        0
    } else {
        rel
    }
}

/// Converts parsed KFD node properties into a capability-driven [`DeviceInfo`].
pub fn device_info_from_kfd(index: usize, props: &KfdNodeProps) -> Result<DeviceInfo, HalError> {
    let isa = decode_gfx_target_version(props.gfx_target_version)?;
    let cus = (props.simd_count / props.simd_per_cu.max(1)).max(1);
    let unified_memory =
        props.vram_bytes == 0 || isa.is_apu() || props.gfx_target_version == 90_400;
    let mut features = HardwareFeatures::from_isa(isa, cus, unified_memory);
    features.lds_bytes_per_cu = props.lds_size_in_kb.saturating_mul(1024);
    features.max_waves_per_cu = props.max_waves_per_simd.saturating_mul(props.simd_per_cu);

    let effective_vram = if unified_memory {
        let pooled = props.vram_bytes.max(props.unified_mem_bytes);
        if pooled > 0 {
            pooled
        } else {
            16 * 1024 * 1024 * 1024
        }
    } else if props.vram_bytes > 0 {
        props.vram_bytes
    } else {
        8 * 1024 * 1024 * 1024
    };

    let pci_address = props.location_id.map(|loc| PciAddress {
        domain: props.domain.unwrap_or(0),
        bus: (loc >> 8) as u8,
        device: ((loc >> 3) & 31) as u8,
        function: (loc & 7) as u8,
    });
    // HIP reports the 16 lowercase hex digits of the nonzero KFD unique ID.
    // Keep the physical location (including partition bits) as a fallback.
    let mut uuid = [0u8; 16];
    if let Some(id) = props.unique_id {
        uuid.copy_from_slice(format!("{id:016x}").as_bytes());
    } else if let Some(loc) = props.location_id {
        uuid[..4].copy_from_slice(b"PCI:");
        uuid[4..6].copy_from_slice(&props.domain.unwrap_or(0).to_le_bytes());
        uuid[6..10].copy_from_slice(&loc.to_le_bytes());
    } else {
        uuid[..4].copy_from_slice(b"KFD:");
        uuid[4..8].copy_from_slice(&props.gpu_id.to_le_bytes());
        uuid[8..].copy_from_slice(&(index as u64).to_le_bytes());
    }
    Ok(DeviceInfo {
        index,
        pci_address,
        uuid: Some(uuid),
        name: props.name.clone(),
        isa,
        vram_bytes: effective_vram,
        features,
        backend_name: "kfd",
    })
}

#[cfg(target_os = "linux")]
pub mod linux {
    use super::*;
    use crate::backend::{CodeObjectId, DeviceBackend, ExportedDmabuf, KernelHandle, QueueId, SignalId};
    use crate::sdma::{
        sdma_ring_has_space_for, SdmaEventNotification, SdmaRingEncoder, SDMA_DEFAULT_RING_BYTES,
        SDMA_DTOD_THRESHOLD_BYTES, SDMA_STAGE_THRESHOLD_BYTES, SDMA_STAGING_BUFFER_BYTES,
    };
    use amda_elf::{parse_hsaco, KernelMetadata};
    use core::sync::atomic::{fence, AtomicU16, AtomicU64, Ordering};
    use std::collections::{HashMap, HashSet};
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_long, c_ulong, c_void};
    use std::sync::{Arc, Mutex, OnceLock, RwLock};
    use std::time::{Duration, Instant};

    static ACQUIRED_KFD_DRM_FDS: OnceLock<Mutex<HashMap<u32, c_int>>> = OnceLock::new();

    fn acquired_drm_fds() -> &'static Mutex<HashMap<u32, c_int>> {
        ACQUIRED_KFD_DRM_FDS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    const O_RDWR: c_int = 2;
    const O_CLOEXEC: c_int = 0o2000000;
    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    const MAP_PRIVATE: c_int = 2;
    const MAP_FIXED: c_int = 0x10;
    const MAP_ANONYMOUS: c_int = 0x20;
    const MAP_FIXED_NOREPLACE: c_int = 0x10_0000;
    const MAP_FAILED: usize = usize::MAX;
    const MADV_DONTFORK: c_int = 10;
    const ENOMEM: i32 = 12;
    const EBUSY: i32 = 16;
    const EEXIST: i32 = 17;
    const EINVAL: i32 = 22;
    const ENOSPC: i32 = 28;
    const EOPNOTSUPP: i32 = 95;

    extern "C" {
        fn open(pathname: *const c_char, flags: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: c_long,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }

    #[inline]
    fn mark_dontfork(addr: *mut c_void, len: usize) {
        if len > 0 && addr as usize != MAP_FAILED {
            unsafe {
                let _ = madvise(addr, len, MADV_DONTFORK);
            }
        }
    }

    // KFD remaps HDP_MEM_FLUSH_CNTL at byte 0 and HDP_REG_FLUSH_CNTL at 4.
    // Only the former drains host writes to memory. Never map this BO into GPUVM.
    struct HdpPage {
        addr: usize,
        handle: u64,
    }

    impl HdpPage {
        fn map(fd: c_int, gpu_id: u32) -> Option<Self> {
            // Reserve a unique page-aligned VA for the KFD allocation.
            unsafe {
                let va = mmap(
                    core::ptr::null_mut(),
                    PAGE_SIZE,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                );
                if va as usize == MAP_FAILED {
                    return None;
                }
                let mut args = KfdIoctlAllocMemoryOfGpuArgs {
                    va_addr: va as u64,
                    size: PAGE_SIZE as u64,
                    handle: 0,
                    mmap_offset: 0,
                    gpu_id,
                    flags: KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE,
                };
                if ioctl(
                    fd,
                    AMDKFD_IOC_ALLOC_MEMORY_OF_GPU.into(),
                    core::ptr::addr_of_mut!(args).cast::<c_void>(),
                ) != 0
                {
                    munmap(va, PAGE_SIZE);
                    return None;
                }
                let page = Self {
                    addr: va as usize,
                    handle: args.handle,
                };
                if mmap(
                    va,
                    PAGE_SIZE,
                    PROT_READ | PROT_WRITE,
                    MAP_FIXED | MAP_SHARED,
                    fd,
                    args.mmap_offset as c_long,
                ) as usize
                    == MAP_FAILED
                {
                    page.release(fd);
                    return None;
                }
                madvise(va, PAGE_SIZE, MADV_DONTFORK);
                Some(page)
            }
        }

        fn release(self, fd: c_int) {
            let mut args = KfdIoctlFreeMemoryOfGpuArgs {
                handle: self.handle,
            };
            unsafe {
                munmap(self.addr as *mut c_void, PAGE_SIZE);
                ioctl(
                    fd,
                    AMDKFD_IOC_FREE_MEMORY_OF_GPU.into(),
                    core::ptr::addr_of_mut!(args).cast::<c_void>(),
                );
            }
        }
    }

    fn publish_host_write(hdp: Option<&HdpPage>) {
        if let Some(page) = hdp {
            // A compiler release fence alone cannot drain WC stores. Use a full
            // hardware fence before MMIO, then drain the posted MMIO write as
            // in the gfx1030 reproducer. The read is not a completion flag.
            fence(Ordering::SeqCst);
            let reg = page.addr as *mut u32;
            unsafe {
                core::ptr::write_volatile(reg, 0);
                core::ptr::read_volatile(reg);
            }
        } else {
            fence(Ordering::Release);
        }
    }

    struct KfdDeviceRuntime {
        hdp: Option<HdpPage>,
        gpu_id: u32,
        drm_fd: c_int,
        owns_drm_fd: bool,
        isa: IsaTarget,
        compute_units: u32,
        vram_bytes: u64,
        is_apu: bool,
        num_xcc: usize,
        num_shader_engines: usize,
        q_sizes: KfdQueueBufferSizes,
        per_xcc_cwsr_size: u32,
        lds_base: u64,
        scratch_base: u64,
        gpuvm_base: u64,
        gpuvm_limit: u64,
    }

    #[derive(Clone)]
    struct KfdAllocation {
        is_vram: bool,
        device: usize,
        gpu_va: u64,
        map_len: usize,
        va_reserve_len: usize,
        kfd_handle: u64,
        host_addr: usize,
        has_gpuvm_reservation: bool,
        owns_va_alloc: bool,
        mapped_gpu_ids: Vec<u32>,
        /// Backed sub-range of a VA-only `reserve_va` range: freeing restores a `PROT_NONE` hole.
        in_va_reservation: bool,
    }

    #[derive(Clone, Copy)]
    struct KfdDeviceScratch {
        gpu_va: u64,
        bytes: usize,
        per_lane_bytes: usize,
        waves_per_xcc: usize,
    }

    struct KfdQueue {
        gpu_va_ring: u64,
        gpu_va_ptrs: u64,
        gpu_va_eop: u64,
        gpu_va_ctx: u64,
        kfd_queue_id: u32,
        ring_cap: usize,
        ring_host: usize,
        wptr_host: usize,
        rptr_host: usize,
        doorbell_page_host: usize,
        doorbell_mmap_len: usize,
        doorbell_offset_in_page: usize,
        write_idx: Mutex<u64>,
        scratch_per_lane_bytes: usize,
    }

    #[derive(Clone, Copy)]
    struct KfdSignalEvent {
        event_id: u32,
        trigger_data: u32,
        mailbox_gpu_va: u64,
    }

    struct KfdSignal {
        gpu_va: u64,
        host_addr: usize,
        event_id: Option<u32>,
        sdma_event: Option<SdmaEventNotification>,
    }

    struct KfdSdmaRingState {
        wptr_bytes: u64,
        next_fence_seq: u64,
    }

    struct KfdSdmaQueue {
        isa: IsaTarget,
        kfd_queue_id: u32,
        gpu_va_ring: u64,
        gpu_va_ptrs: u64,
        gpu_va_staging: u64,
        gpu_va_fence: u64,
        ring_bytes: usize,
        ring_host: usize,
        wptr_host: usize,
        rptr_host: usize,
        doorbell_page_host: usize,
        doorbell_mmap_len: usize,
        doorbell_offset_in_page: usize,
        staging_host: usize,
        staging_bytes: usize,
        fence_host: usize,
        fence_event: Option<SdmaEventNotification>,
        ring_state: Mutex<KfdSdmaRingState>,
        staging_lock: Mutex<()>,
    }

    enum KfdSdmaInitState {
        Uninitialized,
        Unavailable,
        Active(Arc<KfdSdmaQueue>),
    }

    struct KfdResolvedSlice<'a> {
        hdp: Option<&'a HdpPage>,
        host_ptr: *mut u8,
        mapped_on_gpu: bool,
    }

    impl KfdResolvedSlice<'_> {
        // SAFETY: host_ptr must be writable for src.len() bytes.
        unsafe fn write_host(&self, src: &[u8]) {
            unsafe { core::ptr::copy(src.as_ptr(), self.host_ptr, src.len()) };
            publish_host_write(self.hdp);
        }

        // SAFETY: host_ptr must be readable for dst.len() bytes.
        unsafe fn read_host(&self, dst: &mut [u8]) {
            // Earlier CPU reads can leave lines in the HDP that a later SDMA
            // or GPU write does not replace. Go through the HDP register
            // before reading so the CPU sees the data in VRAM.
            publish_host_write(self.hdp);
            if (self.host_ptr as usize).abs_diff(dst.as_mut_ptr() as usize) >= dst.len() {
                unsafe {
                    core::ptr::copy_nonoverlapping(self.host_ptr, dst.as_mut_ptr(), dst.len())
                };
            } else {
                unsafe { core::ptr::copy(self.host_ptr, dst.as_mut_ptr(), dst.len()) };
            }
        }
    }

    #[test]
    fn host_write_flushes_before_sdma_copy() {
        // Alias the mock MEM register to the last destination word. A missing
        // or premature flush leaves the nonzero payload there. REG must survive.
        let mut words = [0u32, 1, 42];
        let ptr = words.as_mut_ptr();
        let page = HdpPage {
            addr: ptr.wrapping_add(1) as usize,
            handle: 0,
        };
        let dst = KfdResolvedSlice {
            host_ptr: ptr.cast(),
            mapped_on_gpu: true,
            hdp: Some(&page),
        };
        unsafe { dst.write_host(&[0xff; 8]) };
        assert_eq!(words, [u32::MAX, 0, 42]);
        let mut encoder = SdmaRingEncoder::with_capacity(1);
        encoder.push_copy_linear(0x1000, 0x2000, 8);
        assert_eq!(encoder.total_dwords(), 7);
    }

    #[test]
    fn host_read_goes_through_hdp_first() {
        // The mock MEM register aliases the first source word, so a flush
        // before the copy is visible in the bytes read back.
        let mut words = [7u32, 9];
        let ptr = words.as_mut_ptr();
        let page = HdpPage {
            addr: ptr as usize,
            handle: 0,
        };
        let src = KfdResolvedSlice {
            host_ptr: ptr.cast(),
            mapped_on_gpu: true,
            hdp: Some(&page),
        };
        let mut out = [0xaau8; 8];
        unsafe { src.read_host(&mut out) };
        assert_eq!(out, [0, 0, 0, 0, 9, 0, 0, 0]);
    }

    struct KfdEventPageState {
        gpu_va: u64,
        kfd_handle: u64,
        registered_with_kfd: bool,
        disabled: bool,
    }

    struct KfdCodeObject {
        gpu_va: u64,
        kernel_ids: Vec<u64>,
    }

    struct KfdKernelEntry {
        kd_gpu_va: u64,
        metadata: KernelMetadata,
    }

    /// Direct Linux `/dev/kfd` + DRM + user-space AQL/SDMA queue + doorbell backend.
    pub struct KfdBackend {
        kfd_fd: c_int,
        devices: Vec<DeviceInfo>,
        dev_rt: Vec<KfdDeviceRuntime>,
        shared_va_alloc: Option<Mutex<KfdGpuVaAllocator>>,
        va_allocs: Vec<Mutex<KfdGpuVaAllocator>>,
        sdma_queues: Vec<Mutex<KfdSdmaInitState>>,
        device_scratch: Vec<Mutex<Option<KfdDeviceScratch>>>,
        event_page: Mutex<Option<KfdEventPageState>>,
        allocations: RwLock<BTreeMap<u64, KfdAllocation>>,
        queues: RwLock<HashMap<u64, KfdQueue>>,
        signals: RwLock<HashMap<u64, KfdSignal>>,
        code_objects: RwLock<HashMap<u64, KfdCodeObject>>,
        kernels: RwLock<HashMap<u64, KfdKernelEntry>>,
        peer_enabled: RwLock<HashSet<(usize, usize)>>,
        interconnects: Vec<(usize, usize, KfdIoLink, bool)>,
        next_id: AtomicU64,
        watchdog_ms: u64,
    }

    impl KfdBackend {
        /// Opens `/dev/kfd`, probes GPU topology, acquires per-device DRM VMs, and fetches apertures.
        pub fn open_system() -> Result<Self, HalError> {
            let path = CString::new("/dev/kfd").expect("static path");
            let fd = unsafe { open(path.as_ptr(), O_RDWR | O_CLOEXEC) };
            if fd < 0 {
                let err = std::io::Error::last_os_error();
                return Err(HalError::KfdError(format!(
                    "failed to open /dev/kfd ({err})"
                )));
            }

            let mut ver = KfdIoctlGetVersionArgs::default();
            let rc = unsafe {
                ioctl(
                    fd,
                    c_ulong::from(AMDKFD_IOC_GET_VERSION),
                    &mut ver as *mut KfdIoctlGetVersionArgs as *mut c_void,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                unsafe { close(fd) };
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_GET_VERSION ioctl failed ({err})"
                )));
            }

            let raw_discovered = match discover_kfd_topology_nodes() {
                Ok(list) => list,
                Err(e) => {
                    unsafe { close(fd) };
                    return Err(e);
                }
            };
            let (discovered, orig_to_new) = filter_visible_devices(raw_discovered);
            let mut node_props = Vec::with_capacity(discovered.len());
            let mut devices = Vec::with_capacity(discovered.len());
            for (props, info) in discovered {
                node_props.push(props);
                devices.push(info);
            }

            // Pass 1: Open all `/dev/dri/renderD<N>` nodes upfront so every GPU's initial DRM VM
            // SDMA root-PD clear runs in parallel, then wait 15ms before Pass 2 (`ACQUIRE_VM`)
            // switches VMs to CPU page-table updates and maps the CWSR trap handler
            // (`0x0000ffffffbf0000`), avoiding the `amdgpu` SDMA-vs-CPU PD race (`CVE-2026-99981`).
            struct PendingRenderFd {
                drm_fd: c_int,
                owns_drm_fd: bool,
                needs_acquire: bool,
            }
            let mut pending_fds: Vec<PendingRenderFd> = Vec::with_capacity(node_props.len());
            for (idx, props) in node_props.iter().enumerate() {
                let cached_fd = acquired_drm_fds()
                    .lock()
                    .expect("acquired_drm_fds lock")
                    .get(&props.gpu_id)
                    .copied();

                if let Some(existing_fd) = cached_fd {
                    pending_fds.push(PendingRenderFd {
                        drm_fd: existing_fd,
                        owns_drm_fd: false,
                        needs_acquire: false,
                    });
                } else {
                    let render_minor = if props.drm_render_minor >= 128 {
                        props.drm_render_minor
                    } else {
                        128 + idx as u32
                    };
                    let render_path = CString::new(format!("/dev/dri/renderD{render_minor}"))
                        .map_err(|_| HalError::KfdError("invalid renderD path".to_owned()))?;
                    let opened_fd = unsafe { open(render_path.as_ptr(), O_RDWR | O_CLOEXEC) };
                    if opened_fd < 0 {
                        let err = std::io::Error::last_os_error();
                        for p in &pending_fds {
                            if p.owns_drm_fd {
                                unsafe { close(p.drm_fd) };
                            }
                        }
                        unsafe { close(fd) };
                        return Err(HalError::KfdError(format!(
                            "failed to open /dev/dri/renderD{render_minor} ({err})"
                        )));
                    }
                    pending_fds.push(PendingRenderFd {
                        drm_fd: opened_fd,
                        owns_drm_fd: true,
                        needs_acquire: true,
                    });
                }
            }

            if pending_fds.iter().any(|p| p.needs_acquire) {
                let has_apu = devices.iter().any(|d| d.features.unified_memory);
                std::thread::sleep(Duration::from_millis(
                    super::compute_kfd_vm_acquire_settle_ms(has_apu),
                ));
            }

            // Pass 2: Bind KFD VM context (`AMDKFD_IOC_ACQUIRE_VM`) after DRM VM clears settle.
            let mut dev_rt: Vec<KfdDeviceRuntime> = Vec::with_capacity(node_props.len());
            for (idx, (props, pfd)) in node_props.iter().zip(pending_fds.iter()).enumerate() {
                let mut owns_drm_fd = pfd.owns_drm_fd;
                if pfd.needs_acquire {
                    let acq = KfdIoctlAcquireVmArgs {
                        drm_fd: pfd.drm_fd as u32,
                        gpu_id: props.gpu_id,
                    };
                    let acq_rc = unsafe {
                        ioctl(
                            fd,
                            c_ulong::from(AMDKFD_IOC_ACQUIRE_VM),
                            &acq as *const KfdIoctlAcquireVmArgs as *mut c_void,
                        )
                    };
                    if acq_rc < 0 {
                        let err = std::io::Error::last_os_error();
                        let errno = err.raw_os_error().unwrap_or(0);
                        // Another AMDA cdylib in the same process may have already bound this KFD process VM.
                        if errno != EINVAL && errno != EBUSY && errno != EEXIST {
                            for rem in &pending_fds[idx..] {
                                if rem.owns_drm_fd {
                                    unsafe { close(rem.drm_fd) };
                                }
                            }
                            for rt in &dev_rt {
                                if rt.owns_drm_fd {
                                    unsafe { close(rt.drm_fd) };
                                }
                            }
                            unsafe { close(fd) };
                            return Err(HalError::KfdError(format!(
                                "AMDKFD_IOC_ACQUIRE_VM failed for gpu_id {} ({err})",
                                props.gpu_id
                            )));
                        }
                    } else {
                        acquired_drm_fds()
                            .lock()
                            .expect("acquired_drm_fds lock")
                            .insert(props.gpu_id, pfd.drm_fd);
                        owns_drm_fd = false;
                    }
                }

                let (q_sizes, per_xcc_cwsr_size) = compute_kfd_queue_sizes_from_props(props);
                let num_shader_engines = if props.array_count > 0 {
                    (props.array_count as usize / props.simd_arrays_per_engine.max(1) as usize)
                        .max(1)
                } else {
                    1
                };
                dev_rt.push(KfdDeviceRuntime {
                    hdp: None,
                    gpu_id: props.gpu_id,
                    drm_fd: pfd.drm_fd,
                    owns_drm_fd,
                    isa: devices[idx].isa,
                    compute_units: devices[idx].features.compute_units,
                    vram_bytes: devices[idx].vram_bytes,
                    is_apu: devices[idx].features.unified_memory,
                    num_xcc: (props.num_xcc as usize).max(1),
                    num_shader_engines,
                    q_sizes,
                    per_xcc_cwsr_size,
                    lds_base: 0,
                    scratch_base: 0,
                    gpuvm_base: 0x1_0000,
                    gpuvm_limit: 0x0000_7FFF_FFFF_F000,
                });
            }

            // Query process GPUVM apertures: first pass `num_of_nodes = 0` to discover `p->n_pdds`.
            let mut count_args = KfdIoctlGetProcessAperturesNewArgs {
                kfd_process_device_apertures_ptr: 0,
                num_of_nodes: 0,
                pad: 0,
            };
            let count_rc = unsafe {
                ioctl(
                    fd,
                    c_ulong::from(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW),
                    &mut count_args as *mut KfdIoctlGetProcessAperturesNewArgs as *mut c_void,
                )
            };
            let n_nodes = if count_rc >= 0 && count_args.num_of_nodes > 0 {
                count_args.num_of_nodes as usize
            } else {
                dev_rt.len().max(1)
            };
            let mut apertures = vec![KfdProcessDeviceApertures::default(); n_nodes];
            let mut ap_args = KfdIoctlGetProcessAperturesNewArgs {
                kfd_process_device_apertures_ptr: apertures.as_mut_ptr() as u64,
                num_of_nodes: apertures.len() as u32,
                pad: 0,
            };
            let ap_rc = unsafe {
                ioctl(
                    fd,
                    c_ulong::from(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW),
                    &mut ap_args as *mut KfdIoctlGetProcessAperturesNewArgs as *mut c_void,
                )
            };

            const MIN_SAFE_HOST_SVM_BASE: u64 = 0x0000_0100_0000_0000;
            let mut ap_bounds = Vec::with_capacity(dev_rt.len());
            for rt in &mut dev_rt {
                let mut found = None;
                if ap_rc >= 0 {
                    let count = (ap_args.num_of_nodes as usize).min(apertures.len());
                    for ap in &apertures[..count] {
                        if ap.gpu_id == rt.gpu_id && ap.gpuvm_limit > ap.gpuvm_base {
                            rt.lds_base = ap.lds_base;
                            rt.scratch_base = ap.scratch_base;
                            rt.gpuvm_base = ap.gpuvm_base;
                            rt.gpuvm_limit = ap.gpuvm_limit;
                            let safe_base = if ap.gpuvm_limit > MIN_SAFE_HOST_SVM_BASE + (1 << 32) {
                                ap.gpuvm_base.max(MIN_SAFE_HOST_SVM_BASE)
                            } else {
                                ap.gpuvm_base
                            };
                            found = Some((safe_base, ap.gpuvm_limit));
                            break;
                        }
                    }
                }
                let (base, limit) = found.unwrap_or((MIN_SAFE_HOST_SVM_BASE, 0x0000_0F00_0000_0000));
                ap_bounds.push((base, limit));
            }

            let (shared_bounds, partitioned_ranges) = partition_kfd_device_apertures(&ap_bounds);
            let shared_va_alloc =
                shared_bounds.map(|(b, l)| Mutex::new(KfdGpuVaAllocator::new(b, l)));
            let va_allocs: Vec<Mutex<KfdGpuVaAllocator>> = partitioned_ranges
                .into_iter()
                .map(|ranges| Mutex::new(KfdGpuVaAllocator::from_ranges(&ranges)))
                .collect();

            let watchdog_ms = std::env::var("AMDA_WATCHDOG_MS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(30000);

            let sdma_queues: Vec<Mutex<KfdSdmaInitState>> = (0..dev_rt.len())
                .map(|_| Mutex::new(KfdSdmaInitState::Uninitialized))
                .collect();
            let device_scratch: Vec<Mutex<Option<KfdDeviceScratch>>> = (0..dev_rt.len())
                .map(|_| Mutex::new(None))
                .collect();

            let interconnects = discover_gpu_links_at(std::path::Path::new(TOPOLOGY_NODES))
                .into_iter()
                .filter_map(|(f, t, link, direct)| {
                    Some((*orig_to_new.get(&f)?, *orig_to_new.get(&t)?, link, direct))
                })
                .collect();

            for rt in &mut dev_rt {
                if !rt.is_apu {
                    rt.hdp = HdpPage::map(fd, rt.gpu_id);
                }
                if std::env::var("AMDA_TRACE_KFD_VA").as_deref() == Ok("1") {
                    let mode = if rt.hdp.is_some() {
                        "MMIO"
                    } else if fallback_to_gtt_without_hdp(rt.isa, false) {
                        "no MMIO, coherent GTT"
                    } else {
                        "no MMIO, keeping VRAM (CDNA)"
                    };
                    eprintln!("amda: gpu_id={} HDP {mode}", rt.gpu_id);
                }
            }

            Ok(Self {
                kfd_fd: fd,
                devices,
                dev_rt,
                shared_va_alloc,
                va_allocs,
                sdma_queues,
                device_scratch,
                event_page: Mutex::new(None),
                allocations: RwLock::new(BTreeMap::new()),
                queues: RwLock::new(HashMap::new()),
                signals: RwLock::new(HashMap::new()),
                code_objects: RwLock::new(HashMap::new()),
                kernels: RwLock::new(HashMap::new()),
                peer_enabled: RwLock::new(HashSet::new()),
                interconnects,
                next_id: AtomicU64::new(1),
                watchdog_ms,
            })
        }

        fn next_handle(&self) -> u64 {
            self.next_id.fetch_add(1, Ordering::Relaxed)
        }

        fn check_device(&self, device: usize) -> Result<&KfdDeviceRuntime, HalError> {
            self.dev_rt
                .get(device)
                .ok_or(HalError::DeviceNotFound(device))
        }

        fn alloc_gpu_va(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
            if let Some(shared) = &self.shared_va_alloc {
                shared
                    .lock()
                    .expect("shared_va_alloc lock")
                    .alloc(size, align)
            } else {
                self.va_allocs[device]
                    .lock()
                    .expect("va_alloc lock")
                    .alloc(size, align)
            }
        }

        fn alloc_gpu_va_fresh(
            &self,
            device: usize,
            size: usize,
            align: usize,
        ) -> Result<u64, HalError> {
            if let Some(shared) = &self.shared_va_alloc {
                shared
                    .lock()
                    .expect("shared_va_alloc lock")
                    .alloc_fresh(size, align)
            } else {
                self.va_allocs[device]
                    .lock()
                    .expect("va_alloc lock")
                    .alloc_fresh(size, align)
            }
        }

        fn free_gpu_va(&self, device: usize, va: u64, size: usize) {
            if let Some(shared) = &self.shared_va_alloc {
                shared.lock().expect("shared_va_alloc lock").free(va, size);
            } else if let Some(va_alloc) = self.va_allocs.get(device) {
                va_alloc.lock().expect("va_alloc lock").free(va, size);
            }
        }

        fn alloc_kfd_buffer(
            &self,
            device: usize,
            size: usize,
            align: usize,
            executable: bool,
            host_coherent_gtt: bool,
        ) -> Result<KfdAllocation, HalError> {
            self.alloc_kfd_buffer_with_flags(
                device,
                size,
                align,
                executable,
                host_coherent_gtt,
                0,
                1,
                false,
            )
        }

        /// Allocates device VRAM (`VRAM | PUBLIC`) on discrete GPUs (or coherent GTT on APUs),
        /// falling back to `GTT | COHERENT` if the VRAM aperture cannot be host-mmapped (e.g. small BAR).
        fn alloc_dgpu_vram_with_host_fallback(
            &self,
            device: usize,
            size: usize,
            align: usize,
            executable: bool,
        ) -> Result<KfdAllocation, HalError> {
            let rec = self.alloc_kfd_buffer(device, size, align, executable, false)?;
            if rec.host_addr == 0 {
                let _ = self.free_kfd_buffer(rec.gpu_va);
                return self.alloc_kfd_buffer(device, size, align, executable, true);
            }
            Ok(rec)
        }

        /// Allocates CPU/GPU coherent control memory (`GTT | COHERENT | UNCACHED`, plus optional
        /// `AQL_QUEUE_MEM` 2x VA mapping) with clean fallbacks for older kernel/TTM combinations.
        fn alloc_coherent_control_buffer(
            &self,
            device: usize,
            size: usize,
            align: usize,
            aql_queue_mem: bool,
        ) -> Result<KfdAllocation, HalError> {
            self.alloc_coherent_control_buffer_ext(device, size, align, aql_queue_mem, false)
        }

        fn alloc_coherent_control_buffer_ext(
            &self,
            device: usize,
            size: usize,
            align: usize,
            aql_queue_mem: bool,
            map_all_gpus: bool,
        ) -> Result<KfdAllocation, HalError> {
            self.alloc_coherent_control_buffer_with_exec(
                device,
                size,
                align,
                aql_queue_mem,
                aql_queue_mem,
                map_all_gpus,
            )
        }

        fn alloc_coherent_control_buffer_with_exec(
            &self,
            device: usize,
            size: usize,
            align: usize,
            aql_queue_mem: bool,
            executable: bool,
            map_all_gpus: bool,
        ) -> Result<KfdAllocation, HalError> {
            if aql_queue_mem {
                // On CDNA3 (`gfx942`), the Command Processor Fetcher (`CPF`) fetches AQL ring
                // packets through `UTCL2` with instruction/execute permission checks (`PTE.X = 1`),
                // so AQL ring buffers MUST include `KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE`.
                self.alloc_kfd_buffer_with_flags(
                    device,
                    size,
                    align,
                    true,
                    true,
                    KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM,
                    2,
                    map_all_gpus,
                )
                .or_else(|_| {
                    self.alloc_kfd_buffer_with_flags(
                        device,
                        size,
                        align,
                        true,
                        true,
                        KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM,
                        2,
                        map_all_gpus,
                    )
                })
                .or_else(|_| {
                    self.alloc_kfd_buffer_with_flags(
                        device,
                        size,
                        align,
                        true,
                        true,
                        KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
                        1,
                        map_all_gpus,
                    )
                })
                .or_else(|_| {
                    self.alloc_kfd_buffer_with_flags(
                        device,
                        size,
                        align,
                        true,
                        true,
                        0,
                        1,
                        map_all_gpus,
                    )
                })
            } else {
                self.alloc_kfd_buffer_with_flags(
                    device,
                    size,
                    align,
                    executable,
                    true,
                    KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
                    1,
                    map_all_gpus,
                )
                .or_else(|_| {
                    self.alloc_kfd_buffer_with_flags(
                        device,
                        size,
                        align,
                        executable,
                        true,
                        0,
                        1,
                        map_all_gpus,
                    )
                })
            }
        }

        fn reserve_host_gpu_va(
            &self,
            device: usize,
            va_reserve_len: usize,
            align: usize,
            fresh_va: bool,
        ) -> Result<u64, HalError> {
            for _ in 0..64 {
                let gpu_va = if fresh_va {
                    self.alloc_gpu_va_fresh(device, va_reserve_len, align)?
                } else {
                    self.alloc_gpu_va(device, va_reserve_len, align)?
                };
                let noreplace = unsafe {
                    mmap(
                        gpu_va as *mut c_void,
                        va_reserve_len,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                        -1,
                        0,
                    )
                };
                if noreplace as usize == gpu_va as usize {
                    mark_dontfork(noreplace, va_reserve_len);
                    return Ok(gpu_va);
                }
                if noreplace as usize != MAP_FAILED {
                    unsafe { munmap(noreplace, va_reserve_len) };
                } else {
                    let err = std::io::Error::last_os_error();
                    let errno = err.raw_os_error().unwrap_or(0);
                    if errno == EEXIST {
                        // Host VMA already occupies this range; keep it retired in `va_alloc`
                        // and advance to the next non-overlapping GPUVM range.
                        continue;
                    }
                    if errno != EINVAL && errno != EOPNOTSUPP {
                        self.free_gpu_va(device, gpu_va, va_reserve_len);
                        return Err(HalError::OutOfMemory(format!(
                            "mmap(PROT_NONE) reservation failed for GPUVM ({err})"
                        )));
                    }
                }

                // Kernel < 4.17 fallback where MAP_FIXED_NOREPLACE is unrecognized.
                let fixed = unsafe {
                    mmap(
                        gpu_va as *mut c_void,
                        va_reserve_len,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                        -1,
                        0,
                    )
                };
                if fixed as usize == MAP_FAILED {
                    let err = std::io::Error::last_os_error();
                    self.free_gpu_va(device, gpu_va, va_reserve_len);
                    return Err(HalError::OutOfMemory(format!(
                        "mmap(PROT_NONE) reservation failed for GPUVM ({err})"
                    )));
                }
                mark_dontfork(fixed, va_reserve_len);
                return Ok(gpu_va);
            }
            Err(HalError::OutOfMemory(
                "unable to find unmapped host VMA range inside KFD GPUVM aperture".to_owned(),
            ))
        }

        #[allow(clippy::too_many_arguments)]
        fn alloc_kfd_buffer_with_flags(
            &self,
            device: usize,
            size: usize,
            align: usize,
            executable: bool,
            host_visible: bool,
            extra_flags: u32,
            va_reserve_multiplier: usize,
            map_all_gpus: bool,
        ) -> Result<KfdAllocation, HalError> {
            let rt = self.check_device(device)?;
            if map_all_gpus && self.dev_rt.len() > 1 && self.shared_va_alloc.is_none() {
                return Err(HalError::KfdError(
                    "multi-GPU shared KFD allocation requires a common GPUVM aperture across all devices"
                        .to_owned(),
                ));
            }
            let map_len = size.max(1).div_ceil(PAGE_SIZE) * PAGE_SIZE;
            let va_reserve_len = map_len
                .checked_mul(va_reserve_multiplier.max(1))
                .ok_or_else(|| HalError::OutOfMemory("KFD VA reservation size overflow".to_owned()))?;
            let gpu_va = self.reserve_host_gpu_va(device, va_reserve_len, align, executable)?;

            let flags = select_kfd_alloc_flags(
                rt.is_apu,
                executable,
                host_visible || fallback_to_gtt_without_hdp(rt.isa, rt.hdp.is_some()),
            ) | extra_flags;
            let ioc_alloc_size = compute_kfd_ioc_alloc_size(map_len, va_reserve_len, flags);
            let mut alloc_args = KfdIoctlAllocMemoryOfGpuArgs {
                va_addr: gpu_va,
                size: ioc_alloc_size,
                handle: 0,
                mmap_offset: 0,
                gpu_id: rt.gpu_id,
                flags,
            };
            let rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU),
                    &mut alloc_args as *mut KfdIoctlAllocMemoryOfGpuArgs as *mut c_void,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                unsafe { munmap(gpu_va as *mut c_void, va_reserve_len) };
                self.free_gpu_va(device, gpu_va, va_reserve_len);
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU failed (flags=0x{flags:08x}: {err})"
                )));
            }

            // Map host pointer over fixed GPUVM reservation BEFORE `AMDKFD_IOC_MAP_MEMORY_TO_GPU`
            // so `MAP_FIXED` VMA replacement does not trigger an SVM MMU-notifier invalidation
            // (`invalidate_range_start`) on freshly populated GPUVM page tables!
            // Both `VRAM | PUBLIC` and `GTT` GEM BOs use `rt.drm_fd` for `mmap`.
            let mut host_ptr = unsafe {
                mmap(
                    gpu_va as *mut c_void,
                    map_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_FIXED,
                    rt.drm_fd,
                    alloc_args.mmap_offset as c_long,
                )
            };
            if host_ptr as usize == MAP_FAILED {
                host_ptr = unsafe {
                    mmap(
                        gpu_va as *mut c_void,
                        map_len,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED,
                        self.kfd_fd,
                        alloc_args.mmap_offset as c_long,
                    )
                };
            }
            let host_addr = if host_ptr as usize == MAP_FAILED {
                0
            } else {
                mark_dontfork(host_ptr, map_len);
                host_ptr as usize
            };

            let mut target_gpu_ids =
                Vec::with_capacity(if map_all_gpus { self.dev_rt.len() } else { 1 });
            target_gpu_ids.push(rt.gpu_id);
            if map_all_gpus {
                for dev in &self.dev_rt {
                    if dev.gpu_id != rt.gpu_id {
                        target_gpu_ids.push(dev.gpu_id);
                    }
                }
            } else if self.shared_va_alloc.is_some() {
                let peers = self.peer_enabled.read().expect("peer_enabled read lock");
                for (accessor_dev, owner_dev) in peers.iter().copied() {
                    if owner_dev == device {
                        let peer_gid = self.dev_rt[accessor_dev].gpu_id;
                        if !target_gpu_ids.contains(&peer_gid) {
                            target_gpu_ids.push(peer_gid);
                        }
                    }
                }
            }

            let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                handle: alloc_args.handle,
                device_ids_array_ptr: target_gpu_ids.as_mut_ptr() as u64,
                n_devices: target_gpu_ids.len() as u32,
                n_success: 0,
            };
            let map_rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
                    &mut map_args as *mut KfdIoctlMapMemoryToGpuArgs as *mut c_void,
                )
            };
            if map_rc < 0 || (map_all_gpus && (map_args.n_success as usize) < target_gpu_ids.len()) {
                let err = std::io::Error::last_os_error();
                let mapped_n = (map_args.n_success as usize).min(target_gpu_ids.len());
                if mapped_n > 0 {
                    let mut unmap_args = KfdIoctlUnmapMemoryFromGpuArgs {
                        handle: alloc_args.handle,
                        device_ids_array_ptr: target_gpu_ids.as_mut_ptr() as u64,
                        n_devices: mapped_n as u32,
                        n_success: 0,
                    };
                    unsafe {
                        ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU),
                            &mut unmap_args as *mut KfdIoctlUnmapMemoryFromGpuArgs as *mut c_void,
                        );
                    }
                }
                let free_args = KfdIoctlFreeMemoryOfGpuArgs {
                    handle: alloc_args.handle,
                };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_FREE_MEMORY_OF_GPU),
                        &free_args as *const KfdIoctlFreeMemoryOfGpuArgs as *mut c_void,
                    );
                    munmap(gpu_va as *mut c_void, va_reserve_len);
                }
                self.free_gpu_va(device, gpu_va, va_reserve_len);
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_MAP_MEMORY_TO_GPU failed (mapped {mapped_n}/{} GPUs: {err})",
                    target_gpu_ids.len()
                )));
            }

            static TRACE_KFD_VA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *TRACE_KFD_VA.get_or_init(|| std::env::var("AMDA_TRACE_KFD_VA").as_deref() == Ok("1")) {
                eprintln!(
                    "[amda-kfd-va] alloc dev={device} gpu_va=0x{gpu_va:016x} map_len=0x{map_len:x} va_len=0x{va_reserve_len:x} flags=0x{flags:08x}"
                );
            }

            let rec = KfdAllocation {
                is_vram: flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM != 0,
                device,
                gpu_va,
                map_len,
                va_reserve_len,
                kfd_handle: alloc_args.handle,
                host_addr,
                has_gpuvm_reservation: true,
                owns_va_alloc: !executable,
                mapped_gpu_ids: target_gpu_ids,
                in_va_reservation: false,
            };
            self.allocations
                .write()
                .expect("allocations lock")
                .insert(gpu_va, rec.clone());
            Ok(rec)
        }

        fn allocations_overlap(&self, start_va: u64, len: usize) -> bool {
            let Some(end_va) = start_va.checked_add(len as u64) else {
                return true;
            };
            let allocs = self.allocations.read().expect("allocations read lock");
            if let Some((&base, rec)) = allocs.range(..end_va).next_back() {
                if base.saturating_add(rec.va_reserve_len as u64) > start_va {
                    return true;
                }
            }
            false
        }

        /// Registers an existing host virtual range `[host_ptr .. host_ptr + size)` directly into
        /// KFD GPUVM using `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR`.
        ///
        /// Prefers a 1:1 SVM mapping (`va_addr == host_page_base`) when `host_page_base` lies
        /// within `rt.gpuvm_base..rt.gpuvm_limit` outside the internal bump arena, and falls back
        /// to a dedicated GPUVM alias from `alloc_gpu_va` otherwise.
        fn register_userptr_buffer(
            &self,
            device: usize,
            host_ptr: *mut u8,
            size: usize,
        ) -> Result<u64, HalError> {
            if host_ptr.is_null() || size == 0 {
                return Err(HalError::InvalidHandle("USERPTR host buffer"));
            }
            let rt = self.check_device(device)?;
            let host_addr = host_ptr as usize;
            let host_page_base = host_addr & !(PAGE_SIZE - 1);
            let in_page_off = host_addr - host_page_base;
            let span = in_page_off
                .checked_add(size)
                .ok_or(HalError::InvalidHandle("USERPTR size overflow"))?;
            let map_len = span.div_ceil(PAGE_SIZE) * PAGE_SIZE;

            let direct_va = host_page_base as u64;
            let outside_bump_arena =
                direct_va.saturating_add(map_len as u64) <= 0x0000_0100_0000_0000
                    || direct_va >= 0x0000_1000_0000_0000;
            let can_try_direct = outside_bump_arena
                && direct_va >= rt.gpuvm_base.max(0x1_0000)
                && direct_va
                    .checked_add(map_len as u64)
                    .is_some_and(|end| end <= rt.gpuvm_limit)
                && !self.allocations_overlap(direct_va, map_len);

            let flag_candidates = [
                KFD_IOC_ALLOC_MEM_FLAGS_USERPTR
                    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE,
            ];

            let try_ioc_alloc = |va_addr: u64| -> Result<u64, std::io::Error> {
                let mut last_err = std::io::Error::from_raw_os_error(EINVAL);
                for flags in flag_candidates {
                    let mut args = KfdIoctlAllocMemoryOfGpuArgs {
                        va_addr,
                        size: map_len as u64,
                        handle: 0,
                        mmap_offset: host_page_base as u64,
                        gpu_id: rt.gpu_id,
                        flags,
                    };
                    let rc = unsafe {
                        ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU),
                            &mut args as *mut KfdIoctlAllocMemoryOfGpuArgs as *mut c_void,
                        )
                    };
                    if rc >= 0 {
                        return Ok(args.handle);
                    }
                    last_err = std::io::Error::last_os_error();
                }
                Err(last_err)
            };

            let (gpu_page_va, kfd_handle, owns_va_alloc) = if can_try_direct {
                match try_ioc_alloc(direct_va) {
                    Ok(h) => (direct_va, h, false),
                    Err(_) => {
                        let va = self.alloc_gpu_va(device, map_len, PAGE_SIZE)?;
                        match try_ioc_alloc(va) {
                            Ok(h) => (va, h, true),
                            Err(err) => {
                                self.free_gpu_va(device, va, map_len);
                                return Err(HalError::KfdError(format!(
                                    "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(USERPTR) failed ({err})"
                                )));
                            }
                        }
                    }
                }
            } else {
                let va = self.alloc_gpu_va(device, map_len, PAGE_SIZE)?;
                match try_ioc_alloc(va) {
                    Ok(h) => (va, h, true),
                    Err(err) => {
                        self.free_gpu_va(device, va, map_len);
                        return Err(HalError::KfdError(format!(
                            "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(USERPTR) failed ({err})"
                        )));
                    }
                }
            };

            let mut target_gpu_ids = vec![rt.gpu_id];
            let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                handle: kfd_handle,
                device_ids_array_ptr: target_gpu_ids.as_mut_ptr() as u64,
                n_devices: 1,
                n_success: 0,
            };
            let map_rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
                    &mut map_args as *mut KfdIoctlMapMemoryToGpuArgs as *mut c_void,
                )
            };
            if map_rc < 0 || map_args.n_success < 1 {
                let err = std::io::Error::last_os_error();
                let free_args = KfdIoctlFreeMemoryOfGpuArgs { handle: kfd_handle };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_FREE_MEMORY_OF_GPU),
                        &free_args as *const KfdIoctlFreeMemoryOfGpuArgs as *mut c_void,
                    );
                }
                if owns_va_alloc {
                    self.free_gpu_va(device, gpu_page_va, map_len);
                }
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_MAP_MEMORY_TO_GPU(USERPTR) failed ({err})"
                )));
            }

            static TRACE_KFD_VA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *TRACE_KFD_VA.get_or_init(|| std::env::var("AMDA_TRACE_KFD_VA").as_deref() == Ok("1")) {
                eprintln!(
                    "[amda-kfd-va] userptr dev={device} gpu_va=0x{gpu_page_va:016x} map_len=0x{map_len:x}"
                );
            }

            let rec = KfdAllocation {
                is_vram: false,
                device,
                gpu_va: gpu_page_va,
                map_len,
                va_reserve_len: map_len,
                kfd_handle,
                host_addr: host_page_base,
                has_gpuvm_reservation: false,
                owns_va_alloc,
                mapped_gpu_ids: target_gpu_ids,
                in_va_reservation: false,
            };
            self.allocations
                .write()
                .expect("allocations lock")
                .insert(gpu_page_va, rec);
            Ok(gpu_page_va + in_page_off as u64)
        }

        fn unregister_userptr_buffer(&self, device: usize, gpu_ptr: u64) -> Result<(), HalError> {
            self.check_device(device)?;
            let page_va = {
                let allocs = self.allocations.read().expect("allocations read lock");
                let (&base, rec) = allocs
                    .range(..=gpu_ptr)
                    .next_back()
                    .ok_or(HalError::InvalidHandle("KFD USERPTR mapping"))?;
                if rec.has_gpuvm_reservation || (gpu_ptr - base) >= rec.map_len as u64 {
                    return Err(HalError::InvalidHandle("KFD USERPTR mapping"));
                }
                base
            };
            self.free_kfd_buffer(page_va)
        }

        fn free_kfd_buffer(&self, gpu_va: u64) -> Result<(), HalError> {
            let mut rec = self
                .allocations
                .write()
                .expect("allocations lock")
                .remove(&gpu_va)
                .ok_or(HalError::InvalidHandle("KFD allocation"))?;

            static TRACE_KFD_VA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *TRACE_KFD_VA.get_or_init(|| std::env::var("AMDA_TRACE_KFD_VA").as_deref() == Ok("1")) {
                eprintln!(
                    "[amda-kfd-va] free dev={} gpu_va=0x{:016x} va_len=0x{:x}",
                    rec.device, rec.gpu_va, rec.va_reserve_len
                );
            }

            if !rec.mapped_gpu_ids.is_empty() {
                let mut unmap_args = KfdIoctlUnmapMemoryFromGpuArgs {
                    handle: rec.kfd_handle,
                    device_ids_array_ptr: rec.mapped_gpu_ids.as_mut_ptr() as u64,
                    n_devices: rec.mapped_gpu_ids.len() as u32,
                    n_success: 0,
                };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU),
                        &mut unmap_args as *mut KfdIoctlUnmapMemoryFromGpuArgs as *mut c_void,
                    );
                }
            }
            let free_args = KfdIoctlFreeMemoryOfGpuArgs {
                handle: rec.kfd_handle,
            };
            unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_FREE_MEMORY_OF_GPU),
                    &free_args as *const KfdIoctlFreeMemoryOfGpuArgs as *mut c_void,
                );
                if rec.has_gpuvm_reservation {
                    munmap(rec.gpu_va as *mut c_void, rec.va_reserve_len);
                } else if rec.in_va_reservation {
                    // Re-seal the hole so the reserved VA range stays owned by this process.
                    mmap(
                        rec.gpu_va as *mut c_void,
                        rec.map_len,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                        -1,
                        0,
                    );
                }
            }
            if rec.owns_va_alloc {
                self.free_gpu_va(rec.device, rec.gpu_va, rec.va_reserve_len);
            }
            Ok(())
        }

        /// Backs `[va, va + size)` (inside a `reserve_va` hole) with a fresh `VRAM | PUBLIC` BO,
        /// falling back to coherent GTT when the VRAM aperture cannot be host-mapped.
        fn alloc_vram_at_impl(&self, device: usize, va: u64, size: usize) -> Result<(), HalError> {
            let rt = self.check_device(device)?;
            if va == 0 || !va.is_multiple_of(PAGE_SIZE as u64) || size == 0 {
                return Err(HalError::InvalidHandle("fixed-VA VRAM range"));
            }
            let map_len = size.div_ceil(PAGE_SIZE) * PAGE_SIZE;
            let candidates = [
                select_kfd_alloc_flags(
                    rt.is_apu,
                    false,
                    fallback_to_gtt_without_hdp(rt.isa, rt.hdp.is_some()),
                ),
                select_kfd_alloc_flags(rt.is_apu, false, true),
            ];
            let mut last_err = String::from("no allocation attempted");
            for (attempt, flags) in candidates.iter().copied().enumerate() {
                let mut alloc_args = KfdIoctlAllocMemoryOfGpuArgs {
                    va_addr: va,
                    size: map_len as u64,
                    handle: 0,
                    mmap_offset: 0,
                    gpu_id: rt.gpu_id,
                    flags,
                };
                let rc = unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU),
                        &mut alloc_args as *mut KfdIoctlAllocMemoryOfGpuArgs as *mut c_void,
                    )
                };
                if rc < 0 {
                    last_err = format!(
                        "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(fixed va=0x{va:x}) failed: {}",
                        std::io::Error::last_os_error()
                    );
                    continue;
                }
                let free_bo = |handle: u64| {
                    let free_args = KfdIoctlFreeMemoryOfGpuArgs { handle };
                    unsafe {
                        ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_FREE_MEMORY_OF_GPU),
                            &free_args as *const KfdIoctlFreeMemoryOfGpuArgs as *mut c_void,
                        );
                    }
                };
                let mut host_ptr = unsafe {
                    mmap(
                        va as *mut c_void,
                        map_len,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_FIXED,
                        rt.drm_fd,
                        alloc_args.mmap_offset as c_long,
                    )
                };
                if host_ptr as usize == MAP_FAILED {
                    host_ptr = unsafe {
                        mmap(
                            va as *mut c_void,
                            map_len,
                            PROT_READ | PROT_WRITE,
                            MAP_SHARED | MAP_FIXED,
                            self.kfd_fd,
                            alloc_args.mmap_offset as c_long,
                        )
                    };
                }
                if host_ptr as usize == MAP_FAILED && attempt + 1 < candidates.len() {
                    free_bo(alloc_args.handle);
                    last_err = "VRAM BO is not host-mappable".to_owned();
                    continue;
                }
                let host_addr = if host_ptr as usize == MAP_FAILED {
                    0
                } else {
                    host_ptr as usize
                };

                let mut target_gpu_ids = vec![rt.gpu_id];
                if self.shared_va_alloc.is_some() {
                    let peers = self.peer_enabled.read().expect("peer_enabled read lock");
                    for (accessor_dev, owner_dev) in peers.iter().copied() {
                        if owner_dev == device {
                            let peer_gid = self.dev_rt[accessor_dev].gpu_id;
                            if !target_gpu_ids.contains(&peer_gid) {
                                target_gpu_ids.push(peer_gid);
                            }
                        }
                    }
                }
                let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                    handle: alloc_args.handle,
                    device_ids_array_ptr: target_gpu_ids.as_mut_ptr() as u64,
                    n_devices: target_gpu_ids.len() as u32,
                    n_success: 0,
                };
                let map_rc = unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
                        &mut map_args as *mut KfdIoctlMapMemoryToGpuArgs as *mut c_void,
                    )
                };
                if map_rc < 0 || map_args.n_success < 1 {
                    let err = std::io::Error::last_os_error();
                    free_bo(alloc_args.handle);
                    unsafe {
                        mmap(
                            va as *mut c_void,
                            map_len,
                            PROT_NONE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                            -1,
                            0,
                        );
                    }
                    return Err(HalError::KfdError(format!(
                        "AMDKFD_IOC_MAP_MEMORY_TO_GPU(fixed va=0x{va:x}) failed ({err})"
                    )));
                }
                target_gpu_ids.truncate(map_args.n_success as usize);
                self.allocations.write().expect("allocations lock").insert(
                    va,
                    KfdAllocation {
                        is_vram: flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM != 0,
                        device,
                        gpu_va: va,
                        map_len,
                        va_reserve_len: map_len,
                        kfd_handle: alloc_args.handle,
                        host_addr,
                        has_gpuvm_reservation: false,
                        owns_va_alloc: false,
                        mapped_gpu_ids: target_gpu_ids,
                        in_va_reservation: true,
                    },
                );
                return Ok(());
            }
            Err(HalError::OutOfMemory(last_err))
        }

        /// Lazily allocates the 32 KiB coherent KFD signal event page (`KFD_SIGNAL_EVENT_LIMIT * 8`B)
        /// mapped across all GPUs and creates a signal event slot via `AMDKFD_IOC_CREATE_EVENT`.
        fn try_create_signal_event(&self) -> Option<KfdSignalEvent> {
            let mut ep_guard = self.event_page.lock().expect("event_page lock");
            if ep_guard.is_none() {
                let event_page_bytes = KFD_SIGNAL_EVENT_LIMIT * 8;
                match self.alloc_coherent_control_buffer_ext(
                    0,
                    event_page_bytes,
                    PAGE_SIZE,
                    false,
                    true,
                ) {
                    Ok(alloc) => {
                        if alloc.host_addr != 0 {
                            unsafe {
                                core::ptr::write_bytes(
                                    alloc.host_addr as *mut u8,
                                    0,
                                    event_page_bytes,
                                );
                            }
                        }
                        *ep_guard = Some(KfdEventPageState {
                            gpu_va: alloc.gpu_va,
                            kfd_handle: alloc.kfd_handle,
                            registered_with_kfd: false,
                            disabled: false,
                        });
                    }
                    Err(_) => {
                        *ep_guard = Some(KfdEventPageState {
                            gpu_va: 0,
                            kfd_handle: 0,
                            registered_with_kfd: false,
                            disabled: true,
                        });
                        return None;
                    }
                }
            }

            let st = ep_guard.as_mut().expect("event_page initialized");
            if st.disabled {
                return None;
            }

            let mut ev_args = KfdIoctlCreateEventArgs {
                event_page_offset: if st.registered_with_kfd {
                    0
                } else {
                    st.kfd_handle
                },
                event_trigger_data: 0,
                event_type: KFD_IOC_EVENT_SIGNAL,
                auto_reset: 1,
                node_id: 0,
                event_id: 0,
                event_slot_index: 0,
            };
            let mut rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_CREATE_EVENT),
                    &mut ev_args as *mut KfdIoctlCreateEventArgs as *mut c_void,
                )
            };
            if rc < 0 && !st.registered_with_kfd {
                let first_errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if first_errno == EBUSY {
                    // On APUs where KFD pre-allocated `p->signal_page`, passing a user BO handle
                    // returns `-EBUSY`; retry with `event_page_offset = 0`.
                    ev_args = KfdIoctlCreateEventArgs {
                        event_page_offset: 0,
                        event_trigger_data: 0,
                        event_type: KFD_IOC_EVENT_SIGNAL,
                        auto_reset: 1,
                        node_id: 0,
                        event_id: 0,
                        event_slot_index: 0,
                    };
                    rc = unsafe {
                        ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_CREATE_EVENT),
                            &mut ev_args as *mut KfdIoctlCreateEventArgs as *mut c_void,
                        )
                    };
                }
            }
            if rc < 0 {
                let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                // Do not permanently disable events if all 4,096 slots are merely busy right now.
                if !st.registered_with_kfd && errno != ENOSPC && errno != ENOMEM {
                    st.disabled = true;
                }
                return None;
            }
            if (ev_args.event_slot_index as usize) >= KFD_SIGNAL_EVENT_LIMIT {
                let d_args = KfdIoctlDestroyEventArgs {
                    event_id: ev_args.event_id,
                    pad: 0,
                };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_DESTROY_EVENT),
                        &d_args as *const KfdIoctlDestroyEventArgs as *mut c_void,
                    );
                }
                return None;
            }

            st.registered_with_kfd = true;
            let mailbox_gpu_va = st.gpu_va + 8 * u64::from(ev_args.event_slot_index);
            Some(KfdSignalEvent {
                event_id: ev_args.event_id,
                trigger_data: ev_args.event_trigger_data,
                mailbox_gpu_va,
            })
        }

        fn resolve_gpu_slice(
            &self,
            addr: u64,
            len: usize,
            target_gpu_id: u32,
        ) -> Result<KfdResolvedSlice<'_>, HalError> {
            let allocs = self.allocations.read().expect("allocations read lock");
            let (&base, rec) = allocs
                .range(..=addr)
                .next_back()
                .ok_or_else(|| HalError::MemoryAccessFault {
                    addr,
                    size: len,
                    reason: "unmapped KFD GPU address".to_owned(),
                })?;
            let off = (addr - base) as usize;
            let end = off.checked_add(len).ok_or_else(|| HalError::MemoryAccessFault {
                addr,
                size: len,
                reason: "KFD copy offset overflow".to_owned(),
            })?;
            if end > rec.map_len {
                return Err(HalError::MemoryAccessFault {
                    addr,
                    size: len,
                    reason: "KFD access exceeds allocation bounds".to_owned(),
                });
            }
            let host_ptr = if rec.host_addr == 0 {
                core::ptr::null_mut()
            } else {
                (rec.host_addr + off) as *mut u8
            };
            let mapped_on_gpu = rec.mapped_gpu_ids.contains(&target_gpu_id);
            Ok(KfdResolvedSlice {
                // A peer mapping needs the allocation owner's HDP.
                hdp: self.dev_rt[rec.device].hdp.as_ref().filter(|_| rec.is_vram),
                host_ptr,
                mapped_on_gpu,
            })
        }

        fn sdma_disabled_by_env() -> bool {
            std::env::var("AMDA_DISABLE_SDMA").is_ok_and(|v| {
                let t = v.trim();
                t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
            })
        }

        /// Allocates a `1x`-mapped (`aql_queue_mem = false`) coherent GTT SDMA ring buffer
        /// with `EXECUTABLE | UNCACHED | COHERENT` permissions required by `kfd_queue_acquire_buffers`.
        fn alloc_sdma_ring_buffer(
            &self,
            device: usize,
            ring_bytes: usize,
        ) -> Result<KfdAllocation, HalError> {
            self.alloc_kfd_buffer_with_flags(
                device,
                ring_bytes,
                PAGE_SIZE,
                true,
                true,
                KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
                1,
                false,
            )
            .or_else(|_| {
                self.alloc_kfd_buffer_with_flags(
                    device, ring_bytes, PAGE_SIZE, true, true, 0, 1, false,
                )
            })
        }

        fn mmap_kfd_doorbell(&self, doorbell_offset: u64) -> Result<(usize, usize, usize), HalError> {
            let slice_mask = (KFD_DOORBELL_PROCESS_SLICE as u64) - 1;
            let slice_off = (doorbell_offset & !slice_mask) as c_long;
            let mut in_page_off = (doorbell_offset & slice_mask) as usize;
            let mut doorbell_mmap_len = KFD_DOORBELL_PROCESS_SLICE;
            let mut db_ptr = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    KFD_DOORBELL_PROCESS_SLICE,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    self.kfd_fd,
                    slice_off,
                )
            };
            if db_ptr as usize == MAP_FAILED {
                let page_off = (doorbell_offset & !((PAGE_SIZE as u64) - 1)) as c_long;
                in_page_off = (doorbell_offset & ((PAGE_SIZE as u64) - 1)) as usize;
                doorbell_mmap_len = PAGE_SIZE;
                db_ptr = unsafe {
                    mmap(
                        core::ptr::null_mut(),
                        PAGE_SIZE,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        self.kfd_fd,
                        page_off,
                    )
                };
            }
            if db_ptr as usize == MAP_FAILED {
                let err = std::io::Error::last_os_error();
                return Err(HalError::KfdError(format!(
                    "mmap for KFD doorbell failed ({err})"
                )));
            }
            mark_dontfork(db_ptr, doorbell_mmap_len);
            Ok((db_ptr as usize, doorbell_mmap_len, in_page_off))
        }

        fn create_device_sdma_queue(&self, device: usize) -> Result<KfdSdmaQueue, HalError> {
            let rt = self.check_device(device)?;
            let isa = self.devices[device].isa;
            let ring_bytes = SDMA_DEFAULT_RING_BYTES;

            let ring_alloc = self.alloc_sdma_ring_buffer(device, ring_bytes)?;
            let ptrs_alloc =
                match self.alloc_coherent_control_buffer(device, PAGE_SIZE, PAGE_SIZE, false) {
                    Ok(a) => a,
                    Err(e) => {
                        let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                        return Err(e);
                    }
                };
            let staging_alloc = match self.alloc_coherent_control_buffer(
                device,
                SDMA_STAGING_BUFFER_BYTES,
                PAGE_SIZE,
                false,
            ) {
                Ok(a) => a,
                Err(e) => {
                    let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                    let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                    return Err(e);
                }
            };
            let fence_alloc =
                match self.alloc_coherent_control_buffer(device, PAGE_SIZE, PAGE_SIZE, false) {
                    Ok(a) => a,
                    Err(e) => {
                        let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                        let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                        let _ = self.free_kfd_buffer(staging_alloc.gpu_va);
                        return Err(e);
                    }
                };

            if ring_alloc.host_addr == 0
                || ptrs_alloc.host_addr == 0
                || staging_alloc.host_addr == 0
                || fence_alloc.host_addr == 0
            {
                let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                let _ = self.free_kfd_buffer(staging_alloc.gpu_va);
                let _ = self.free_kfd_buffer(fence_alloc.gpu_va);
                return Err(HalError::KfdError(
                    "failed to host-map KFD SDMA queue ring, pointers, or staging buffers"
                        .to_owned(),
                ));
            }

            unsafe {
                core::ptr::write_bytes(ring_alloc.host_addr as *mut u8, 0, ring_bytes);
                core::ptr::write_bytes(ptrs_alloc.host_addr as *mut u8, 0, PAGE_SIZE);
                core::ptr::write_bytes(fence_alloc.host_addr as *mut u8, 0, PAGE_SIZE);
            }

            let mut create_args = build_kfd_sdma_create_queue_args(
                rt.gpu_id,
                ring_alloc.gpu_va,
                ring_bytes as u32,
                ptrs_alloc.gpu_va,
            );
            let rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_CREATE_QUEUE),
                    &mut create_args as *mut KfdIoctlCreateQueueArgs as *mut c_void,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                let _ = self.free_kfd_buffer(staging_alloc.gpu_va);
                let _ = self.free_kfd_buffer(fence_alloc.gpu_va);
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_CREATE_QUEUE (SDMA) failed ({err})"
                )));
            }

            let (db_page_host, doorbell_mmap_len, in_page_off) =
                match self.mmap_kfd_doorbell(create_args.doorbell_offset) {
                    Ok(t) => t,
                    Err(e) => {
                        let d_args = KfdIoctlDestroyQueueArgs {
                            queue_id: create_args.queue_id,
                            pad: 0,
                        };
                        unsafe {
                            ioctl(
                                self.kfd_fd,
                                c_ulong::from(AMDKFD_IOC_DESTROY_QUEUE),
                                &d_args as *const KfdIoctlDestroyQueueArgs as *mut c_void,
                            );
                        }
                        let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                        let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                        let _ = self.free_kfd_buffer(staging_alloc.gpu_va);
                        let _ = self.free_kfd_buffer(fence_alloc.gpu_va);
                        return Err(e);
                    }
                };

            let fence_event = self.try_create_signal_event().map(|ev| SdmaEventNotification {
                mailbox_gpu_va: ev.mailbox_gpu_va,
                trigger_data: ev.trigger_data,
                event_id: ev.event_id,
            });

            Ok(KfdSdmaQueue {
                isa,
                kfd_queue_id: create_args.queue_id,
                gpu_va_ring: ring_alloc.gpu_va,
                gpu_va_ptrs: ptrs_alloc.gpu_va,
                gpu_va_staging: staging_alloc.gpu_va,
                gpu_va_fence: fence_alloc.gpu_va,
                ring_bytes,
                ring_host: ring_alloc.host_addr,
                wptr_host: ptrs_alloc.host_addr + KFD_SDMA_RING_WPTR_OFFSET,
                rptr_host: ptrs_alloc.host_addr + KFD_SDMA_RING_RPTR_OFFSET,
                doorbell_page_host: db_page_host,
                doorbell_mmap_len,
                doorbell_offset_in_page: in_page_off,
                staging_host: staging_alloc.host_addr,
                staging_bytes: SDMA_STAGING_BUFFER_BYTES,
                fence_host: fence_alloc.host_addr,
                fence_event,
                ring_state: Mutex::new(KfdSdmaRingState {
                    wptr_bytes: 0,
                    next_fence_seq: 1,
                }),
                staging_lock: Mutex::new(()),
            })
        }

        fn destroy_sdma_queue(&self, sdma_q: &KfdSdmaQueue) {
            let d_args = KfdIoctlDestroyQueueArgs {
                queue_id: sdma_q.kfd_queue_id,
                pad: 0,
            };
            unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_DESTROY_QUEUE),
                    &d_args as *const KfdIoctlDestroyQueueArgs as *mut c_void,
                );
                if sdma_q.doorbell_page_host != 0 {
                    munmap(
                        sdma_q.doorbell_page_host as *mut c_void,
                        sdma_q.doorbell_mmap_len,
                    );
                }
            }
            if let Some(ev) = sdma_q.fence_event {
                let ev_destroy = KfdIoctlDestroyEventArgs {
                    event_id: ev.event_id,
                    pad: 0,
                };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_DESTROY_EVENT),
                        &ev_destroy as *const KfdIoctlDestroyEventArgs as *mut c_void,
                    );
                }
            }
            let _ = self.free_kfd_buffer(sdma_q.gpu_va_ring);
            let _ = self.free_kfd_buffer(sdma_q.gpu_va_ptrs);
            let _ = self.free_kfd_buffer(sdma_q.gpu_va_staging);
            let _ = self.free_kfd_buffer(sdma_q.gpu_va_fence);
        }

        /// Lazily initializes `device`'s hardware SDMA queue unless `AMDA_DISABLE_SDMA=1` is set.
        /// If `AMDKFD_IOC_CREATE_QUEUE` fails (e.g. restricted VF / unsupported kernel), marks SDMA
        /// permanently unavailable on `device` and returns `None` so callers fall back to host `memcpy`.
        fn ensure_sdma_queue(&self, device: usize) -> Option<Arc<KfdSdmaQueue>> {
            if Self::sdma_disabled_by_env() {
                return None;
            }
            let slot = self.sdma_queues.get(device)?;
            let mut guard = slot.lock().expect("sdma_queues lock");
            match &*guard {
                KfdSdmaInitState::Active(q) => Some(Arc::clone(q)),
                KfdSdmaInitState::Unavailable => None,
                KfdSdmaInitState::Uninitialized => match self.create_device_sdma_queue(device) {
                    Ok(q) => {
                        let arc_q = Arc::new(q);
                        *guard = KfdSdmaInitState::Active(Arc::clone(&arc_q));
                        Some(arc_q)
                    }
                    Err(_) => {
                        *guard = KfdSdmaInitState::Unavailable;
                        None
                    }
                },
            }
        }

        fn active_sdma_queue(&self, device: usize) -> Option<Arc<KfdSdmaQueue>> {
            if Self::sdma_disabled_by_env() {
                return None;
            }
            let slot = self.sdma_queues.get(device)?;
            let guard = slot.lock().expect("sdma_queues lock");
            match &*guard {
                KfdSdmaInitState::Active(q) => Some(Arc::clone(q)),
                KfdSdmaInitState::Uninitialized | KfdSdmaInitState::Unavailable => None,
            }
        }

        fn submit_encoder_to_sdma_ring(
            &self,
            sdma_q: &KfdSdmaQueue,
            encoder: &SdmaRingEncoder,
            ring_state: &mut KfdSdmaRingState,
        ) -> Result<(), HalError> {
            const MAX_PACKETS_PER_RING_BATCH: usize = 1024;

            let total_pkts = encoder.packet_count();
            if total_pkts == 0 {
                return Ok(());
            }

            let rptr_atom = unsafe { &*(sdma_q.rptr_host as *const AtomicU64) };
            let mut batch_start = 0usize;
            while batch_start < total_pkts {
                let batch_end = (batch_start + MAX_PACKETS_PER_RING_BATCH).min(total_pkts);
                let plan = encoder.plan_range_submission(
                    batch_start..batch_end,
                    ring_state.wptr_bytes,
                    sdma_q.ring_bytes,
                )?;
                if plan.emitted_bytes > 0 {
                    if !sdma_ring_has_space_for(
                        ring_state.wptr_bytes,
                        rptr_atom.load(Ordering::Acquire),
                        plan.emitted_bytes,
                        sdma_q.ring_bytes,
                    ) {
                        let start = Instant::now();
                        let timeout = Duration::from_millis(self.watchdog_ms);
                        let mut spins = 0u32;
                        while !sdma_ring_has_space_for(
                            ring_state.wptr_bytes,
                            rptr_atom.load(Ordering::Acquire),
                            plan.emitted_bytes,
                            sdma_q.ring_bytes,
                        ) {
                            if start.elapsed() >= timeout {
                                let observed_rptr = rptr_atom.load(Ordering::Acquire);
                                return Err(HalError::ExecutionError(format!(
                                    "SDMA queue {} full after {}ms timeout (wptr_bytes={}, rptr_bytes={observed_rptr}, ring_bytes={})",
                                    sdma_q.kfd_queue_id,
                                    self.watchdog_ms,
                                    ring_state.wptr_bytes,
                                    sdma_q.ring_bytes
                                )));
                            }
                            spins += 1;
                            if spins < 256 {
                                core::hint::spin_loop();
                            } else if spins < 1024 {
                                std::thread::yield_now();
                            } else {
                                std::thread::sleep(Duration::from_micros(50));
                            }
                        }
                    }

                    // SAFETY: `sdma_ring_has_space_for` verified `[wptr_bytes .. new_wptr_bytes)`
                    // is free in `[ring_host .. ring_host + ring_bytes)`.
                    unsafe {
                        plan.write_to_ring_ptr(sdma_q.ring_host as *mut u8, sdma_q.ring_bytes)?;

                        let new_wptr_bytes = plan.new_wptr_bytes;
                        let wptr_atom = &*(sdma_q.wptr_host as *const AtomicU64);
                        wptr_atom.store(new_wptr_bytes, Ordering::Release);
                        fence(Ordering::SeqCst);

                        let doorbell_ptr = (sdma_q.doorbell_page_host
                            + sdma_q.doorbell_offset_in_page)
                            as *mut u64;
                        core::ptr::write_volatile(doorbell_ptr, new_wptr_bytes);
                    }
                    ring_state.wptr_bytes = plan.new_wptr_bytes;
                }
                batch_start = batch_end;
            }
            Ok(())
        }

        fn kfd_active_spin_duration() -> Duration {
            let ms = std::env::var("AMDA_KFD_ACTIVE_SPIN_MS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(100);
            Duration::from_millis(ms)
        }

        fn wait_sdma_internal_fence(
            &self,
            sdma_q: &KfdSdmaQueue,
            target_seq: u64,
        ) -> Result<(), HalError> {
            let fence_atom = unsafe { &*(sdma_q.fence_host as *const AtomicU64) };
            let start = Instant::now();
            let timeout = Duration::from_millis(self.watchdog_ms);
            let spin_limit = Self::kfd_active_spin_duration().min(timeout);
            let mut active_spins = 0u32;
            loop {
                if fence_atom.load(Ordering::Acquire) >= target_seq {
                    return Ok(());
                }
                active_spins = active_spins.wrapping_add(1);
                if (active_spins & 63) == 0 && start.elapsed() >= spin_limit {
                    break;
                }
                core::hint::spin_loop();
            }

            let mut kfd_event_id = sdma_q.fence_event.map(|ev| ev.event_id);
            let mut fallback_spins = 0u32;
            loop {
                let cur = fence_atom.load(Ordering::Acquire);
                if cur >= target_seq {
                    return Ok(());
                }
                let elapsed = start.elapsed();
                if elapsed >= timeout {
                    return Err(HalError::ExecutionError(format!(
                        "SDMA queue {} watchdog timeout after {}ms waiting for fence {target_seq} (observed {cur})",
                        sdma_q.kfd_queue_id, self.watchdog_ms
                    )));
                }

                if let Some(ev_id) = kfd_event_id {
                    let rem = timeout.saturating_sub(elapsed);
                    let remaining_ms = (rem.as_nanos().div_ceil(1_000_000)) as u64;
                    let slice_ms = remaining_ms.clamp(1, 5) as u32;
                    let mut ev_data = KfdEventData {
                        event_id: ev_id,
                        ..KfdEventData::default()
                    };
                    let mut wait_args = KfdIoctlWaitEventsArgs {
                        events_ptr: (&mut ev_data as *mut KfdEventData) as u64,
                        num_events: 1,
                        wait_for_all: 1,
                        timeout: slice_ms,
                        wait_result: 0,
                    };
                    if fence_atom.load(Ordering::Acquire) >= target_seq {
                        return Ok(());
                    }
                    let rc = unsafe {
                        ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_WAIT_EVENTS),
                            &mut wait_args as *mut KfdIoctlWaitEventsArgs as *mut c_void,
                        )
                    };
                    if fence_atom.load(Ordering::Acquire) >= target_seq {
                        return Ok(());
                    }
                    if rc < 0 {
                        const EINTR: i32 = 4;
                        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                        if errno != EINTR {
                            kfd_event_id = None;
                        }
                    }
                    continue;
                }

                fallback_spins += 1;
                if fallback_spins < 256 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
        }

        fn sdma_copy_sync(
            &self,
            sdma_q: &KfdSdmaQueue,
            dst: u64,
            src: u64,
            len: usize,
            local_dtod: bool,
        ) -> Result<(), HalError> {
            let chunks = len.div_ceil(crate::sdma::SDMA_MAX_COPY_CHUNK_BYTES);
            let mut encoder = SdmaRingEncoder::with_capacity(chunks + 6);
            if local_dtod && sdma_q.isa == IsaTarget::Gfx1030 {
                encoder.push_gfx1030_dtod(src, dst, len);
            } else {
                encoder.push_copy_linear(src, dst, len);
            }

            let seq = {
                let mut ring_state = sdma_q.ring_state.lock().expect("sdma ring_state lock");
                let seq = ring_state.next_fence_seq;
                ring_state.next_fence_seq = ring_state.next_fence_seq.wrapping_add(1);
                encoder.push_hsa_signal_completion(
                    sdma_q.isa,
                    sdma_q.gpu_va_fence,
                    seq as i64,
                    sdma_q.fence_event,
                );
                self.submit_encoder_to_sdma_ring(sdma_q, &encoder, &mut ring_state)?;
                seq
            };

            self.wait_sdma_internal_fence(sdma_q, seq)
        }

        /// Ensures one persistent scratch backing allocation per device so destroying transient
        /// queues never frees the process-wide `AMDKFD_IOC_SET_SCRATCH_BACKING_VA` region.
        fn ensure_device_scratch(
            &self,
            device: usize,
            rt: &KfdDeviceRuntime,
        ) -> Result<KfdDeviceScratch, HalError> {
            let slot = self
                .device_scratch
                .get(device)
                .ok_or(HalError::DeviceNotFound(device))?;
            let mut guard = slot.lock().expect("device_scratch lock");
            if let Some(existing) = *guard {
                return Ok(existing);
            }
            let default_lane_bytes =
                kfd_scratch_default_lane_bytes(rt.isa, rt.vram_bytes, rt.is_apu);
            let per_lane_bytes = std::env::var("AMDA_SCRATCH_LANE_BYTES")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v >= 256)
                .unwrap_or(default_lane_bytes)
                .div_ceil(16)
                * 16;
            let default_waves_per_xcc = kfd_scratch_waves_per_xcc(rt.isa, rt.num_shader_engines);
            let min_waves = match rt.isa {
                IsaTarget::Gfx1100
                | IsaTarget::Gfx1101
                | IsaTarget::Gfx1102
                | IsaTarget::Gfx1103
                | IsaTarget::Gfx1150
                | IsaTarget::Gfx1151
                | IsaTarget::Gfx1200
                | IsaTarget::Gfx1201 => rt.num_shader_engines.max(1),
                _ => 1,
            };
            let waves_per_xcc = std::env::var("AMDA_SCRATCH_WAVES")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v >= min_waves)
                .unwrap_or(default_waves_per_xcc);
            let per_wave64_bytes = per_lane_bytes * 64;
            let scratch_bytes = rt
                .num_xcc
                .max(1)
                .saturating_mul(waves_per_xcc)
                .saturating_mul(per_wave64_bytes);
            let scratch_alloc = self
                .alloc_kfd_buffer(device, scratch_bytes, KFD_SCRATCH_ALIGNMENT, false, false)
                .or_else(|_| {
                    self.alloc_kfd_buffer(device, scratch_bytes, KFD_SCRATCH_ALIGNMENT, false, true)
                })?;
            let mut scratch_va_args = KfdIoctlSetScratchBackingVaArgs {
                va_addr: scratch_alloc.gpu_va,
                gpu_id: rt.gpu_id,
                pad: 0,
            };
            unsafe {
                let _ = ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_SET_SCRATCH_BACKING_VA),
                    &mut scratch_va_args as *mut KfdIoctlSetScratchBackingVaArgs as *mut c_void,
                );
            }
            let scratch = KfdDeviceScratch {
                gpu_va: scratch_alloc.gpu_va,
                bytes: scratch_bytes,
                per_lane_bytes,
                waves_per_xcc,
            };
            *guard = Some(scratch);
            Ok(scratch)
        }

        /// Allocates queue control pointers (`4 KiB`) inside their own dedicated `2 MiB` GPUVM PDE
        /// so neighboring queue/module churn never invalidates or shares `amd_queue_t`'s L0 PDE.
        fn alloc_isolated_queue_ptrs(&self, device: usize) -> Result<KfdAllocation, HalError> {
            let pde_pages = GPUVM_PDE_SIZE / PAGE_SIZE;
            self.alloc_kfd_buffer_with_flags(
                device,
                PAGE_SIZE,
                GPUVM_PDE_SIZE,
                true,
                true,
                KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
                pde_pages,
                false,
            )
            .or_else(|_| {
                self.alloc_kfd_buffer_with_flags(
                    device,
                    PAGE_SIZE,
                    GPUVM_PDE_SIZE,
                    true,
                    true,
                    0,
                    pde_pages,
                    false,
                )
            })
        }
    }

    impl Drop for KfdBackend {
        fn drop(&mut self) {
            for slot in &self.sdma_queues {
                let state = core::mem::replace(
                    &mut *slot.lock().expect("sdma_queues lock"),
                    KfdSdmaInitState::Unavailable,
                );
                if let KfdSdmaInitState::Active(sdma_q) = state {
                    self.destroy_sdma_queue(&sdma_q);
                }
            }

            let queue_ids: Vec<u64> = self
                .queues
                .read()
                .expect("queues lock")
                .keys()
                .copied()
                .collect();
            for qid in queue_ids {
                let _ = self.destroy_queue(QueueId(qid));
            }

            for slot in &self.device_scratch {
                if let Some(scratch) = slot.lock().expect("device_scratch lock").take() {
                    let _ = self.free_kfd_buffer(scratch.gpu_va);
                }
            }

            let sig_ids: Vec<u64> = self
                .signals
                .read()
                .expect("signals lock")
                .keys()
                .copied()
                .collect();
            for sid in sig_ids {
                let _ = self.destroy_signal(SignalId(sid));
            }

            let obj_ids: Vec<u64> = self
                .code_objects
                .read()
                .expect("code_objects lock")
                .keys()
                .copied()
                .collect();
            for oid in obj_ids {
                let _ = self.unload_code_object(CodeObjectId(oid));
            }

            *self.event_page.lock().expect("event_page lock") = None;

            let remaining: Vec<u64> = self
                .allocations
                .read()
                .expect("allocations lock")
                .keys()
                .copied()
                .collect();
            for ptr in remaining {
                let _ = self.free_kfd_buffer(ptr);
            }

            for rt in &mut self.dev_rt {
                if let Some(page) = rt.hdp.take() {
                    page.release(self.kfd_fd);
                }
                if rt.owns_drm_fd && rt.drm_fd >= 0 {
                    unsafe { close(rt.drm_fd) };
                }
            }
            if self.kfd_fd >= 0 {
                unsafe { close(self.kfd_fd) };
            }
        }
    }

    impl DeviceBackend for KfdBackend {
        fn devices(&self) -> &[DeviceInfo] {
            &self.devices
        }

        fn alloc_coherent_host_staging(
            &self,
            device: usize,
            size: usize,
        ) -> Result<Option<(u64, *mut u8)>, HalError> {
            let alloc = self.alloc_coherent_control_buffer(device, size, PAGE_SIZE, false)?;
            if alloc.host_addr == 0 {
                let _ = self.free_kfd_buffer(alloc.gpu_va);
                return Ok(None);
            }
            Ok(Some((alloc.gpu_va, alloc.host_addr as *mut u8)))
        }

        fn alloc_vram(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
            let rec = self.alloc_dgpu_vram_with_host_fallback(device, size, align, false)?;
            Ok(rec.gpu_va)
        }

        fn alloc_coherent_vram(
            &self,
            device: usize,
            size: usize,
            align: usize,
            map_all_gpus: bool,
        ) -> Result<u64, HalError> {
            let rec = self
                .alloc_kfd_buffer_with_flags(
                    device,
                    size,
                    align,
                    false,
                    false,
                    KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
                    1,
                    map_all_gpus,
                )
                .or_else(|_| {
                    self.alloc_kfd_buffer_with_flags(
                        device,
                        size,
                        align,
                        false,
                        false,
                        KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT,
                        1,
                        map_all_gpus,
                    )
                })
                .or_else(|_| {
                    self.alloc_kfd_buffer_with_flags(
                        device,
                        size,
                        align,
                        false,
                        false,
                        KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                        1,
                        map_all_gpus,
                    )
                })
                .or_else(|_| {
                    self.alloc_coherent_control_buffer_ext(device, size, align, false, map_all_gpus)
                })?;
            if rec.host_addr != 0 {
                unsafe {
                    core::ptr::write_bytes(rec.host_addr as *mut u8, 0, rec.map_len);
                }
                publish_host_write(self.dev_rt[device].hdp.as_ref().filter(|_| rec.is_vram));
                fence(Ordering::SeqCst);
            } else {
                let zeros = vec![0u8; size.max(1)];
                self.copy_htod(device, rec.gpu_va, &zeros)?;
            }
            Ok(rec.gpu_va)
        }

        fn ensure_peer_mapped(&self, device: usize, ptr: u64, len: usize) -> Result<bool, HalError> {
            self.check_device(device)?;
            let total_devs = self.dev_rt.len();
            if total_devs <= 1 {
                return Ok(true);
            }
            if self.shared_va_alloc.is_none() || ptr == 0 {
                return Ok(false);
            }
            let check_len = len.max(1);
            let mut key_va = None;
            {
                let allocs = self.allocations.read().expect("allocations read lock");
                if let Some((&base, rec)) = allocs.range(..=ptr).next_back() {
                    let off = (ptr - base) as usize;
                    if off.saturating_add(check_len) <= rec.map_len {
                        if rec.mapped_gpu_ids.len() >= total_devs {
                            return Ok(true);
                        }
                        key_va = Some(base);
                    }
                }
            }
            let Some(base_va) = key_va else {
                return Ok(false);
            };
            let mut allocs = self.allocations.write().expect("allocations write lock");
            let Some(rec) = allocs.get_mut(&base_va) else {
                return Ok(false);
            };
            let mut missing_gids: Vec<u32> = self
                .dev_rt
                .iter()
                .map(|d| d.gpu_id)
                .filter(|gid| !rec.mapped_gpu_ids.contains(gid))
                .collect();
            if !missing_gids.is_empty() {
                let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                    handle: rec.kfd_handle,
                    device_ids_array_ptr: missing_gids.as_mut_ptr() as u64,
                    n_devices: missing_gids.len() as u32,
                    n_success: 0,
                };
                let rc = unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
                        &mut map_args as *mut KfdIoctlMapMemoryToGpuArgs as *mut c_void,
                    )
                };
                if rc == 0 {
                    let mapped_n = (map_args.n_success as usize).min(missing_gids.len());
                    for &gid in &missing_gids[..mapped_n] {
                        if !rec.mapped_gpu_ids.contains(&gid) {
                            rec.mapped_gpu_ids.push(gid);
                        }
                    }
                }
            }
            Ok(rec.mapped_gpu_ids.len() >= total_devs)
        }

        fn is_hardware_backend(&self) -> bool {
            true
        }

        fn free_vram(&self, device: usize, ptr: u64) -> Result<(), HalError> {
            self.check_device(device)?;
            self.free_kfd_buffer(ptr)
        }

        fn reserve_va(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
            self.check_device(device)?;
            if size == 0 {
                return Err(HalError::OutOfMemory("zero-size VA reservation".to_owned()));
            }
            let len = size.div_ceil(PAGE_SIZE) * PAGE_SIZE;
            self.reserve_host_gpu_va(device, len, align.max(PAGE_SIZE), false)
        }

        fn release_va(&self, device: usize, va: u64, size: usize) -> Result<(), HalError> {
            self.check_device(device)?;
            let len = size.div_ceil(PAGE_SIZE) * PAGE_SIZE;
            if self.allocations_overlap(va, len) {
                return Err(HalError::InvalidHandle("VA reservation with live backing"));
            }
            unsafe { munmap(va as *mut c_void, len) };
            self.free_gpu_va(device, va, len);
            Ok(())
        }

        fn alloc_vram_at(&self, device: usize, va: u64, size: usize) -> Result<(), HalError> {
            self.alloc_vram_at_impl(device, va, size)
        }

        fn register_userptr(
            &self,
            device: usize,
            host_ptr: *mut u8,
            size: usize,
        ) -> Result<u64, HalError> {
            self.register_userptr_buffer(device, host_ptr, size)
        }

        fn unregister_userptr(&self, device: usize, gpu_ptr: u64) -> Result<(), HalError> {
            self.unregister_userptr_buffer(device, gpu_ptr)
        }

        fn vram_host_ptr(&self, device: usize, gpu_ptr: u64, size: usize) -> Option<*mut u8> {
            let rt = self.check_device(device).ok()?;
            let resolved = self.resolve_gpu_slice(gpu_ptr, size.max(1), rt.gpu_id).ok()?;
            (!resolved.host_ptr.is_null()).then_some(resolved.host_ptr)
        }

        fn copy_htod(&self, device: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
            let rt = self.check_device(device)?;
            if src.is_empty() {
                return Ok(());
            }
            let dst_info = self.resolve_gpu_slice(dst, src.len(), rt.gpu_id)?;
            if !dst_info.host_ptr.is_null()
                && core::ptr::eq(dst_info.host_ptr as *const u8, src.as_ptr())
            {
                publish_host_write(dst_info.hdp);
                fence(Ordering::SeqCst);
                return Ok(());
            }
            if dst_info.mapped_on_gpu
                && ((!rt.is_apu && src.len() >= SDMA_STAGE_THRESHOLD_BYTES)
                    || dst_info.host_ptr.is_null())
            {
                if let Some(sdma_q) = self.ensure_sdma_queue(device) {
                    let _stage_guard = sdma_q.staging_lock.lock().expect("sdma staging_lock");
                    let mut offset = 0usize;
                    while offset < src.len() {
                        let chunk_len = (src.len() - offset).min(sdma_q.staging_bytes);
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                src[offset..].as_ptr(),
                                sdma_q.staging_host as *mut u8,
                                chunk_len,
                            );
                        }
                        fence(Ordering::Release);
                        self.sdma_copy_sync(
                            &sdma_q,
                            dst + offset as u64,
                            sdma_q.gpu_va_staging,
                            chunk_len,
                            false,
                        )?;
                        offset += chunk_len;
                    }
                    return Ok(());
                }
            }
            if dst_info.host_ptr.is_null() {
                return Err(HalError::KfdError(
                    "GPU allocation lacks host mmap access".to_owned(),
                ));
            }
            unsafe { dst_info.write_host(src) };
            Ok(())
        }

        fn copy_dtoh(&self, device: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
            let rt = self.check_device(device)?;
            if dst.is_empty() {
                return Ok(());
            }
            let src_info = self.resolve_gpu_slice(src, dst.len(), rt.gpu_id)?;
            if !src_info.host_ptr.is_null()
                && core::ptr::eq(src_info.host_ptr as *const u8, dst.as_ptr())
            {
                fence(Ordering::SeqCst);
                return Ok(());
            }
            if src_info.mapped_on_gpu
                && ((!rt.is_apu && dst.len() >= SDMA_STAGE_THRESHOLD_BYTES)
                    || src_info.host_ptr.is_null())
            {
                if let Some(sdma_q) = self.ensure_sdma_queue(device) {
                    let _stage_guard = sdma_q.staging_lock.lock().expect("sdma staging_lock");
                    let mut offset = 0usize;
                    while offset < dst.len() {
                        let chunk_len = (dst.len() - offset).min(sdma_q.staging_bytes);
                        self.sdma_copy_sync(
                            &sdma_q,
                            sdma_q.gpu_va_staging,
                            src + offset as u64,
                            chunk_len,
                            false,
                        )?;
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                sdma_q.staging_host as *const u8,
                                dst[offset..].as_mut_ptr(),
                                chunk_len,
                            );
                        }
                        offset += chunk_len;
                    }
                    return Ok(());
                }
            }
            if src_info.host_ptr.is_null() {
                return Err(HalError::KfdError(
                    "GPU allocation lacks host mmap access".to_owned(),
                ));
            }
            unsafe { src_info.read_host(dst) };
            Ok(())
        }

        fn copy_dtod(&self, device: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
            let rt = self.check_device(device)?;
            if len == 0 {
                return Ok(());
            }
            let src_info = self.resolve_gpu_slice(src, len, rt.gpu_id)?;
            let dst_info = self.resolve_gpu_slice(dst, len, rt.gpu_id)?;
            if dst == src {
                return Ok(());
            }
            if src_info.mapped_on_gpu && dst_info.mapped_on_gpu {
                let maybe_sdma = if len >= SDMA_DTOD_THRESHOLD_BYTES
                    || src_info.host_ptr.is_null()
                    || dst_info.host_ptr.is_null()
                {
                    self.ensure_sdma_queue(device)
                } else {
                    self.active_sdma_queue(device)
                };
                if let Some(sdma_q) = maybe_sdma {
                    return self.sdma_copy_sync(&sdma_q, dst, src, len, true);
                }
            }
            if src_info.host_ptr.is_null() || dst_info.host_ptr.is_null() {
                return Err(HalError::KfdError(
                    "GPU allocation lacks host mmap access".to_owned(),
                ));
            }
            if len <= 4096 {
                let mut stack_tmp = [0u8; 4096];
                unsafe {
                    src_info.read_host(&mut stack_tmp[..len]);
                    dst_info.write_host(&stack_tmp[..len]);
                }
            } else {
                let mut tmp = vec![0u8; len];
                unsafe {
                    src_info.read_host(&mut tmp);
                    dst_info.write_host(&tmp);
                }
            }
            Ok(())
        }

        fn submit_dma_copy(
            &self,
            device: usize,
            dst: u64,
            src: u64,
            len: usize,
            wait_signal: Option<SignalId>,
            completion_signal: SignalId,
        ) -> Result<(), HalError> {
            let rt = self.check_device(device)?;
            let gpu_id = rt.gpu_id;

            let both_mapped = if len > 0 {
                let src_info = self.resolve_gpu_slice(src, len, gpu_id)?;
                let dst_info = self.resolve_gpu_slice(dst, len, gpu_id)?;
                src_info.mapped_on_gpu && dst_info.mapped_on_gpu
            } else {
                true
            };

            let value_off = core::mem::offset_of!(HsaSignalStruct, value) as u64;
            let (wait_value_va, comp_value_va, comp_host_addr, comp_event) = {
                let guard = self.signals.read().expect("signals read lock");
                let w_va = if let Some(w) = wait_signal {
                    let ws = guard
                        .get(&w.0)
                        .ok_or(HalError::InvalidHandle("KFD signal"))?;
                    Some(ws.gpu_va + value_off)
                } else {
                    None
                };
                let cs = guard
                    .get(&completion_signal.0)
                    .ok_or(HalError::InvalidHandle("KFD signal"))?;
                (w_va, cs.gpu_va + value_off, cs.host_addr, cs.sdma_event)
            };

            if both_mapped {
                if let Some(sdma_q) = self.ensure_sdma_queue(device) {
                    if comp_host_addr != 0 {
                        unsafe {
                            let sig_ptr = comp_host_addr as *mut HsaSignalStruct;
                            core::ptr::write_volatile(&mut (*sig_ptr).start_ts, 0);
                            core::ptr::write_volatile(&mut (*sig_ptr).end_ts, 0);
                        }
                    }
                    let chunks = len.div_ceil(crate::sdma::SDMA_MAX_COPY_CHUNK_BYTES);
                    let mut encoder = SdmaRingEncoder::with_capacity(chunks + 5);
                    if let Some(w_va) = wait_value_va {
                        encoder.push_poll_mem_eq(w_va, 0);
                    }
                    if len > 0 && dst != src {
                        encoder.push_copy_linear(src, dst, len);
                    }
                    encoder.push_hsa_signal_completion(sdma_q.isa, comp_value_va, 0, comp_event);

                    let mut ring_state = sdma_q.ring_state.lock().expect("sdma ring_state lock");
                    return self.submit_encoder_to_sdma_ring(&sdma_q, &encoder, &mut ring_state);
                }
            }

            if let Some(w) = wait_signal {
                self.signal_wait(w, 0)?;
            }
            self.copy_dtod(device, dst, src, len)?;
            self.signal_store(completion_signal, 0)
        }

        fn create_queue(&self, device: usize, ring_size: usize) -> Result<QueueId, HalError> {
            let rt = self.check_device(device)?;
            let ring_cap = ring_size.max(64).next_power_of_two();
            let ring_bytes = (ring_cap * 64).max(PAGE_SIZE);
            let q_sizes = rt.q_sizes;

            let ring_alloc = self.alloc_coherent_control_buffer(
                device,
                ring_bytes,
                GPUVM_PDE_SIZE.max(ring_bytes * 2),
                true,
            )?;
            let ptrs_alloc = match self.alloc_isolated_queue_ptrs(device) {
                Ok(a) => a,
                Err(e) => {
                    let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                    return Err(e);
                }
            };
            // The CP's EOP fetcher reads the end-of-pipe ring through UTCL2, and that fetch
            // requires execute permission on the mapping.  A non-executable EOP buffer takes a
            // no-execute protection fault (UTCL2 client CPF, RW=read), after which the CP decodes
            // the failed fetch as an illegal opcode and resets the queue.  ROCr always allocates
            // the EOP buffer executable, so do the same here.
            let mut eop_alloc =
                match self.alloc_kfd_buffer(device, q_sizes.eop_bytes, PAGE_SIZE, true, false) {
                    Ok(a) => a,
                    Err(e) => {
                        let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                        let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                        return Err(e);
                    }
                };
            let ctx_alloc = match self.alloc_kfd_buffer(
                device,
                q_sizes.ctx_save_restore_bytes,
                PAGE_SIZE,
                false,
                true,
            ) {
                Ok(a) => a,
                Err(e) => {
                    let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                    let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                    let _ = self.free_kfd_buffer(eop_alloc.gpu_va);
                    return Err(e);
                }
            };

            let scratch = match self.ensure_device_scratch(device, rt) {
                Ok(s) => s,
                Err(e) => {
                    let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                    let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                    let _ = self.free_kfd_buffer(eop_alloc.gpu_va);
                    let _ = self.free_kfd_buffer(ctx_alloc.gpu_va);
                    return Err(e);
                }
            };

            if ring_alloc.host_addr == 0 || ptrs_alloc.host_addr == 0 {
                let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                let _ = self.free_kfd_buffer(eop_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ctx_alloc.gpu_va);
                return Err(HalError::KfdError(
                    "failed to host-map KFD AQL queue ring or pointers".to_owned(),
                ));
            }

            let per_wave64_bytes = scratch.per_lane_bytes * 64;
            let tmpring_size = compute_amd_queue_tmpring_size_for_se(
                rt.isa,
                scratch.waves_per_xcc as u32,
                per_wave64_bytes,
                rt.num_shader_engines as u32,
            );
            let scratch_rsrc = scratch_descriptor_for_isa(rt.isa, scratch.gpu_va, scratch.bytes);

            unsafe {
                core::ptr::write_bytes(ring_alloc.host_addr as *mut u8, 0, ring_bytes);
                for slot in 0..ring_cap {
                    let hdr_ptr = (ring_alloc.host_addr + slot * 64) as *mut u16;
                    // HSA_PACKET_TYPE_INVALID = 1 (`0x0000` is VENDOR_SPECIFIC!)
                    core::ptr::write_volatile(hdr_ptr, 1u16.to_le());
                }
                core::ptr::write_bytes(ptrs_alloc.host_addr as *mut u8, 0, PAGE_SIZE);
                // Populate HSA `amd_queue_t` header (`features = KERNEL_DISPATCH`, `base_address`, `size`).
                core::ptr::write_volatile((ptrs_alloc.host_addr + 4) as *mut u32, 1u32);
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + 8) as *mut u64,
                    ring_alloc.gpu_va,
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + 24) as *mut u32,
                    ring_cap as u32,
                );
                // Populate aperture hi words, CU/wave bounds, and hardware private/scratch ring fields.
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_GROUP_APERTURE_BASE_HI_OFFSET) as *mut u32,
                    (rt.lds_base >> 32) as u32,
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_PRIVATE_APERTURE_BASE_HI_OFFSET) as *mut u32,
                    (rt.scratch_base >> 32) as u32,
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_MAX_CU_ID_OFFSET) as *mut u32,
                    rt.compute_units.saturating_sub(1),
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_MAX_WAVE_ID_OFFSET) as *mut u32,
                    31u32,
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_READ_DISPATCH_ID_FIELD_BASE_OFFSET)
                        as *mut u32,
                    AMD_QUEUE_READ_DISPATCH_ID_OFFSET as u32,
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_COMPUTE_TMPRING_SIZE_OFFSET) as *mut u32,
                    tmpring_size,
                );
                let rsrc_ptr = (ptrs_alloc.host_addr
                    + AMD_QUEUE_SCRATCH_RESOURCE_DESCRIPTOR_OFFSET)
                    as *mut [u32; 4];
                core::ptr::write_volatile(rsrc_ptr, scratch_rsrc);
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_SCRATCH_BACKING_MEMORY_LOCATION_OFFSET)
                        as *mut u64,
                    scratch.gpu_va,
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_SCRATCH_BACKING_MEMORY_BYTE_SIZE_OFFSET)
                        as *mut u64,
                    scratch.bytes as u64,
                );
                core::ptr::write_volatile(
                    (ptrs_alloc.host_addr + AMD_QUEUE_SCRATCH_WAVE64_LANE_BYTE_SIZE_OFFSET)
                        as *mut u32,
                    scratch.per_lane_bytes as u32,
                );
                let q_props_ptr =
                    (ptrs_alloc.host_addr + AMD_QUEUE_PROPERTIES_OFFSET) as *mut u32;
                let profiling_enabled = std::env::var("AMDA_PROFILE").as_deref() == Ok("1")
                    || std::env::var_os("AMDA_PROFILE_JSON").is_some();
                let q_props = if profiling_enabled {
                    AMD_QUEUE_PROPERTIES_IS_PTR64 | AMD_QUEUE_PROPERTIES_ENABLE_PROFILING
                } else {
                    AMD_QUEUE_PROPERTIES_IS_PTR64
                };
                core::ptr::write_volatile(q_props_ptr, q_props);
                fence(Ordering::SeqCst);
            }

            let wptr_va = ptrs_alloc.gpu_va + AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET as u64;
            let rptr_va = ptrs_alloc.gpu_va + AMD_QUEUE_READ_DISPATCH_ID_OFFSET as u64;
            let mut create_args = KfdIoctlCreateQueueArgs {
                ring_base_address: ring_alloc.gpu_va,
                write_pointer_address: wptr_va,
                read_pointer_address: rptr_va,
                doorbell_offset: 0,
                ring_size: ring_bytes as u32,
                gpu_id: rt.gpu_id,
                queue_type: KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
                queue_percentage: 100,
                queue_priority: 7,
                queue_id: 0,
                eop_buffer_address: eop_alloc.gpu_va,
                eop_buffer_size: eop_alloc.map_len as u64,
                ctx_save_restore_address: ctx_alloc.gpu_va,
                ctx_save_restore_size: rt.per_xcc_cwsr_size,
                ctl_stack_size: q_sizes.ctl_stack_bytes as u32,
                sdma_engine_id: 0,
                metadata_ring_size: 0,
            };

            let mut rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_CREATE_QUEUE),
                    &mut create_args as *mut KfdIoctlCreateQueueArgs as *mut c_void,
                )
            };
            if rc < 0
                && std::io::Error::last_os_error().raw_os_error() == Some(EINVAL)
                && rt.num_xcc > 1
            {
                let alt_eop_bytes = if q_sizes.eop_bytes == PAGE_SIZE {
                    PAGE_SIZE * rt.num_xcc
                } else {
                    PAGE_SIZE
                };
                if let Ok(alt_eop) =
                    self.alloc_kfd_buffer(device, alt_eop_bytes, PAGE_SIZE, true, false)
                {
                    let _ = self.free_kfd_buffer(eop_alloc.gpu_va);
                    eop_alloc = alt_eop;
                    create_args.eop_buffer_address = eop_alloc.gpu_va;
                    create_args.eop_buffer_size = eop_alloc.map_len as u64;
                    rc = unsafe {
                        ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_CREATE_QUEUE),
                            &mut create_args as *mut KfdIoctlCreateQueueArgs as *mut c_void,
                        )
                    };
                }
            }
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                let _ = self.free_kfd_buffer(eop_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ctx_alloc.gpu_va);
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_CREATE_QUEUE failed ({err})"
                )));
            }

            let slice_mask = (KFD_DOORBELL_PROCESS_SLICE as u64) - 1;
            let slice_off = (create_args.doorbell_offset & !slice_mask) as c_long;
            let slice_in_off = (create_args.doorbell_offset & slice_mask) as usize;
            let mut doorbell_mmap_len = KFD_DOORBELL_PROCESS_SLICE;
            let mut in_page_off = slice_in_off;
            let mut db_ptr = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    KFD_DOORBELL_PROCESS_SLICE,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    self.kfd_fd,
                    slice_off,
                )
            };
            if db_ptr as usize == MAP_FAILED {
                let page_off = (create_args.doorbell_offset & !((PAGE_SIZE as u64) - 1)) as c_long;
                in_page_off = (create_args.doorbell_offset & ((PAGE_SIZE as u64) - 1)) as usize;
                doorbell_mmap_len = PAGE_SIZE;
                db_ptr = unsafe {
                    mmap(
                        core::ptr::null_mut(),
                        PAGE_SIZE,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED,
                        self.kfd_fd,
                        page_off,
                    )
                };
            }
            if db_ptr as usize == MAP_FAILED {
                let err = std::io::Error::last_os_error();
                let d_args = KfdIoctlDestroyQueueArgs {
                    queue_id: create_args.queue_id,
                    pad: 0,
                };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_DESTROY_QUEUE),
                        &d_args as *const KfdIoctlDestroyQueueArgs as *mut c_void,
                    );
                }
                let _ = self.free_kfd_buffer(ring_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ptrs_alloc.gpu_va);
                let _ = self.free_kfd_buffer(eop_alloc.gpu_va);
                let _ = self.free_kfd_buffer(ctx_alloc.gpu_va);
                return Err(HalError::KfdError(format!(
                    "mmap for KFD doorbell failed ({err})"
                )));
            }

            mark_dontfork(db_ptr, doorbell_mmap_len);

            let id = self.next_handle();
            self.queues.write().expect("queues write lock").insert(
                id,
                KfdQueue {
                    gpu_va_ring: ring_alloc.gpu_va,
                    gpu_va_ptrs: ptrs_alloc.gpu_va,
                    gpu_va_eop: eop_alloc.gpu_va,
                    gpu_va_ctx: ctx_alloc.gpu_va,
                    kfd_queue_id: create_args.queue_id,
                    ring_cap,
                    ring_host: ring_alloc.host_addr,
                    wptr_host: ptrs_alloc.host_addr + AMD_QUEUE_WRITE_DISPATCH_ID_OFFSET,
                    rptr_host: ptrs_alloc.host_addr + AMD_QUEUE_READ_DISPATCH_ID_OFFSET,
                    doorbell_page_host: db_ptr as usize,
                    doorbell_mmap_len,
                    doorbell_offset_in_page: in_page_off,
                    write_idx: Mutex::new(0),
                    scratch_per_lane_bytes: scratch.per_lane_bytes,
                },
            );
            Ok(QueueId(id))
        }

        fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError> {
            let q = self
                .queues
                .write()
                .expect("queues write lock")
                .remove(&queue.0)
                .ok_or(HalError::InvalidHandle("KFD queue"))?;

            let d_args = KfdIoctlDestroyQueueArgs {
                queue_id: q.kfd_queue_id,
                pad: 0,
            };
            unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_DESTROY_QUEUE),
                    &d_args as *const KfdIoctlDestroyQueueArgs as *mut c_void,
                );
                if q.doorbell_page_host != 0 {
                    munmap(q.doorbell_page_host as *mut c_void, q.doorbell_mmap_len);
                }
            }
            let _ = self.free_kfd_buffer(q.gpu_va_ring);
            let _ = self.free_kfd_buffer(q.gpu_va_ptrs);
            let _ = self.free_kfd_buffer(q.gpu_va_eop);
            let _ = self.free_kfd_buffer(q.gpu_va_ctx);
            Ok(())
        }

        fn create_signal(&self, initial_value: i64) -> Result<SignalId, HalError> {
            let alloc =
                self.alloc_coherent_control_buffer_ext(0, PAGE_SIZE, 64, false, true)?;
            if alloc.host_addr == 0 {
                let _ = self.free_kfd_buffer(alloc.gpu_va);
                return Err(HalError::KfdError(
                    "failed to host-map coherent HSA signal memory".to_owned(),
                ));
            }
            let event_info = self.try_create_signal_event();
            let kfd_event_id = event_info.map(|ev| ev.event_id);
            let sdma_event = event_info.map(|ev| SdmaEventNotification {
                mailbox_gpu_va: ev.mailbox_gpu_va,
                trigger_data: ev.trigger_data,
                event_id: ev.event_id,
            });
            unsafe {
                let sig = alloc.host_addr as *mut HsaSignalStruct;
                core::ptr::write_bytes(sig as *mut u8, 0, size_of::<HsaSignalStruct>());
                (*sig).kind = AMD_SIGNAL_KIND_USER;
                if let Some(KfdSignalEvent {
                    event_id: _,
                    trigger_data,
                    mailbox_gpu_va,
                }) = event_info
                {
                    (*sig).event_mailbox_ptr = mailbox_gpu_va;
                    (*sig).event_id = trigger_data;
                }
                (*sig).value.store(initial_value, Ordering::Release);
            }
            let sig_va = alloc.gpu_va;
            self.signals.write().expect("signals write lock").insert(
                sig_va,
                KfdSignal {
                    gpu_va: sig_va,
                    host_addr: alloc.host_addr,
                    event_id: kfd_event_id,
                    sdma_event,
                },
            );
            Ok(SignalId(sig_va))
        }

        fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError> {
            let s = self
                .signals
                .write()
                .expect("signals write lock")
                .remove(&signal.0)
                .ok_or(HalError::InvalidHandle("KFD signal"))?;
            if let Some(ev_id) = s.event_id {
                let d_args = KfdIoctlDestroyEventArgs {
                    event_id: ev_id,
                    pad: 0,
                };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_DESTROY_EVENT),
                        &d_args as *const KfdIoctlDestroyEventArgs as *mut c_void,
                    );
                }
            }
            self.free_kfd_buffer(s.gpu_va)
        }

        fn signal_store(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
            let (host_addr, event_id) = {
                let guard = self.signals.read().expect("signals read lock");
                let s = guard
                    .get(&signal.0)
                    .ok_or(HalError::InvalidHandle("KFD signal"))?;
                (s.host_addr, s.event_id)
            };
            unsafe {
                let ptr = host_addr as *mut HsaSignalStruct;
                if value > 0 {
                    core::ptr::write_volatile(&mut (*ptr).start_ts, 0);
                    core::ptr::write_volatile(&mut (*ptr).end_ts, 0);
                }
                (*ptr).value.store(value, Ordering::Release);
                if value <= 0 {
                    if let Some(ev_id) = event_id {
                        let set_args = KfdIoctlSetEventArgs {
                            event_id: ev_id,
                            pad: 0,
                        };
                        let _ = ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_SET_EVENT),
                            &set_args as *const KfdIoctlSetEventArgs as *mut c_void,
                        );
                    }
                }
            }
            Ok(())
        }

        fn signal_load(&self, signal: SignalId) -> Result<i64, HalError> {
            let guard = self.signals.read().expect("signals read lock");
            let s = guard
                .get(&signal.0)
                .ok_or(HalError::InvalidHandle("KFD signal"))?;
            let val = unsafe {
                let ptr = s.host_addr as *const HsaSignalStruct;
                (*ptr).value.load(Ordering::Acquire)
            };
            Ok(val)
        }

        fn signal_wait(&self, signal: SignalId, expected: i64) -> Result<(), HalError> {
            let (host_addr, mut kfd_event_id) = {
                let guard = self.signals.read().expect("signals read lock");
                let s = guard
                    .get(&signal.0)
                    .ok_or(HalError::InvalidHandle("KFD signal"))?;
                (s.host_addr, s.event_id)
            };
            let load_val = || unsafe {
                let ptr = host_addr as *const HsaSignalStruct;
                (*ptr).value.load(Ordering::Acquire)
            };

            let start = Instant::now();
            let timeout = Duration::from_millis(self.watchdog_ms);
            let spin_limit = Self::kfd_active_spin_duration().min(timeout);
            let mut active_spins = 0u32;
            loop {
                if load_val() == expected {
                    return Ok(());
                }
                active_spins = active_spins.wrapping_add(1);
                if (active_spins & 63) == 0 && start.elapsed() >= spin_limit {
                    break;
                }
                core::hint::spin_loop();
            }

            let mut fallback_spins = 0u32;
            let mut last_progress = start;
            let mut last_rptrs: Vec<(u64, u64)> = Vec::new();
            let mut cur_rptrs: Vec<(u64, u64)> = Vec::new();
            loop {
                let cur = load_val();
                if cur == expected {
                    return Ok(());
                }
                if let Ok(qs) = self.queues.try_read() {
                    cur_rptrs.clear();
                    for (&qid, q) in qs.iter() {
                        if q.rptr_host != 0 {
                            let rptr =
                                unsafe { (*(q.rptr_host as *const AtomicU64)).load(Ordering::Acquire) };
                            cur_rptrs.push((qid, rptr));
                        }
                    }
                    if watchdog_rptr_progressed(&mut last_rptrs, &cur_rptrs) {
                        last_progress = Instant::now();
                    }
                }
                let elapsed = last_progress.elapsed();
                if elapsed >= timeout {
                    use std::fmt::Write as _;
                    let mut diag = format!(
                        "=== AMDA WATCHDOG QUEUE DUMP target_signal=0x{:x} val={cur} expected={expected} ===\n",
                        signal.0
                    );
                    let sigs_guard = self.signals.try_read().ok();
                    let kerns_guard = self.kernels.try_read().ok();
                    let queues_guard = self.queues.try_read().ok();
                    let allocs_guard = self.allocations.try_read().ok();
                    let describe_gpu_va = |va: u64| -> String {
                        if va == 0 {
                            return "null".to_owned();
                        }
                        if let Some(ref allocs) = allocs_guard {
                            if let Some((&base, rec)) = allocs.range(..=va).next_back() {
                                let off = va - base;
                                if off < rec.map_len as u64 {
                                    return format!(
                                        "dev={} base=0x{base:x} off=0x{off:x} map_len=0x{:x} host=0x{:x} mapped={:?}",
                                        rec.device, rec.map_len, rec.host_addr, rec.mapped_gpu_ids
                                    );
                                }
                            }
                        }
                        "unmapped_in_allocations".to_owned()
                    };
                    let dump_gpu_bytes = |va: u64, len: usize| -> Option<(usize, u64, Vec<u8>)> {
                        if va == 0 {
                            return None;
                        }
                        let allocs = allocs_guard.as_ref()?;
                        let (&base, rec) = allocs.range(..=va).next_back()?;
                        let off = usize::try_from(va - base).ok()?;
                        if off.checked_add(len)? > rec.map_len || rec.host_addr == 0 {
                            return None;
                        }
                        let mut out = vec![0u8; len];
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                (rec.host_addr as *const u8).add(off),
                                out.as_mut_ptr(),
                                len,
                            );
                        }
                        Some((rec.device, base, out))
                    };
                    let sig_val_str = |va: u64| -> String {
                        if va == 0 {
                            return "0".to_owned();
                        }
                        if let Some(ref sigs) = sigs_guard {
                            if let Some(s) = sigs.get(&va) {
                                if s.host_addr != 0 {
                                    let v = unsafe {
                                        (*(s.host_addr as *const HsaSignalStruct))
                                            .value
                                            .load(Ordering::Acquire)
                                    };
                                    return format!("0x{va:x}(val={v})");
                                }
                            }
                        }
                        format!("0x{va:x}(unknown)")
                    };
                    let mut found_target_slots: Vec<String> = Vec::new();
                    if let Some(ref qs) = queues_guard {
                        let mut qids: Vec<u64> = qs.keys().copied().collect();
                        qids.sort_unstable();
                        for qid in qids {
                            let q = &qs[&qid];
                            let wptr = if q.wptr_host != 0 {
                                unsafe { (*(q.wptr_host as *const AtomicU64)).load(Ordering::Acquire) }
                            } else {
                                0
                            };
                            let rptr = if q.rptr_host != 0 {
                                unsafe { (*(q.rptr_host as *const AtomicU64)).load(Ordering::Acquire) }
                            } else {
                                0
                            };
                            let host_widx = q
                                .write_idx
                                .try_lock()
                                .map(|g| format!("{}", *g))
                                .unwrap_or_else(|_| "locked".to_owned());
                            let _ = writeln!(
                                diag,
                                "  qid={qid} kfd_qid={} wptr={wptr} rptr={rptr} host_widx={host_widx} cap={}",
                                q.kfd_queue_id, q.ring_cap
                            );
                            if rptr < wptr && q.ring_host != 0 && q.ring_cap > 0 {
                                if rptr > 0 {
                                    let prev_slot = rptr - 1;
                                    let ring_slot = ((prev_slot as usize) & (q.ring_cap - 1)) * 64;
                                    let mut pb = [0u8; 64];
                                    unsafe {
                                        core::ptr::copy_nonoverlapping(
                                            (q.ring_host as *const u8).add(ring_slot),
                                            pb.as_mut_ptr(),
                                            64,
                                        );
                                    }
                                    let phdr = u16::from_le_bytes([pb[0], pb[1]]);
                                    let pptype = phdr & 0xff;
                                    let pkobj = u64::from_le_bytes([
                                        pb[32], pb[33], pb[34], pb[35], pb[36], pb[37], pb[38], pb[39],
                                    ]);
                                    let pkname = if pptype == 2 {
                                        kerns_guard
                                            .as_ref()
                                            .and_then(|ks| {
                                                ks.values()
                                                    .find(|e| e.kd_gpu_va == pkobj)
                                                    .map(|e| e.metadata.name.as_str())
                                            })
                                            .unwrap_or("<unknown>")
                                    } else {
                                        "-"
                                    };
                                    let _ = writeln!(
                                        diag,
                                        "    rptr_prev={prev_slot} hdr=0x{phdr:04x}(ptype={pptype}) name={pkname}"
                                    );
                                }
                                let pending = (wptr - rptr).min(q.ring_cap as u64);
                                let mut inspect_slots: Vec<u64> = Vec::with_capacity(4);
                                inspect_slots.push(rptr);
                                if rptr + 1 < wptr {
                                    inspect_slots.push(rptr + 1);
                                }
                                if wptr - 1 > rptr + 1 {
                                    inspect_slots.push(wptr - 1);
                                }
                                for off in 0..pending {
                                    let slot = rptr + off;
                                    let ring_slot = ((slot as usize) & (q.ring_cap - 1)) * 64;
                                    let mut b = [0u8; 64];
                                    unsafe {
                                        core::ptr::copy_nonoverlapping(
                                            (q.ring_host as *const u8).add(ring_slot),
                                            b.as_mut_ptr(),
                                            64,
                                        );
                                    }
                                    let comp_sig = u64::from_le_bytes([
                                        b[56], b[57], b[58], b[59], b[60], b[61], b[62], b[63],
                                    ]);
                                    if comp_sig == signal.0 {
                                        found_target_slots.push(format!("qid={qid} slot={slot}"));
                                        if !inspect_slots.contains(&slot) {
                                            inspect_slots.push(slot);
                                        }
                                    }
                                }
                                inspect_slots.sort_unstable();
                                for slot in inspect_slots {
                                    let ring_slot = ((slot as usize) & (q.ring_cap - 1)) * 64;
                                    let mut b = [0u8; 64];
                                    unsafe {
                                        core::ptr::copy_nonoverlapping(
                                            (q.ring_host as *const u8).add(ring_slot),
                                            b.as_mut_ptr(),
                                            64,
                                        );
                                    }
                                    let hdr = u16::from_le_bytes([b[0], b[1]]);
                                    let ptype = hdr & 0xff;
                                    let barrier = (hdr >> 8) & 1;
                                    let acq = (hdr >> 9) & 3;
                                    let rel = (hdr >> 11) & 3;
                                    let comp_sig = u64::from_le_bytes([
                                        b[56], b[57], b[58], b[59], b[60], b[61], b[62], b[63],
                                    ]);
                                    if ptype == 2 {
                                        let wgx = u16::from_le_bytes([b[4], b[5]]);
                                        let wgy = u16::from_le_bytes([b[6], b[7]]);
                                        let wgz = u16::from_le_bytes([b[8], b[9]]);
                                        let gx = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
                                        let gy = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
                                        let gz = u32::from_le_bytes([b[20], b[21], b[22], b[23]]);
                                        let priv_sz = u32::from_le_bytes([b[24], b[25], b[26], b[27]]);
                                        let lds = u32::from_le_bytes([b[28], b[29], b[30], b[31]]);
                                        let kobj = u64::from_le_bytes([
                                            b[32], b[33], b[34], b[35], b[36], b[37], b[38], b[39],
                                        ]);
                                        let karg = u64::from_le_bytes([
                                            b[40], b[41], b[42], b[43], b[44], b[45], b[46], b[47],
                                        ]);
                                        let kname = kerns_guard
                                            .as_ref()
                                            .and_then(|ks| {
                                                ks.values()
                                                    .find(|e| e.kd_gpu_va == kobj)
                                                    .map(|e| e.metadata.name.as_str())
                                            })
                                            .unwrap_or("<unknown>");
                                        let _ = writeln!(
                                            diag,
                                            "    slot={slot} hdr=0x{hdr:04x}(ptype={ptype} bar={barrier} acq={acq} rel={rel}) KernelDispatch name={kname} wg=[{wgx},{wgy},{wgz}] grid=[{gx},{gy},{gz}] priv_sz={priv_sz} lds={lds} kobj=0x{kobj:x} karg=0x{karg:x} comp_sig={}",
                                            sig_val_str(comp_sig)
                                        );
                                        let _ = writeln!(diag, "      kobj_alloc: {}", describe_gpu_va(kobj));
                                        if let Some((_dev, _base, kd)) = dump_gpu_bytes(kobj, 64) {
                                            let kd_words: Vec<String> = kd
                                                .chunks_exact(4)
                                                .map(|c| format!("0x{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                                                .collect();
                                            let group_seg = u32::from_le_bytes([kd[0], kd[1], kd[2], kd[3]]);
                                            let priv_seg = u32::from_le_bytes([kd[4], kd[5], kd[6], kd[7]]);
                                            let entry_off = i64::from_le_bytes([
                                                kd[16], kd[17], kd[18], kd[19], kd[20], kd[21], kd[22], kd[23],
                                            ]);
                                            let entry_va = kobj.wrapping_add_signed(entry_off);
                                            let rsrc1 = u32::from_le_bytes([kd[48], kd[49], kd[50], kd[51]]);
                                            let rsrc2 = u32::from_le_bytes([kd[52], kd[53], kd[54], kd[55]]);
                                            let _ = writeln!(
                                                diag,
                                                "      kd group_seg={group_seg} priv_seg={priv_seg} entry_off={entry_off} (0x{entry_off:x}) entry_va=0x{entry_va:x} rsrc1=0x{rsrc1:08x} rsrc2=0x{rsrc2:08x} words=[{}]",
                                                kd_words.join(" ")
                                            );
                                            let _ = writeln!(diag, "      entry_alloc: {}", describe_gpu_va(entry_va));
                                            if let Some((_, _, text_head)) = dump_gpu_bytes(entry_va, 32) {
                                                let _ = writeln!(diag, "      entry_bytes[0..32]={text_head:02x?}");
                                            }
                                        }
                                        let _ = writeln!(diag, "      karg_alloc: {}", describe_gpu_va(karg));
                                        let is_mmvq_layout =
                                            kname.contains("mmvq") || kname.contains("mul_mat_vec");
                                        if is_mmvq_layout {
                                            if let Some((_, _, ka)) = dump_gpu_bytes(karg, 112) {
                                                let u64s: Vec<u64> = (0..6)
                                                    .map(|i| {
                                                        let o = i * 8;
                                                        u64::from_le_bytes([
                                                            ka[o], ka[o + 1], ka[o + 2], ka[o + 3],
                                                            ka[o + 4], ka[o + 5], ka[o + 6], ka[o + 7],
                                                        ])
                                                    })
                                                    .collect();
                                                let u32s: Vec<u32> = (0..16)
                                                    .map(|i| {
                                                        let o = 48 + i * 4;
                                                        u32::from_le_bytes([ka[o], ka[o + 1], ka[o + 2], ka[o + 3]])
                                                    })
                                                    .collect();
                                                let _ = writeln!(
                                                    diag,
                                                    "      karg_ptrs vx=0x{:x} vy=0x{:x} dst=0x{:x} xb=0x{:x} gt=0x{:x} gb=0x{:x}",
                                                    u64s[0], u64s[1], u64s[2], u64s[3], u64s[4], u64s[5]
                                                );
                                                let _ = writeln!(
                                                    diag,
                                                    "      karg_u32 ncols_x={} nrows_dst={} stride_row_x={} stride_col_y={} stride_col_dst={} cr={} scx={} scy={} scd={} sr={} ssx={} ssy={} ssd={} glu_op={} glu_lim=0x{:08x} flags=0x{:08x}",
                                                    u32s[0], u32s[1], u32s[2], u32s[3], u32s[4],
                                                    u32s[5], u32s[6], u32s[7], u32s[8], u32s[9],
                                                    u32s[10], u32s[11], u32s[12], u32s[13], u32s[14], u32s[15]
                                                );
                                                let _ = writeln!(diag, "      vx_alloc:  {}", describe_gpu_va(u64s[0]));
                                                let _ = writeln!(diag, "      vy_alloc:  {}", describe_gpu_va(u64s[1]));
                                                let _ = writeln!(diag, "      dst_alloc: {}", describe_gpu_va(u64s[2]));
                                            }
                                        }
                                    } else if ptype == 3 || ptype == 5 {
                                        let mut deps = Vec::new();
                                        for d in 0..5 {
                                            let off = 8 + d * 8;
                                            let dep = u64::from_le_bytes([
                                                b[off],
                                                b[off + 1],
                                                b[off + 2],
                                                b[off + 3],
                                                b[off + 4],
                                                b[off + 5],
                                                b[off + 6],
                                                b[off + 7],
                                            ]);
                                            if dep != 0 {
                                                deps.push(sig_val_str(dep));
                                            }
                                        }
                                        let _ = writeln!(
                                            diag,
                                            "    slot={slot} hdr=0x{hdr:04x}(ptype={ptype} bar={barrier} acq={acq} rel={rel}) Barrier deps=[{}] comp_sig={}",
                                            deps.join(", "),
                                            sig_val_str(comp_sig)
                                        );
                                    } else {
                                        let _ = writeln!(
                                            diag,
                                            "    slot={slot} hdr=0x{hdr:04x}(ptype={ptype} bar={barrier} acq={acq} rel={rel}) raw={:02x?} comp_sig={}",
                                            &b[..32],
                                            sig_val_str(comp_sig)
                                        );
                                    }
                                }
                            }
                        }
                    } else {
                        let _ = writeln!(diag, "  <queues lock unavailable>");
                    }
                    let _ = writeln!(
                        diag,
                        "  target_signal 0x{:x} found_as_comp_sig={:?}",
                        signal.0, found_target_slots
                    );
                    eprintln!("{diag}");
                    return Err(HalError::ExecutionError(format!(
                        "GPU watchdog timeout after {}ms waiting for signal 0x{:x} (observed {cur}, expected {expected})\n{diag}",
                        self.watchdog_ms, signal.0
                    )));
                }

                if let Some(ev_id) = kfd_event_id {
                    let rem = timeout.saturating_sub(elapsed);
                    let remaining_ms = (rem.as_nanos().div_ceil(1_000_000)) as u64;
                    let slice_ms = remaining_ms.clamp(1, 10) as u32;
                    let mut ev_data = KfdEventData {
                        event_id: ev_id,
                        ..KfdEventData::default()
                    };
                    let mut wait_args = KfdIoctlWaitEventsArgs {
                        events_ptr: (&mut ev_data as *mut KfdEventData) as u64,
                        num_events: 1,
                        wait_for_all: 1,
                        timeout: slice_ms,
                        wait_result: 0,
                    };
                    if load_val() == expected {
                        return Ok(());
                    }
                    let rc = unsafe {
                        ioctl(
                            self.kfd_fd,
                            c_ulong::from(AMDKFD_IOC_WAIT_EVENTS),
                            &mut wait_args as *mut KfdIoctlWaitEventsArgs as *mut c_void,
                        )
                    };
                    if load_val() == expected {
                        return Ok(());
                    }
                    if rc < 0 {
                        const EINTR: i32 = 4;
                        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
                        if errno != EINTR {
                            kfd_event_id = None;
                        }
                    }
                    continue;
                }

                fallback_spins += 1;
                if fallback_spins < 256 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
        }

        fn signal_timestamps_ns(&self, signal: SignalId) -> Result<Option<(u64, u64)>, HalError> {
            let guard = self.signals.read().expect("signals read lock");
            let s = guard
                .get(&signal.0)
                .ok_or(HalError::InvalidHandle("KFD signal"))?;
            let (val, start_ts, end_ts) = unsafe {
                let ptr = s.host_addr as *const HsaSignalStruct;
                let val = (*ptr).value.load(Ordering::Acquire);
                let start_ts = core::ptr::read_volatile(&(*ptr).start_ts);
                let end_ts = core::ptr::read_volatile(&(*ptr).end_ts);
                (val, start_ts, end_ts)
            };
            if val > 0 {
                return Ok(None);
            }
            if end_ts != 0 && end_ts >= start_ts {
                Ok(Some((
                    start_ts.saturating_mul(10),
                    end_ts.saturating_mul(10),
                )))
            } else {
                Ok(None)
            }
        }

        fn load_code_object(&self, device: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
            const SHF_ALLOC_FLAG: u64 = 0x2;

            self.check_device(device)?;
            let image = parse_hsaco(hsaco)
                .map_err(|e| HalError::InvalidCodeObject(format!("HSACO parse error: {e}")))?;

            let layout = compute_hsaco_load_layout(&image)?;
            let rodata_sec = image.sections.iter().find(|s| s.name == ".rodata");
            let text_sec = image.sections.iter().find(|s| s.name == ".text");
            let rodata_bytes = rodata_sec.map(|s| s.data.as_slice()).unwrap_or(&[]);
            let text_bytes = text_sec.map(|s| s.data.as_slice()).unwrap_or(&[]);

            let alloc = self.alloc_dgpu_vram_with_host_fallback(
                device,
                layout.total_size.saturating_add(PAGE_SIZE),
                PAGE_SIZE,
                true,
            )?;
            if alloc.host_addr == 0 {
                let _ = self.free_kfd_buffer(alloc.gpu_va);
                return Err(HalError::KfdError(
                    "failed to host-map code object memory".to_owned(),
                ));
            }

            let host_base = alloc.host_addr as *mut u8;
            unsafe {
                core::ptr::write_bytes(host_base, 0, alloc.map_len);
                if layout.preserve_vaddr {
                    for sec in &image.sections {
                        if sec.data.is_empty() || sec.addr < layout.vaddr_base {
                            continue;
                        }
                        if (sec.sh_flags & SHF_ALLOC_FLAG) != 0
                            || sec.name == ".text"
                            || sec.name == ".rodata"
                        {
                            let sec_off = (sec.addr - layout.vaddr_base) as usize;
                            if sec_off.saturating_add(sec.data.len()) <= layout.total_size {
                                core::ptr::copy_nonoverlapping(
                                    sec.data.as_ptr(),
                                    host_base.add(sec_off),
                                    sec.data.len(),
                                );
                            }
                        }
                    }
                } else {
                    if !rodata_bytes.is_empty() {
                        core::ptr::copy_nonoverlapping(
                            rodata_bytes.as_ptr(),
                            host_base.add(layout.rodata_alloc_offset),
                            rodata_bytes.len(),
                        );
                    }
                    core::ptr::copy_nonoverlapping(
                        text_bytes.as_ptr(),
                        host_base.add(layout.text_alloc_offset),
                        text_bytes.len(),
                    );
                }
            }

            let text_gpu_va = alloc.gpu_va + layout.text_alloc_offset as u64;
            let text_sh_addr = text_sec.map_or(0, |s| s.addr);
            let rodata_sh_addr = rodata_sec.map_or(0, |s| s.addr);
            let text_len_u64 = text_bytes.len() as u64;

            let resolved_syms = resolve_hsaco_kernel_symbols(
                hsaco,
                &image.kernels,
                rodata_sh_addr,
                rodata_bytes.len(),
                text_sh_addr,
                text_len_u64,
            );
            let mut patched_entries = Vec::with_capacity(image.kernels.len());

            for (idx, meta) in image.kernels.iter().enumerate() {
                let sym = resolved_syms[idx];
                let kd_off_in_rodata = sym.kd_offset_in_rodata;
                let kd_alloc_off = layout.rodata_alloc_offset + kd_off_in_rodata;
                let kd_gpu_va = alloc.gpu_va + kd_alloc_off as u64;

                if kd_off_in_rodata + 64 <= layout.rodata_capacity
                    && kd_alloc_off + 64 <= layout.total_size
                {
                    let mut kd_buf = [0u8; 64];
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            host_base.add(kd_alloc_off),
                            kd_buf.as_mut_ptr(),
                            64,
                        );
                    }
                    let orig_entry_off = i64::from_le_bytes([
                        kd_buf[16], kd_buf[17], kd_buf[18], kd_buf[19], kd_buf[20], kd_buf[21],
                        kd_buf[22], kd_buf[23],
                    ]);
                    let rel_in_text = sym.text_symbol_offset.unwrap_or_else(|| {
                        resolve_kernel_text_entry_offset(
                            rodata_sh_addr,
                            text_sh_addr,
                            text_len_u64,
                            kd_off_in_rodata,
                            orig_entry_off,
                        )
                    });
                    let entry_gpu_va = text_gpu_va + rel_in_text;
                    if let Err(e) =
                        patch_kernel_descriptor_entry_offset(&mut kd_buf, kd_gpu_va, entry_gpu_va)
                    {
                        let _ = self.free_kfd_buffer(alloc.gpu_va);
                        return Err(e);
                    }
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            kd_buf.as_ptr(),
                            host_base.add(kd_alloc_off),
                            64,
                        );
                    }
                }

                patched_entries.push((kd_gpu_va, meta.clone()));
            }

            publish_host_write(self.dev_rt[device].hdp.as_ref().filter(|_| alloc.is_vram));
            let mut kernel_ids = Vec::with_capacity(patched_entries.len());
            let mut kguard = self.kernels.write().expect("kernels write lock");
            for (kd_gpu_va, metadata) in patched_entries {
                let kid = self.next_handle();
                kguard.insert(
                    kid,
                    KfdKernelEntry {
                        kd_gpu_va,
                        metadata,
                    },
                );
                kernel_ids.push(kid);
            }
            drop(kguard);

            // Force posted PCIe BAR WC writes to .text/.rodata to land in HBM before dispatch.
            fence(Ordering::SeqCst);
            if layout.total_size > 0 {
                unsafe {
                    let _ = core::ptr::read_volatile(host_base as *const u8);
                    let _ = core::ptr::read_volatile(host_base.add(layout.total_size - 1) as *const u8);
                }
            }
            fence(Ordering::SeqCst);
            let obj_id = self.next_handle();
            self.code_objects
                .write()
                .expect("code_objects write lock")
                .insert(
                    obj_id,
                    KfdCodeObject {
                        gpu_va: alloc.gpu_va,
                        kernel_ids,
                    },
                );
            Ok(CodeObjectId(obj_id))
        }

        fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
            let co = self
                .code_objects
                .write()
                .expect("code_objects write lock")
                .remove(&obj.0)
                .ok_or(HalError::InvalidHandle("KFD code object"))?;
            let mut kguard = self.kernels.write().expect("kernels write lock");
            for kid in co.kernel_ids {
                kguard.remove(&kid);
            }
            drop(kguard);
            self.free_kfd_buffer(co.gpu_va)
        }

        fn get_kernel(
            &self,
            obj: CodeObjectId,
            name: &str,
        ) -> Result<(KernelHandle, KernelMetadata), HalError> {
            let co_kids = self
                .code_objects
                .read()
                .expect("code_objects read lock")
                .get(&obj.0)
                .map(|c| c.kernel_ids.clone())
                .ok_or(HalError::InvalidHandle("KFD code object"))?;

            let kguard = self.kernels.read().expect("kernels read lock");
            for kid in co_kids {
                if let Some(entry) = kguard.get(&kid) {
                    if entry.metadata.name == name {
                        return Ok((KernelHandle(entry.kd_gpu_va), entry.metadata.clone()));
                    }
                }
            }
            Err(HalError::KernelNotFound(name.to_owned()))
        }

        fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
            self.submit_aql_packets(queue, core::slice::from_ref(packet))
        }

        fn submit_aql_packets(&self, queue: QueueId, packets: &[[u8; 64]]) -> Result<(), HalError> {
            if packets.is_empty() {
                return Ok(());
            }
            let guard = self.queues.read().expect("queues read lock");
            let q = guard
                .get(&queue.0)
                .ok_or(HalError::InvalidHandle("KFD queue"))?;
            if q.ring_host == 0
                || q.wptr_host == 0
                || q.rptr_host == 0
                || q.doorbell_page_host == 0
            {
                return Err(HalError::KfdError(
                    "KFD queue pointers not mapped".to_owned(),
                ));
            }
            for pkt in packets {
                if let Err(err) = validate_aql_packet_scratch(pkt, q.scratch_per_lane_bytes) {
                    static WARNED_SCRATCH_BOUNDS: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !WARNED_SCRATCH_BOUNDS.swap(true, Ordering::Relaxed) {
                        eprintln!("[amda] {err}");
                    }
                    return Err(err);
                }
            }

            let mut w_guard = q.write_idx.lock().expect("queue wptr lock");
            let rptr_atom = unsafe { &*(q.rptr_host as *const AtomicU64) };
            let wptr_atom = unsafe { &*(q.wptr_host as *const AtomicU64) };
            let doorbell_ptr = (q.doorbell_page_host + q.doorbell_offset_in_page) as *mut u64;

            let mut offset = 0usize;
            while offset < packets.len() {
                let idx = *w_guard;
                let mut rptr = rptr_atom.load(Ordering::Acquire);
                if !aql_ring_has_space(idx, rptr, q.ring_cap) {
                    let start = Instant::now();
                    let timeout = Duration::from_millis(self.watchdog_ms);
                    let mut spins = 0u32;
                    loop {
                        rptr = rptr_atom.load(Ordering::Acquire);
                        if aql_ring_has_space(idx, rptr, q.ring_cap) {
                            break;
                        }
                        if start.elapsed() >= timeout {
                            return Err(HalError::ExecutionError(format!(
                                "AQL queue {} full after {}ms timeout (write_idx={idx}, read_idx={rptr}, cap={})",
                                q.kfd_queue_id, self.watchdog_ms, q.ring_cap
                            )));
                        }
                        spins += 1;
                        if spins < 256 {
                            core::hint::spin_loop();
                        } else if spins < 1024 {
                            std::thread::yield_now();
                        } else {
                            std::thread::sleep(Duration::from_micros(50));
                        }
                    }
                }

                let used = usize::try_from(idx.wrapping_sub(rptr)).unwrap_or(q.ring_cap);
                let avail = q.ring_cap.saturating_sub(used).max(1);
                let batch_len = (packets.len() - offset).min(avail);
                unsafe {
                    for i in 0..batch_len {
                        let pkt = &packets[offset + i];
                        let slot_idx = ((idx + i as u64) as usize) & (q.ring_cap - 1);
                        let slot_ptr = (q.ring_host as *mut u8).add(slot_idx * 64);
                        let hdr_atom = &*(slot_ptr as *const AtomicU16);
                        hdr_atom.store(1u16.to_le(), Ordering::Release);
                        core::ptr::copy_nonoverlapping(pkt[2..64].as_ptr(), slot_ptr.add(2), 62);
                        let header = u16::from_le_bytes([pkt[0], pkt[1]]);
                        hdr_atom.store(header, Ordering::Release);
                    }
                    let new_idx = idx + batch_len as u64;
                    wptr_atom.store(new_idx, Ordering::Release);
                    fence(Ordering::SeqCst);
                    // Ring the 64-bit KFD doorbell once with the dispatch_id of the final packet in this batch.
                    core::ptr::write_volatile(doorbell_ptr, new_idx - 1);
                    *w_guard = new_idx;
                }
                offset += batch_len;
            }
            Ok(())
        }

        fn can_access_peer(&self, device: usize, peer_device: usize) -> Result<bool, HalError> {
            self.check_device(device)?;
            self.check_device(peer_device)?;
            if device == peer_device {
                return Ok(false);
            }
            if self
                .interconnects
                .iter()
                .any(|&(f, t, _, direct)| direct && f == device && t == peer_device)
            {
                return Ok(true);
            }
            Ok(self.shared_va_alloc.is_some())
        }

        fn enable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), HalError> {
            let accessor_rt = self.check_device(device)?;
            self.check_device(peer_device)?;
            if device == peer_device {
                return Err(HalError::InvalidHandle("self peer device"));
            }
            {
                let mut peers = self.peer_enabled.write().expect("peer_enabled write lock");
                if !peers.insert((device, peer_device)) {
                    return Err(HalError::PeerAccessAlreadyEnabled);
                }
            }
            if self.shared_va_alloc.is_some() {
                let mut allocs = self.allocations.write().expect("allocations write lock");
                for rec in allocs.values_mut() {
                    if rec.device == peer_device && !rec.mapped_gpu_ids.contains(&accessor_rt.gpu_id)
                    {
                        let mut gids = [accessor_rt.gpu_id];
                        let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                            handle: rec.kfd_handle,
                            device_ids_array_ptr: gids.as_mut_ptr() as u64,
                            n_devices: 1,
                            n_success: 0,
                        };
                        let rc = unsafe {
                            ioctl(
                                self.kfd_fd,
                                c_ulong::from(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
                                &mut map_args as *mut KfdIoctlMapMemoryToGpuArgs as *mut c_void,
                            )
                        };
                        if rc == 0 && map_args.n_success >= 1 {
                            rec.mapped_gpu_ids.push(accessor_rt.gpu_id);
                        }
                    }
                }
            }
            Ok(())
        }

        fn disable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), HalError> {
            self.check_device(device)?;
            self.check_device(peer_device)?;
            let mut peers = self.peer_enabled.write().expect("peer_enabled write lock");
            if !peers.remove(&(device, peer_device)) {
                return Err(HalError::PeerAccessNotEnabled);
            }
            Ok(())
        }

        fn copy_peer(
            &self,
            dst_device: usize,
            dst: u64,
            src_device: usize,
            src: u64,
            len: usize,
        ) -> Result<(), HalError> {
            let dst_rt = self.check_device(dst_device)?;
            self.check_device(src_device)?;
            if len == 0 || (dst_device == src_device && dst == src) {
                return Ok(());
            }
            if dst_device == src_device {
                return self.copy_dtod(dst_device, dst, src, len);
            }
            if self.shared_va_alloc.is_some() {
                let dst_gpu_id = dst_rt.gpu_id;
                {
                    let mut allocs = self.allocations.write().expect("allocations write lock");
                    if let Some((&base, rec)) = allocs.range_mut(..=src).next_back() {
                        let valid_bounds = (src - base)
                            .checked_add(len as u64)
                            .is_some_and(|end| end <= rec.map_len as u64);
                        if valid_bounds && !rec.mapped_gpu_ids.contains(&dst_gpu_id) {
                            let mut gids = [dst_gpu_id];
                            let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                                handle: rec.kfd_handle,
                                device_ids_array_ptr: gids.as_mut_ptr() as u64,
                                n_devices: 1,
                                n_success: 0,
                            };
                            let rc = unsafe {
                                ioctl(
                                    self.kfd_fd,
                                    c_ulong::from(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
                                    &mut map_args as *mut KfdIoctlMapMemoryToGpuArgs as *mut c_void,
                                )
                            };
                            if rc == 0 && map_args.n_success >= 1 {
                                rec.mapped_gpu_ids.push(dst_gpu_id);
                            }
                        }
                    }
                }
                if let (Ok(src_info), Ok(dst_info)) = (
                    self.resolve_gpu_slice(src, len, dst_gpu_id),
                    self.resolve_gpu_slice(dst, len, dst_gpu_id),
                ) {
                    if src_info.mapped_on_gpu && dst_info.mapped_on_gpu {
                        if let Some(sdma_q) = self.ensure_sdma_queue(dst_device) {
                            return self.sdma_copy_sync(&sdma_q, dst, src, len, false);
                        }
                    }
                }
            }
            let mut staging = vec![0u8; len];
            self.copy_dtoh(src_device, &mut staging, src)?;
            self.copy_htod(dst_device, dst, &staging)
        }

        fn peer_interconnect_summary(&self) -> Vec<(usize, usize, &'static str, u32)> {
            self.interconnects
                .iter()
                .map(|&(f, t, link, _)| {
                    (f, t, link.kind_str(), link.max_bandwidth_mbps / 1000)
                })
                .collect()
        }

        fn export_dmabuf(&self, device: usize, ptr: u64) -> Result<ExportedDmabuf, HalError> {
            self.check_device(device)?;
            let allocs = self.allocations.read().expect("allocations read lock");
            let (&base_va, rec) = allocs
                .range(..=ptr)
                .next_back()
                .ok_or(HalError::InvalidHandle("KFD allocation for DMA-BUF export"))?;
            let off = (ptr - base_va) as usize;
            if off >= rec.map_len {
                return Err(HalError::InvalidHandle(
                    "pointer outside KFD allocation bounds",
                ));
            }
            let mut args = KfdIoctlExportDmabufArgs {
                handle: rec.kfd_handle,
                flags: (O_RDWR | O_CLOEXEC) as u32,
                dmabuf_fd: 0,
            };
            let rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_EXPORT_DMABUF),
                    &mut args as *mut KfdIoctlExportDmabufArgs as *mut c_void,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_EXPORT_DMABUF failed ({err})"
                )));
            }
            Ok(ExportedDmabuf {
                dmabuf_fd: args.dmabuf_fd as i32,
                base_va,
                bo_size: rec.map_len,
                offset: off,
            })
        }

        fn import_dmabuf(
            &self,
            device: usize,
            dmabuf_fd: i32,
            bo_size: usize,
            align: usize,
        ) -> Result<u64, HalError> {
            let rt = self.check_device(device)?;
            if dmabuf_fd < 0 || bo_size == 0 {
                return Err(HalError::InvalidHandle("invalid DMA-BUF fd or size"));
            }
            let map_len = bo_size.max(PAGE_SIZE).div_ceil(PAGE_SIZE) * PAGE_SIZE;
            let gpu_va =
                self.reserve_host_gpu_va(device, map_len, align.max(PAGE_SIZE), false)?;

            let mut import_args = KfdIoctlImportDmabufArgs {
                va_addr: gpu_va,
                handle: 0,
                gpu_id: rt.gpu_id,
                dmabuf_fd: dmabuf_fd as u32,
            };
            let rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_IMPORT_DMABUF),
                    &mut import_args as *mut KfdIoctlImportDmabufArgs as *mut c_void,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                unsafe { munmap(gpu_va as *mut c_void, map_len) };
                self.free_gpu_va(device, gpu_va, map_len);
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_IMPORT_DMABUF failed ({err})"
                )));
            }

            let mut target_gpu_ids = vec![rt.gpu_id];
            if self.shared_va_alloc.is_some() {
                let peers = self.peer_enabled.read().expect("peer_enabled read lock");
                for (accessor_dev, owner_dev) in peers.iter().copied() {
                    if owner_dev == device {
                        let peer_gid = self.dev_rt[accessor_dev].gpu_id;
                        if !target_gpu_ids.contains(&peer_gid) {
                            target_gpu_ids.push(peer_gid);
                        }
                    }
                }
            }
            let mut map_args = KfdIoctlMapMemoryToGpuArgs {
                handle: import_args.handle,
                device_ids_array_ptr: target_gpu_ids.as_mut_ptr() as u64,
                n_devices: target_gpu_ids.len() as u32,
                n_success: 0,
            };
            let map_rc = unsafe {
                ioctl(
                    self.kfd_fd,
                    c_ulong::from(AMDKFD_IOC_MAP_MEMORY_TO_GPU),
                    &mut map_args as *mut KfdIoctlMapMemoryToGpuArgs as *mut c_void,
                )
            };
            if map_rc < 0 || map_args.n_success == 0 {
                let err = std::io::Error::last_os_error();
                let free_args = KfdIoctlFreeMemoryOfGpuArgs {
                    handle: import_args.handle,
                };
                unsafe {
                    ioctl(
                        self.kfd_fd,
                        c_ulong::from(AMDKFD_IOC_FREE_MEMORY_OF_GPU),
                        &free_args as *const KfdIoctlFreeMemoryOfGpuArgs as *mut c_void,
                    );
                    munmap(gpu_va as *mut c_void, map_len);
                }
                self.free_gpu_va(device, gpu_va, map_len);
                return Err(HalError::KfdError(format!(
                    "AMDKFD_IOC_MAP_MEMORY_TO_GPU for imported DMA-BUF failed ({err})"
                )));
            }
            target_gpu_ids.truncate(map_args.n_success as usize);

            self.allocations.write().expect("allocations lock").insert(
                gpu_va,
                KfdAllocation {
                    is_vram: false,
                    device,
                    gpu_va,
                    map_len,
                    va_reserve_len: map_len,
                    kfd_handle: import_args.handle,
                    host_addr: 0,
                    has_gpuvm_reservation: true,
                    owns_va_alloc: true,
                    mapped_gpu_ids: target_gpu_ids,
                    in_va_reservation: false,
                },
            );
            Ok(gpu_va)
        }
    }

    static PROCESS_KFD_BACKEND: OnceLock<Mutex<Option<std::sync::Arc<KfdBackend>>>> =
        OnceLock::new();

    /// Process-wide shared `/dev/kfd` handle (`Arc<KfdBackend>`).
    ///
    /// Linux `amdkfd` binds a single `kfd_process` + DRM GPUVM (`AMDKFD_IOC_ACQUIRE_VM`) per OS
    /// process and tears down the entire process VM when `kfd_fd` is closed (`kfd_release`), so
    /// multiple `Runtime` instances in one process must share the underlying `KfdBackend`.
    #[derive(Clone)]
    pub struct SharedKfdBackend(std::sync::Arc<KfdBackend>);

    impl SharedKfdBackend {
        pub fn acquire_process_singleton() -> Result<Self, HalError> {
            let cell = PROCESS_KFD_BACKEND.get_or_init(|| Mutex::new(None));
            let mut guard = cell.lock().expect("PROCESS_KFD_BACKEND lock");
            if let Some(existing) = guard.as_ref() {
                return Ok(Self(std::sync::Arc::clone(existing)));
            }
            let opened = std::sync::Arc::new(KfdBackend::open_system()?);
            *guard = Some(std::sync::Arc::clone(&opened));
            Ok(Self(opened))
        }
    }

    impl DeviceBackend for SharedKfdBackend {
        fn devices(&self) -> &[DeviceInfo] {
            self.0.devices()
        }

        fn alloc_coherent_host_staging(
            &self,
            device: usize,
            size: usize,
        ) -> Result<Option<(u64, *mut u8)>, HalError> {
            self.0.alloc_coherent_host_staging(device, size)
        }

        fn alloc_vram(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
            self.0.alloc_vram(device, size, align)
        }

        fn alloc_coherent_vram(
            &self,
            device: usize,
            size: usize,
            align: usize,
            map_all_gpus: bool,
        ) -> Result<u64, HalError> {
            self.0.alloc_coherent_vram(device, size, align, map_all_gpus)
        }

        fn ensure_peer_mapped(&self, device: usize, ptr: u64, len: usize) -> Result<bool, HalError> {
            self.0.ensure_peer_mapped(device, ptr, len)
        }

        fn is_hardware_backend(&self) -> bool {
            self.0.is_hardware_backend()
        }

        fn free_vram(&self, device: usize, ptr: u64) -> Result<(), HalError> {
            self.0.free_vram(device, ptr)
        }

        fn reserve_va(&self, device: usize, size: usize, align: usize) -> Result<u64, HalError> {
            self.0.reserve_va(device, size, align)
        }

        fn release_va(&self, device: usize, va: u64, size: usize) -> Result<(), HalError> {
            self.0.release_va(device, va, size)
        }

        fn alloc_vram_at(&self, device: usize, va: u64, size: usize) -> Result<(), HalError> {
            self.0.alloc_vram_at(device, va, size)
        }

        fn register_userptr(
            &self,
            device: usize,
            host_ptr: *mut u8,
            size: usize,
        ) -> Result<u64, HalError> {
            self.0.register_userptr(device, host_ptr, size)
        }

        fn unregister_userptr(&self, device: usize, gpu_ptr: u64) -> Result<(), HalError> {
            self.0.unregister_userptr(device, gpu_ptr)
        }

        fn vram_host_ptr(&self, device: usize, gpu_ptr: u64, size: usize) -> Option<*mut u8> {
            self.0.vram_host_ptr(device, gpu_ptr, size)
        }

        fn copy_htod(&self, device: usize, dst: u64, src: &[u8]) -> Result<(), HalError> {
            self.0.copy_htod(device, dst, src)
        }

        fn copy_dtoh(&self, device: usize, dst: &mut [u8], src: u64) -> Result<(), HalError> {
            self.0.copy_dtoh(device, dst, src)
        }

        fn copy_dtod(&self, device: usize, dst: u64, src: u64, len: usize) -> Result<(), HalError> {
            self.0.copy_dtod(device, dst, src, len)
        }

        fn submit_dma_copy(
            &self,
            device: usize,
            dst: u64,
            src: u64,
            len: usize,
            wait_signal: Option<SignalId>,
            completion_signal: SignalId,
        ) -> Result<(), HalError> {
            self.0
                .submit_dma_copy(device, dst, src, len, wait_signal, completion_signal)
        }

        fn create_queue(&self, device: usize, ring_size: usize) -> Result<QueueId, HalError> {
            self.0.create_queue(device, ring_size)
        }

        fn destroy_queue(&self, queue: QueueId) -> Result<(), HalError> {
            self.0.destroy_queue(queue)
        }

        fn create_signal(&self, initial_value: i64) -> Result<SignalId, HalError> {
            self.0.create_signal(initial_value)
        }

        fn destroy_signal(&self, signal: SignalId) -> Result<(), HalError> {
            self.0.destroy_signal(signal)
        }

        fn signal_store(&self, signal: SignalId, value: i64) -> Result<(), HalError> {
            self.0.signal_store(signal, value)
        }

        fn signal_load(&self, signal: SignalId) -> Result<i64, HalError> {
            self.0.signal_load(signal)
        }

        fn signal_wait(&self, signal: SignalId, expected: i64) -> Result<(), HalError> {
            self.0.signal_wait(signal, expected)
        }

        fn signal_timestamps_ns(&self, signal: SignalId) -> Result<Option<(u64, u64)>, HalError> {
            self.0.signal_timestamps_ns(signal)
        }

        fn load_code_object(&self, device: usize, hsaco: &[u8]) -> Result<CodeObjectId, HalError> {
            self.0.load_code_object(device, hsaco)
        }

        fn unload_code_object(&self, obj: CodeObjectId) -> Result<(), HalError> {
            self.0.unload_code_object(obj)
        }

        fn get_kernel(
            &self,
            obj: CodeObjectId,
            name: &str,
        ) -> Result<(KernelHandle, KernelMetadata), HalError> {
            self.0.get_kernel(obj, name)
        }

        fn submit_aql_packet(&self, queue: QueueId, packet: &[u8; 64]) -> Result<(), HalError> {
            self.0.submit_aql_packet(queue, packet)
        }

        fn submit_aql_packets(&self, queue: QueueId, packets: &[[u8; 64]]) -> Result<(), HalError> {
            self.0.submit_aql_packets(queue, packets)
        }

        fn can_access_peer(&self, device: usize, peer_device: usize) -> Result<bool, HalError> {
            self.0.can_access_peer(device, peer_device)
        }

        fn enable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), HalError> {
            self.0.enable_peer_access(device, peer_device)
        }

        fn disable_peer_access(&self, device: usize, peer_device: usize) -> Result<(), HalError> {
            self.0.disable_peer_access(device, peer_device)
        }

        fn copy_peer(
            &self,
            dst_device: usize,
            dst: u64,
            src_device: usize,
            src: u64,
            len: usize,
        ) -> Result<(), HalError> {
            self.0.copy_peer(dst_device, dst, src_device, src, len)
        }

        fn peer_interconnect_summary(&self) -> Vec<(usize, usize, &'static str, u32)> {
            self.0.peer_interconnect_summary()
        }

        fn export_dmabuf(&self, device: usize, ptr: u64) -> Result<ExportedDmabuf, HalError> {
            self.0.export_dmabuf(device, ptr)
        }

        fn import_dmabuf(
            &self,
            device: usize,
            dmabuf_fd: i32,
            bo_size: usize,
            align: usize,
        ) -> Result<u64, HalError> {
            self.0.import_dmabuf(device, dmabuf_fd, bo_size, align)
        }

        fn close_imported_dmabuf(&self, device: usize, base_va: u64) -> Result<(), HalError> {
            self.0.close_imported_dmabuf(device, base_va)
        }
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn filter_visible_devices(
    mut discovered: Vec<(KfdNodeProps, DeviceInfo)>,
) -> (Vec<(KfdNodeProps, DeviceInfo)>, HashMap<usize, usize>) {
    let Ok(spec) = std::env::var("CUDA_VISIBLE_DEVICES") else {
        let id_map = (0..discovered.len()).map(|i| (i, i)).collect();
        return (discovered, id_map);
    };
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed == "-1" {
        return (Vec::new(), HashMap::new());
    }
    let total = discovered.len();
    let mut slots: Vec<Option<(KfdNodeProps, DeviceInfo)>> = discovered.drain(..).map(Some).collect();
    let mut out = Vec::new();
    let mut orig_to_new = HashMap::new();
    for tok in trimmed.split(',') {
        let t = tok.trim();
        if t.is_empty() || t == "-1" {
            break;
        }
        let Ok(orig_idx) = t.parse::<usize>() else {
            break;
        };
        if orig_idx >= total || orig_to_new.contains_key(&orig_idx) {
            continue;
        }
        if let Some((props, mut info)) = slots[orig_idx].take() {
            let new_idx = out.len();
            info.index = new_idx;
            orig_to_new.insert(orig_idx, new_idx);
            out.push((props, info));
        }
    }
    (out, orig_to_new)
}

/// Probes `/sys/class/kfd/kfd/topology/nodes` and returns `(KfdNodeProps, DeviceInfo)` pairs
/// in deterministic numeric node order without opening `/dev/kfd` or acquiring a DRM VM.
pub fn discover_kfd_topology_nodes() -> Result<Vec<(KfdNodeProps, DeviceInfo)>, HalError> {
    let topo_root = std::path::Path::new("/sys/class/kfd/kfd/topology/nodes");
    let entries = std::fs::read_dir(topo_root).map_err(|e| {
        HalError::KfdError(format!(
            "failed to read /sys/class/kfd/kfd/topology/nodes ({e})"
        ))
    })?;
    let mut sorted_paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    sorted_paths.sort_by(|a, b| {
        let key_a = a
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(u32::MAX);
        let key_b = b
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(u32::MAX);
        key_a.cmp(&key_b).then_with(|| a.cmp(b))
    });

    let mut out = Vec::new();
    for node_path in sorted_paths {
        let prop_path = node_path.join("properties");
        if let Ok(text) = std::fs::read_to_string(&prop_path) {
            if let Some(mut props) = parse_kfd_topology_properties(&text) {
                if props.gpu_id == 0 {
                    if let Ok(gid_text) = std::fs::read_to_string(node_path.join("gpu_id")) {
                        if let Ok(gid) = gid_text.trim().parse::<u32>() {
                            props.gpu_id = gid;
                        }
                    }
                }
                if props.gpu_id == 0 {
                    continue;
                }
                let mut banked_vram = 0u64;
                let mut banked_sys = 0u64;
                if let Ok(banks) = std::fs::read_dir(node_path.join("mem_banks")) {
                    for bank in banks.flatten() {
                        let bprop = bank.path().join("properties");
                        if let Ok(btext) = std::fs::read_to_string(&bprop) {
                            let (vr, sy) = parse_kfd_mem_bank_sizes(&btext);
                            banked_vram = banked_vram.saturating_add(vr);
                            banked_sys = banked_sys.saturating_add(sy);
                        }
                    }
                }
                if props.vram_bytes == 0 && banked_vram > 0 {
                    props.vram_bytes = banked_vram;
                }
                if props.drm_render_minor >= 128 {
                    let gtt_path = format!(
                        "/sys/class/drm/renderD{}/device/mem_info_gtt_total",
                        props.drm_render_minor
                    );
                    if let Ok(gtt_str) = std::fs::read_to_string(gtt_path) {
                        if let Ok(gtt_bytes) = gtt_str.trim().parse::<u64>() {
                            banked_sys = banked_sys.max(gtt_bytes);
                        }
                    }
                }
                props.unified_mem_bytes = banked_sys;
                if props.drm_render_minor >= 128 && props.name.starts_with("AMD GPU (") {
                    let prod_path = format!(
                        "/sys/class/drm/renderD{}/device/product_name",
                        props.drm_render_minor
                    );
                    if let Ok(prod) = std::fs::read_to_string(prod_path) {
                        let trimmed = prod.trim();
                        if !trimmed.is_empty() {
                            props.name = trimmed.to_owned();
                        }
                    }
                }
                if let Ok(info) = device_info_from_kfd(out.len(), &props) {
                    out.push((props, info));
                }
            }
        }
    }

    if out.is_empty() {
        return Err(HalError::KfdError(
            "no AMD GPU nodes found in /sys/class/kfd/kfd/topology/nodes".to_owned(),
        ));
    }
    Ok(out)
}

/// Discovers KFD GPU [`DeviceInfo`] entries purely via sysfs (without opening `/dev/kfd` or
/// binding a single-owner process DRM VM via `AMDKFD_IOC_ACQUIRE_VM`).
pub fn discover_kfd_topology_devices() -> Result<Vec<DeviceInfo>, HalError> {
    if !cfg!(target_os = "linux") {
        return Err(HalError::UnsupportedOnOs(
            "/sys/class/kfd is only available on Linux hosts",
        ));
    }
    Ok(discover_kfd_topology_nodes()?
        .into_iter()
        .map(|(_, info)| info)
        .collect())
}

/// Attempts to open the native Linux `/dev/kfd` backend. Returns [`HalError::UnsupportedOnOs`] on non-Linux hosts.
pub fn try_open_kfd_backend() -> Result<Box<dyn crate::backend::DeviceBackend>, HalError> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux::SharedKfdBackend::acquire_process_singleton()?))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(HalError::UnsupportedOnOs(
            "/dev/kfd is only available on Linux hosts",
        ))
    }
}

const _: () = assert!(size_of::<KfdIoctlCreateQueueArgs>() == 96);

#[cfg(test)]
mod topology_tests {
    use super::*;

    #[test]
    fn direct_and_indirect_peer_routes_are_directed_and_unique() {
        let root = std::env::temp_dir().join(format!("amda-kfd-links-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let write = |rel: &str, props: &str| {
            let path = root.join(rel);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("properties"), props).unwrap();
        };
        write("0", "simd_count 0");
        for node in ["2", "10", "11"] {
            write(node, "gpu_id 1\nsimd_count 128\ngfx_target_version 120001");
        }
        write("2/io_links/0", "type 11\nnode_from 2\nnode_to 10\nmax_bandwidth 448000");
        write("2/io_links/1", "type 2\nnode_from 2\nnode_to 0");
        write("2/p2p_links/0", "type 2\nnode_from 2\nnode_to 10");
        write("10/p2p_links/1", "type 2\nnode_from 10\nnode_to 2");
        write("10/p2p_links/2", "type 2\nnode_from 10\nnode_to 11");
        write("10/p2p_links/3", "type 2\nnode_from 10\nnode_to 10");
        write("10/p2p_links/4", "incomplete");
        let links = discover_gpu_links_at(&root);
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(links.len(), 3);
        let (from, to, link, direct) = links[0];
        assert_eq!((from, to, link.kind_str(), direct), (0, 1, "xGMI", true));
        assert_eq!(link.max_bandwidth_mbps, 448000);
        for (i, dest) in [(1, 0), (2, 2)] {
            let (from, to, link, direct) = links[i];
            assert_eq!((from, to, link.kind_str(), direct), (1, dest, "PCIe", false));
            assert_eq!(link.max_bandwidth_mbps, 0);
        }
    }

    #[test]
    fn cdna_keeps_vram_when_hdp_mmio_remap_is_unavailable() {
        assert!(!fallback_to_gtt_without_hdp(IsaTarget::Gfx942, false));
        assert!(!fallback_to_gtt_without_hdp(IsaTarget::Gfx950, false));
        assert!(!fallback_to_gtt_without_hdp(IsaTarget::Gfx942, true));
        assert!(fallback_to_gtt_without_hdp(IsaTarget::Gfx1030, false));
        assert!(fallback_to_gtt_without_hdp(IsaTarget::Gfx1100, false));
        assert!(fallback_to_gtt_without_hdp(IsaTarget::Gfx1201, false));
        assert!(!fallback_to_gtt_without_hdp(IsaTarget::Gfx1030, true));
    }
}
