//! Asynchronous eager kernel dispatch support: a pre-allocated GPU kernarg ring and the
//! internal vectorized device-to-device copy kernel.
//!
//! Eager `cuLaunchKernel` calls used to block on a per-launch completion signal and allocate,
//! upload, and free a kernarg buffer for every dispatch. The ring below hands out kernarg space
//! from a single allocation (local VRAM on CDNA, uncached host memory on RDNA), so launches can
//! be submitted with
//! `completion_signal = 0` (valid per HSA System Architecture spec: a null signal means no
//! completion notification) and left in flight; the queue is then tracked in the context's
//! `dirty_queues` set and synchronized lazily before any host-visible operation.
//!
//! Reuse safety: the ring is split into [`KERNARG_RING_SEGMENTS`] segments. When allocation
//! moves past a segment, a barrier-AND packet carrying a fresh completion signal is enqueued on
//! every queue that dispatched from that segment. Before a segment is handed out again on the
//! next lap, those fence signals are awaited, guaranteeing the GPU has consumed every kernarg
//! block that previously lived there. With 8 segments the fences are almost always complete
//! long before they are checked, so the steady state never stalls the host.

use crate::error::RuntimeError;
use crate::stream::{acquire_pooled_signal, release_pooled_signal};
use amda_hal::{
    encode_aql_header, AqlPacketType, BarrierAndPacket, DeviceBackend, FenceScope, QueueId,
    SignalId,
};
use std::sync::Mutex;

/// Total bytes reserved per context for asynchronous kernarg blocks.
pub(crate) const KERNARG_RING_BYTES: usize = 4 << 20;
/// Number of independently fenced segments in the kernarg ring.
pub(crate) const KERNARG_RING_SEGMENTS: usize = 8;
/// Alignment of each kernarg block (HSA requires 16 bytes; 64 keeps blocks cache-line aligned).
pub(crate) const KERNARG_ALIGN: usize = 64;

/// Minimum size for routing device-to-device copies through the vectorized compute kernel.
pub(crate) const COMPUTE_DTOD_MIN_BYTES: usize = 1 << 20;
/// Threads per workgroup used by the internal copy kernel.
pub(crate) const DTOD_BLOCK_THREADS: u32 = 256;
/// Upper bound on workgroups launched by the copy kernel (grid-stride loop covers the rest).
pub(crate) const DTOD_MAX_BLOCKS: u64 = 4096;

/// Name of the internal grid-stride 128-bit copy kernel.
pub(crate) const DTOD_KERNEL_NAME: &str = "amda_dtod_v4_u32";
/// Name of the internal grid-stride 32-bit copy kernel (used for 4B-aligned graph copies).
pub(crate) const DTOD_U32_KERNEL_NAME: &str = "amda_dtod_u32";
/// Name of the internal grid-stride 32-bit fill kernel (used for graph MemsetD32 and 4B-aligned MemsetD8).
pub(crate) const MEMSET_D32_KERNEL_NAME: &str = "amda_memset_d32";

/// Computes the workgroup count for `amda_memset_d32`.
///
/// When `dst` is 16-byte aligned, each thread writes 4 words (`st.global.v4.u32`) in the main
/// loop; when only 4-byte aligned, the kernel falls back to 1 word per thread.
pub(crate) fn memset_d32_blocks(dst: u64, n_words: u64) -> u32 {
    let work_items = if dst.is_multiple_of(16) {
        n_words.div_ceil(4)
    } else {
        n_words
    };
    work_items
        .div_ceil(u64::from(DTOD_BLOCK_THREADS))
        .clamp(1, DTOD_MAX_BLOCKS) as u32
}

/// Internal PTX module implementing grid-stride device copy and memset kernels.
///
/// All three kernels stay within Tier 0's zero-LLVM AMDGPU ISA fast path so internal module load
/// completes in ~100 µs with no external compiler process.
pub(crate) const DTOD_KERNEL_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry amda_dtod_v4_u32(
    .param .u64 dst_ptr,
    .param .u64 src_ptr,
    .param .u64 n_vec
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<12>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [src_ptr];
    ld.param.u64 %rd3, [n_vec];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;

$L_COPY:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra $L_DONE;
    shl.b64 %rd7, %rd4, 4;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd1, %rd7;
    ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd8];
    st.global.v4.u32 [%rd9], {%r5, %r6, %r7, %r8};
    add.u64 %rd4, %rd4, %rd6;
    bra $L_COPY;

$L_DONE:
    ret;
}

.visible .entry amda_dtod_u32(
    .param .u64 dst_ptr,
    .param .u64 src_ptr,
    .param .u64 n_words
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u64 %rd2, [src_ptr];
    ld.param.u64 %rd3, [n_words];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;

$L_COPY_W:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra $L_DONE_W;
    shl.b64 %rd7, %rd4, 2;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd1, %rd7;
    ld.global.u32 %r5, [%rd8];
    st.global.u32 [%rd9], %r5;
    add.u64 %rd4, %rd4, %rd6;
    bra $L_COPY_W;

$L_DONE_W:
    ret;
}

.visible .entry amda_memset_d32(
    .param .u64 dst_ptr,
    .param .u32 fill_val,
    .param .u64 n_words
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [dst_ptr];
    ld.param.u32 %r5, [fill_val];
    ld.param.u64 %rd3, [n_words];
    cvta.to.global.u64 %rd1, %rd1;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;

    ld.param.u32 %r6, [dst_ptr];
    and.b32 %r6, %r6, 15;
    setp.ne.u32 %p1, %r6, 0;
    @%p1 bra $L_FILL_SCALAR;
    ld.param.u32 %r7, [n_words+4];
    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra $L_FILL_SCALAR;

    ld.param.u32 %r8, [n_words];
    shr.u32 %r9, %r8, 2;
    cvt.u64.u32 %rd2, %r9;
    mov.u64 %rd9, %rd4;

$L_FILL_V4:
    setp.ge.u64 %p1, %rd9, %rd2;
    @%p1 bra $L_FILL_TAIL;
    shl.b64 %rd7, %rd9, 4;
    add.u64 %rd8, %rd1, %rd7;
    st.global.v4.u32 [%rd8], {%r5, %r5, %r5, %r5};
    add.u64 %rd9, %rd9, %rd6;
    bra $L_FILL_V4;

$L_FILL_TAIL:
    and.b32 %r10, %r8, 3;
    setp.eq.u32 %p1, %r10, 0;
    @%p1 bra $L_DONE_F;
    cvt.u64.u32 %rd2, %r10;
    setp.ge.u64 %p1, %rd4, %rd2;
    @%p1 bra $L_DONE_F;
    shl.b32 %r11, %r9, 2;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd7, %rd7, %rd4;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd1, %rd7;
    st.global.u32 [%rd8], %r5;
    bra $L_DONE_F;

$L_FILL_SCALAR:
    setp.ge.u64 %p1, %rd4, %rd3;
    @%p1 bra $L_DONE_F;
    shl.b64 %rd7, %rd4, 2;
    add.u64 %rd8, %rd1, %rd7;
    st.global.u32 [%rd8], %r5;
    add.u64 %rd4, %rd4, %rd6;
    bra $L_FILL_SCALAR;

$L_DONE_F:
    ret;
}
"#;

/// Returns `true` unless `AMDA_SYNC_LAUNCH=1` forces the legacy blocking launch path.
pub(crate) fn async_launch_enabled() -> bool {
    std::env::var("AMDA_SYNC_LAUNCH").as_deref() != Ok("1")
}

/// Minimum byte count for the compute DtoD path (`AMDA_COMPUTE_DTOD_MIN` overrides).
pub(crate) fn compute_dtod_min_bytes() -> usize {
    std::env::var("AMDA_COMPUTE_DTOD_MIN")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(COMPUTE_DTOD_MIN_BYTES)
}

/// Returns `true` when the async kernarg ring should be placed in uncached host memory.
///
/// On RDNA (confirmed on `gfx1201`, #34), the GPU L2 can keep stale lines of VRAM kernarg blocks
/// rewritten over the BAR under `FenceScope::Agent`. On CDNA (`gfx908`–`gfx950`), uncached host
/// kernarg fetches add ~9 µs/call (measured as −8% on MI355X FA2: `302.6` → `277.5 TF/s`), so CDNA
/// keeps the ring in local VRAM unless `AMDA_ASYNC_KERNARG_HOST=1` is set.
pub(crate) fn kernarg_ring_prefers_host(isa: Option<amda_elf::IsaTarget>) -> bool {
    match std::env::var("AMDA_ASYNC_KERNARG_HOST").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => !isa.is_some_and(amda_elf::IsaTarget::is_cdna),
    }
}

/// Allocates the kernarg ring in uncached host memory on RDNA (like the ROCr kernarg pool,
/// avoiding stale L2 lines from #34) or local VRAM on CDNA (avoiding the ~9 µs/call host-fetch
/// penalty on MI355X). Falls back to VRAM when the backend has no host staging memory.
pub(crate) fn alloc_kernarg_ring(
    backend: &dyn DeviceBackend,
    device: usize,
) -> Result<u64, RuntimeError> {
    let isa = backend.devices().get(device).map(|d| d.isa);
    if kernarg_ring_prefers_host(isa) {
        if let Some((gpu_va, _)) = backend.alloc_coherent_host_staging(device, KERNARG_RING_BYTES)?
        {
            return Ok(gpu_va);
        }
    }
    Ok(backend.alloc_vram(device, KERNARG_RING_BYTES, 4096)?)
}

/// Rounds `len` up to a whole number of kernarg blocks (minimum one block).
pub(crate) const fn kernarg_block_len(len: usize) -> usize {
    let blocks = if len == 0 { 1 } else { len.div_ceil(KERNARG_ALIGN) };
    blocks * KERNARG_ALIGN
}

/// Ring allocator over a single VRAM buffer used for asynchronous kernarg blocks.
pub(crate) struct KernargRing {
    base: u64,
    capacity: usize,
    seg_size: usize,
    /// Segment currently being filled.
    cur_seg: usize,
    /// Bytes already handed out from `cur_seg`.
    seg_used: usize,
    /// Queues that dispatched from each segment since that segment was last fenced.
    seg_queues: Vec<Vec<QueueId>>,
    /// Outstanding fence signals guarding each segment's previous lap.
    seg_fences: Vec<Vec<SignalId>>,
}

impl KernargRing {
    /// Wraps an existing device allocation of `capacity` bytes starting at `base`.
    pub(crate) fn new(base: u64, capacity: usize) -> Self {
        let seg_size = (capacity / KERNARG_RING_SEGMENTS) / KERNARG_ALIGN * KERNARG_ALIGN;
        Self {
            base,
            capacity,
            seg_size,
            cur_seg: 0,
            seg_used: 0,
            seg_queues: vec![Vec::new(); KERNARG_RING_SEGMENTS],
            seg_fences: vec![Vec::new(); KERNARG_RING_SEGMENTS],
        }
    }

    /// Device address of the ring allocation.
    pub(crate) fn base(&self) -> u64 {
        self.base
    }

    /// Total ring capacity in bytes.
    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Largest kernarg block the ring can serve (one segment).
    pub(crate) fn max_block(&self) -> usize {
        self.seg_size
    }

    /// Number of fence signals still held by the ring (test/diagnostic aid).
    #[cfg(test)]
    pub(crate) fn outstanding_fences(&self) -> usize {
        self.seg_fences.iter().map(Vec::len).sum()
    }

    /// Reserves a kernarg block of `len` bytes for a dispatch on `queue`, returning `(addr, wrapped)`
    /// where `wrapped` is `true` when advancing segments reclaimed a previously fenced segment.
    ///
    /// Returns `Ok(None)` when `len` exceeds one segment (callers fall back to the blocking path).
    /// The caller must keep the ring locked until the dispatch packet has been submitted so that
    /// a concurrent segment transition cannot fence `queue` before the packet is enqueued.
    pub(crate) fn reserve(
        &mut self,
        backend: &dyn DeviceBackend,
        pool: &Mutex<Vec<SignalId>>,
        len: usize,
        queue: QueueId,
    ) -> Result<Option<(u64, bool)>, RuntimeError> {
        let need = kernarg_block_len(len);
        if self.seg_size == 0 || need > self.seg_size {
            return Ok(None);
        }
        let mut wrapped = false;
        if self.seg_used + need > self.seg_size {
            let next = (self.cur_seg + 1) % KERNARG_RING_SEGMENTS;
            self.fence_segment(backend, pool, self.cur_seg);
            wrapped = !self.seg_fences[next].is_empty();
            self.reclaim_segment(backend, pool, next)?;
            self.cur_seg = next;
            self.seg_used = 0;
        }
        let seg = self.cur_seg;
        if !self.seg_queues[seg].contains(&queue) {
            self.seg_queues[seg].push(queue);
        }
        let offset = seg * self.seg_size + self.seg_used;
        self.seg_used += need;
        debug_assert!(offset + need <= self.capacity);
        Ok(Some((self.base + offset as u64, wrapped)))
    }

    /// Enqueues a signalled barrier on every queue that used segment `seg`.
    fn fence_segment(&mut self, backend: &dyn DeviceBackend, pool: &Mutex<Vec<SignalId>>, seg: usize) {
        let queues = std::mem::take(&mut self.seg_queues[seg]);
        for queue in queues {
            let Ok(sig) = acquire_pooled_signal(backend, Some(pool), None, 1) else {
                continue;
            };
            let pkt = BarrierAndPacket {
                header: encode_aql_header(
                    AqlPacketType::BarrierAnd,
                    true,
                    FenceScope::None,
                    FenceScope::None,
                ),
                reserved0: 0,
                reserved1: 0,
                dep_signal: [0; 5],
                reserved2: 0,
                completion_signal: sig.0,
            };
            if backend.submit_aql_packet(queue, &pkt.to_bytes()).is_ok() {
                self.seg_fences[seg].push(sig);
            } else {
                // The queue was destroyed; `destroy_stream` synchronizes it first, so every
                // dispatch that referenced this segment from that queue has already retired.
                release_pooled_signal(backend, Some(pool), sig);
            }
        }
    }

    /// Waits until every dispatch that referenced segment `seg` on its previous lap has retired.
    fn reclaim_segment(
        &mut self,
        backend: &dyn DeviceBackend,
        pool: &Mutex<Vec<SignalId>>,
        seg: usize,
    ) -> Result<(), RuntimeError> {
        while let Some(sig) = self.seg_fences[seg].pop() {
            if let Err(e) = backend.signal_wait(sig, 0) {
                // Quarantine `sig` (leak it) while the hung GPU may still write to it.
                return Err(e.into());
            }
            release_pooled_signal(backend, Some(pool), sig);
        }
        Ok(())
    }

    /// Waits for all outstanding fences and returns their signals to `pool`.
    pub(crate) fn drain(&mut self, backend: &dyn DeviceBackend, pool: &Mutex<Vec<SignalId>>) {
        for seg in 0..KERNARG_RING_SEGMENTS {
            self.seg_queues[seg].clear();
            let _ = self.reclaim_segment(backend, pool, seg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amda_elf::IsaTarget;
    use amda_hal::MockBackend;

    #[test]
    fn kernarg_block_len_rounds_to_cache_lines() {
        assert_eq!(kernarg_block_len(0), 64);
        assert_eq!(kernarg_block_len(1), 64);
        assert_eq!(kernarg_block_len(64), 64);
        assert_eq!(kernarg_block_len(65), 128);
        assert_eq!(kernarg_block_len(116), 128);
    }

    #[test]
    fn kernarg_ring_wraps_fences_and_reclaims_segments() {
        let backend = MockBackend::with_isa(IsaTarget::Gfx942);
        let pool = Mutex::new(Vec::new());
        let queue = backend.create_queue(0, 64).expect("queue");
        let capacity = KERNARG_RING_SEGMENTS * 1024;
        let base = backend.alloc_vram(0, capacity, 256).expect("ring alloc");
        let mut ring = KernargRing::new(base, capacity);
        assert_eq!(ring.capacity(), capacity);
        assert_eq!(ring.max_block(), 1024);

        // Oversized blocks are rejected so callers can fall back to the blocking path.
        assert!(ring
            .reserve(&backend, &pool, 2048, queue)
            .expect("reserve")
            .is_none());

        let mut seen = Vec::new();
        for _ in 0..(KERNARG_RING_SEGMENTS * 3) {
            for _ in 0..4 {
                let (addr, _wrapped) = ring
                    .reserve(&backend, &pool, 200, queue)
                    .expect("reserve")
                    .expect("fits");
                assert_eq!((addr - base) % KERNARG_ALIGN as u64, 0);
                assert!(addr + 256 <= base + capacity as u64);
                seen.push(addr);
            }
        }
        // Every segment boundary crossing fenced the previous segment; at most one lap of
        // fences is outstanding at any time.
        assert!(ring.outstanding_fences() <= KERNARG_RING_SEGMENTS);
        assert!(seen.contains(&base));
        ring.drain(&backend, &pool);
        assert_eq!(ring.outstanding_fences(), 0);
        assert!(!pool.lock().expect("pool").is_empty());
    }

    #[test]
    fn memset_d32_blocks_vectorized_and_unaligned() {
        // 16B-aligned: 4 words (16B) per thread => 4x fewer blocks than scalar.
        assert_eq!(memset_d32_blocks(0x1000, 1), 1);
        assert_eq!(memset_d32_blocks(0x1000, 3), 1);
        assert_eq!(memset_d32_blocks(0x1000, 520 * 256), 130);
        assert_eq!(memset_d32_blocks(0x1000, 1024), 1);
        assert_eq!(memset_d32_blocks(0x1000, 1025), 2);
        // 4B-aligned only (not 16B-aligned): scalar fallback grid.
        assert_eq!(memset_d32_blocks(0x1004, 520 * 256), 520);
        assert_eq!(memset_d32_blocks(0x1008, 256), 1);
        assert_eq!(memset_d32_blocks(0x100c, 257), 2);
        // Clamped to DTOD_MAX_BLOCKS.
        assert_eq!(memset_d32_blocks(0x1000, 1 << 28), DTOD_MAX_BLOCKS as u32);
    }

    #[test]
    fn kernarg_ring_prefers_vram_on_cdna_and_host_on_rdna() {
        // Test default policy only when no override env var is set.
        if std::env::var_os("AMDA_ASYNC_KERNARG_HOST").is_none() {
            assert!(!kernarg_ring_prefers_host(Some(IsaTarget::Gfx908)));
            assert!(!kernarg_ring_prefers_host(Some(IsaTarget::Gfx90a)));
            assert!(!kernarg_ring_prefers_host(Some(IsaTarget::Gfx942)));
            assert!(!kernarg_ring_prefers_host(Some(IsaTarget::Gfx950)));
            assert!(kernarg_ring_prefers_host(Some(IsaTarget::Gfx1030)));
            assert!(kernarg_ring_prefers_host(Some(IsaTarget::Gfx1100)));
            assert!(kernarg_ring_prefers_host(Some(IsaTarget::Gfx1151)));
            assert!(kernarg_ring_prefers_host(Some(IsaTarget::Gfx1200)));
            assert!(kernarg_ring_prefers_host(Some(IsaTarget::Gfx1201)));
            assert!(kernarg_ring_prefers_host(None));
        }
    }
}
