//! Pure-Rust AMDGPU SDMA v4/v5/v6/v7 user-mode packet codec and circular ring planner.
//!
//! Encodes hardware System DMA (`SDMA`) packets across Vega / CDNA (`SDMA 4.x`, `gfx908`,
//! `gfx90a`, `gfx942` SDMA 4.4.2) and RDNA (`SDMA 5.x/6.x/7.0`, `gfx1030`, `gfx11xx`, `gfx12xx`),
//! and plans wrap-safe byte submissions into `1x`-mapped circular user-mode SDMA rings.

use core::ops::Range;

use amda_elf::IsaTarget;

use crate::error::HalError;

/// `SDMA_OP_NOP` (`0x00`): variable-length no-op / ring wrap-around padding packet.
pub const SDMA_OP_NOP: u32 = 0;
/// `SDMA_OP_COPY` (`0x01`): asynchronous DMA memory copy packet.
pub const SDMA_OP_COPY: u32 = 1;
/// `SDMA_OP_FENCE` (`0x05`): memory fence write packet ordered after prior DMA writes.
pub const SDMA_OP_FENCE: u32 = 5;
/// `SDMA_OP_TRAP` (`0x06`): interrupt generation packet (`AMDKFD_IOC_WAIT_EVENTS` wakeup).
pub const SDMA_OP_TRAP: u32 = 6;
/// `SDMA_OP_POLL_REGMEM` (`0x08`): hardware register / memory conditional polling packet.
pub const SDMA_OP_POLL_REGMEM: u32 = 8;
/// `SDMA_OP_CONST_FILL` (`0x0B`): constant byte/word/dword DMA fill packet.
pub const SDMA_OP_CONST_FILL: u32 = 11;

/// `SDMA_SUB_OP_COPY_LINEAR` (`0x00`): flat 64-bit virtual address linear copy sub-opcode.
pub const SDMA_SUB_OP_COPY_LINEAR: u32 = 0;
/// Precomputed header word for `SDMA_OP_COPY` + `SDMA_SUB_OP_COPY_LINEAR` (`0x0000_0001`).
pub const SDMA_COPY_LINEAR_HEADER: u32 = SDMA_OP_COPY | (SDMA_SUB_OP_COPY_LINEAR << 8);

/// Uncached (`UC`) memory type (`3`) required in `SDMA_OP_FENCE` headers on RDNA / GFX10+.
pub const SDMA_FENCE_MTYPE_UC: u32 = 3;

/// `MEM_POLL` bit (`1 << 26`) selecting GPU/system memory polling in `SDMA_OP_POLL_REGMEM`.
pub const SDMA_POLL_REGMEM_MEM_POLL: u32 = 1 << 26;
/// `FUNC = 3` (`EQ`) comparison operator in `SDMA_OP_POLL_REGMEM` (`bits [30:28]`).
pub const SDMA_POLL_REGMEM_FUNC_EQ: u32 = 3;
/// Precomputed `SDMA_OP_POLL_REGMEM` header for 32-bit memory equality polling (`0x3400_0008`).
pub const SDMA_POLL_REGMEM_HEADER_MEM_EQ: u32 =
    SDMA_OP_POLL_REGMEM | SDMA_POLL_REGMEM_MEM_POLL | (SDMA_POLL_REGMEM_FUNC_EQ << 28);
/// Default SDMA `POLL_REGMEM` polling interval (`10` = 160 reference clock cycles).
pub const SDMA_POLL_REGMEM_DEFAULT_INTERVAL: u16 = 0x000a;
/// Default SDMA `POLL_REGMEM` 12-bit retry count (`0x0fff` = poll indefinitely until satisfied).
pub const SDMA_POLL_REGMEM_DEFAULT_RETRY_COUNT: u16 = 0x0fff;

/// 28-bit interrupt context mask (`INT_CONTEXT`) in `SDMA_OP_TRAP` DW1.
pub const SDMA_TRAP_INT_CONTEXT_MASK: u32 = 0x0fff_ffff;

/// Maximum linear DMA byte count per packet (`2 MiB` = `0x20_0000`).
///
/// Across GFX9 (`SDMA 4.x`: 22-bit `COUNT` field, max `0x3f_ffff`), GFX10 (`SDMA 5.x`: 30-bit),
/// GFX11 (`SDMA 6.x`: 30-bit), and GFX12 (`SDMA 7.0`: 30-bit), `COPY_LINEAR` and `CONST_FILL`
/// encode `COUNT` as `chunk_bytes - 1`. Chunking at `2 MiB` keeps `chunk_bytes - 1 <= 0x1f_ffff`
/// (well inside GFX9's 22-bit ceiling) while preserving 2 MiB alignment on subsequent chunks.
pub const SDMA_MAX_COPY_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Maximum total dwords encodable in a single `SDMA_OP_NOP` packet (`14`-bit `count = dwords - 1`).
pub const SDMA_NOP_MAX_DWORDS: usize = 0x4000;

/// Default user-mode KFD SDMA ring buffer size (`64 KiB`).
pub const SDMA_DEFAULT_RING_BYTES: usize = 64 * 1024;
/// Reusable per-device coherent `GTT` staging buffer size (`4 MiB`).
pub const SDMA_STAGING_BUFFER_BYTES: usize = 4 * 1024 * 1024;
/// Minimum host-to-device / device-to-host byte size routed through staged SDMA (`64 KiB`).
pub const SDMA_STAGE_THRESHOLD_BYTES: usize = 64 * 1024;
/// Minimum device-to-device byte size that triggers lazy hardware SDMA initialization (`4 KiB`).
pub const SDMA_DTOD_THRESHOLD_BYTES: usize = 4096;

/// Element granularity for [`SDMA_OP_CONST_FILL`] (`bits [31:30]` of header DW0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SdmaFillSize {
    /// Fill each byte with `src_data[7:0]`.
    Byte = 0,
    /// Fill each 16-bit word with `src_data[15:0]` (requires 2-byte address and length alignment).
    Word = 1,
    /// Fill each 32-bit dword with `src_data[31:0]` (requires 4-byte address and length alignment).
    Dword = 2,
}

/// Optional KFD event mailbox write and interrupt payload paired with an HSA signal completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdmaEventNotification {
    /// Coherent KFD event page slot GPU virtual address (`0` if unmapped).
    pub mailbox_gpu_va: u64,
    /// Value written via `SDMA_OP_FENCE` to `mailbox_gpu_va` prior to `SDMA_OP_TRAP`.
    pub trigger_data: u32,
    /// KFD event identifier passed in `SDMA_OP_TRAP` (`INT_CONTEXT`).
    pub event_id: u32,
}

/// Returns `true` when monotonic 64-bit byte write pointer `wptr_bytes` has not overtaken
/// `rptr_bytes` across a circular SDMA ring of `ring_bytes` bytes.
///
/// Enforces `wptr_bytes - rptr_bytes < ring_bytes`, keeping at least one 4-byte dword free
/// when `wptr_bytes` is the post-submission write pointer so `wptr % ring_bytes` never aliases
/// `rptr % ring_bytes` on a full ring.
pub const fn sdma_ring_has_space(wptr_bytes: u64, rptr_bytes: u64, ring_bytes: usize) -> bool {
    if ring_bytes < 4 {
        return false;
    }
    wptr_bytes.wrapping_sub(rptr_bytes) < (ring_bytes as u64)
}

/// Returns `true` when `emit_bytes` can be appended at `cur_wptr_bytes` without overflowing `ring_bytes`.
pub const fn sdma_ring_has_space_for(
    cur_wptr_bytes: u64,
    rptr_bytes: u64,
    emit_bytes: usize,
    ring_bytes: usize,
) -> bool {
    if ring_bytes < 4 || emit_bytes >= ring_bytes {
        return false;
    }
    sdma_ring_has_space(
        cur_wptr_bytes.wrapping_add(emit_bytes as u64),
        rptr_bytes,
        ring_bytes,
    )
}

/// Encodes the DW0 header of an `SDMA_OP_NOP` packet spanning `pad_dwords` total 32-bit words
/// (`header = ((pad_dwords - 1) << 16) | SDMA_OP_NOP`).
pub fn encode_sdma_nop_header(pad_dwords: usize) -> Result<u32, HalError> {
    if pad_dwords == 0 || pad_dwords > SDMA_NOP_MAX_DWORDS {
        return Err(HalError::ExecutionError(format!(
            "SDMA NOP pad_dwords {pad_dwords} out of valid range 1..={SDMA_NOP_MAX_DWORDS}"
        )));
    }
    Ok((((pad_dwords - 1) as u32) << 16) | SDMA_OP_NOP)
}

/// Selects the architecture-specific `SDMA_OP_FENCE` DW0 header (`5` on CDNA/GFX9,
/// `5 | (3 << 16)` UC MTYPE on RDNA/GFX10+).
pub const fn sdma_fence_header(isa: IsaTarget) -> u32 {
    match isa {
        IsaTarget::Gfx908 | IsaTarget::Gfx90a | IsaTarget::Gfx942 | IsaTarget::Gfx950 => {
            SDMA_OP_FENCE
        }
        IsaTarget::Gfx1030
        | IsaTarget::Gfx1100
        | IsaTarget::Gfx1101
        | IsaTarget::Gfx1102
        | IsaTarget::Gfx1103
        | IsaTarget::Gfx1150
        | IsaTarget::Gfx1151
        | IsaTarget::Gfx1200
        | IsaTarget::Gfx1201 => SDMA_OP_FENCE | (SDMA_FENCE_MTYPE_UC << 16),
    }
}

/// Encodes a single 7-dword (28-byte) `SDMA_OP_COPY` + `SDMA_SUB_OP_COPY_LINEAR` packet.
///
/// On GFX9 (`SDMA 4.x`), GFX10 (`SDMA 5.x`), GFX11 (`SDMA 6.x`), and GFX12 (`SDMA 7.0`),
/// DW1 stores `chunk_bytes - 1`. Callers should cap `chunk_bytes` at [`SDMA_MAX_COPY_CHUNK_BYTES`].
pub fn encode_sdma_copy_linear_packet(
    src: u64,
    dst: u64,
    chunk_bytes: u32,
) -> Result<[u32; 7], HalError> {
    if chunk_bytes == 0 || (chunk_bytes as usize) > SDMA_MAX_COPY_CHUNK_BYTES {
        return Err(HalError::ExecutionError(format!(
            "SDMA linear copy chunk_bytes {chunk_bytes} out of range 1..={SDMA_MAX_COPY_CHUNK_BYTES}"
        )));
    }
    Ok([
        SDMA_COPY_LINEAR_HEADER,
        chunk_bytes - 1,
        0,
        src as u32,
        (src >> 32) as u32,
        dst as u32,
        (dst >> 32) as u32,
    ])
}

/// Encodes a single 5-dword (20-byte) `SDMA_OP_CONST_FILL` packet (`[header, dst_lo, dst_hi, src_data, bytes - 1]`).
pub fn encode_sdma_const_fill_packet(
    dst: u64,
    src_data: u32,
    chunk_bytes: u32,
    fill_size: SdmaFillSize,
) -> Result<[u32; 5], HalError> {
    if chunk_bytes == 0 || (chunk_bytes as usize) > SDMA_MAX_COPY_CHUNK_BYTES {
        return Err(HalError::ExecutionError(format!(
            "SDMA const fill chunk_bytes {chunk_bytes} out of range 1..={SDMA_MAX_COPY_CHUNK_BYTES}"
        )));
    }
    let align_mask = match fill_size {
        SdmaFillSize::Byte => 0u64,
        SdmaFillSize::Word => 1u64,
        SdmaFillSize::Dword => 3u64,
    };
    if (dst & align_mask) != 0 || (u64::from(chunk_bytes) & align_mask) != 0 {
        return Err(HalError::MemoryAccessFault {
            addr: dst,
            size: chunk_bytes as usize,
            reason: format!(
                "SDMA const fill {:?} requires {}-byte alignment",
                fill_size,
                align_mask + 1
            ),
        });
    }
    let header = SDMA_OP_CONST_FILL | ((fill_size as u32) << 30);
    Ok([
        header,
        dst as u32,
        (dst >> 32) as u32,
        src_data,
        chunk_bytes - 1,
    ])
}

/// Encodes a 4-dword (16-byte) `SDMA_OP_FENCE` packet (`[header, addr_lo, addr_hi, data]`).
pub const fn encode_sdma_fence_packet(isa: IsaTarget, addr: u64, data: u32) -> [u32; 4] {
    [
        sdma_fence_header(isa),
        addr as u32,
        (addr >> 32) as u32,
        data,
    ]
}

/// Encodes a 6-dword (24-byte) `SDMA_OP_POLL_REGMEM` memory equality polling packet.
pub const fn encode_sdma_poll_regmem_packet(
    addr: u64,
    value: u32,
    mask: u32,
    interval: u16,
    retry_count: u16,
) -> [u32; 6] {
    let dw5 = (((retry_count as u32) & 0x0fff) << 16) | (interval as u32);
    [
        SDMA_POLL_REGMEM_HEADER_MEM_EQ,
        addr as u32,
        (addr >> 32) as u32,
        value,
        mask,
        dw5,
    ]
}

/// Encodes a 6-dword (24-byte) `SDMA_OP_POLL_REGMEM` packet waiting until `*(u32 *)addr == expected`.
pub const fn encode_sdma_poll_mem_eq_packet(addr: u64, expected: u32) -> [u32; 6] {
    encode_sdma_poll_regmem_packet(
        addr,
        expected,
        0xffff_ffff,
        SDMA_POLL_REGMEM_DEFAULT_INTERVAL,
        SDMA_POLL_REGMEM_DEFAULT_RETRY_COUNT,
    )
}

/// Encodes a 2-dword (8-byte) `SDMA_OP_TRAP` packet (`[6, event_id & 0x0fff_ffff]`).
pub const fn encode_sdma_trap_packet(event_id: u32) -> [u32; 2] {
    [SDMA_OP_TRAP, event_id & SDMA_TRAP_INT_CONTEXT_MASK]
}

/// Wrap-padded byte submission plan for a circular user-mode SDMA ring buffer `[0 .. ring_bytes)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdmaRingSubmissionPlan {
    /// Serialized little-endian packet bytes, including any inserted `SDMA_OP_NOP` wrap padding.
    pub bytes: Vec<u8>,
    /// Starting byte offset inside `[0 .. ring_bytes)` (`(cur_wptr_bytes as usize) & (ring_bytes - 1)`).
    pub start_offset_in_ring: usize,
    /// Total bytes emitted (`bytes.len()`), always a multiple of 4.
    pub emitted_bytes: usize,
    /// Total dwords of `SDMA_OP_NOP` padding inserted to prevent packets straddling `ring_bytes`.
    pub nop_pad_dwords: usize,
    /// Monotonic 64-bit byte `wptr` after appending `emitted_bytes`.
    pub new_wptr_bytes: u64,
}

impl SdmaRingSubmissionPlan {
    /// Copies `self.bytes` into `ring` starting at `self.start_offset_in_ring`, wrapping cleanly
    /// at `ring.len()` when the submission crosses the end of the ring buffer.
    pub fn write_to_ring(&self, ring: &mut [u8]) -> Result<(), HalError> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        let ring_bytes = ring.len();
        if self.start_offset_in_ring >= ring_bytes || self.bytes.len() >= ring_bytes {
            return Err(HalError::QueueFull);
        }
        let tail_cap = ring_bytes - self.start_offset_in_ring;
        if self.bytes.len() <= tail_cap {
            ring[self.start_offset_in_ring..self.start_offset_in_ring + self.bytes.len()]
                .copy_from_slice(&self.bytes);
        } else {
            ring[self.start_offset_in_ring..].copy_from_slice(&self.bytes[..tail_cap]);
            let head_len = self.bytes.len() - tail_cap;
            ring[..head_len].copy_from_slice(&self.bytes[tail_cap..]);
        }
        Ok(())
    }

    /// Writes `self.bytes` into a mapped hardware ring buffer `[ring_base .. ring_base + ring_bytes)`
    /// touching only the unread target byte spans (`[start_offset_in_ring..)` and optional wrapped head).
    ///
    /// # Safety
    ///
    /// `ring_base` must point to a valid writable mapping of at least `ring_bytes` bytes, and the
    /// caller must have verified via `rptr` that `[cur_wptr_bytes .. new_wptr_bytes)` is not being
    /// concurrently read by the SDMA engine.
    pub unsafe fn write_to_ring_ptr(
        &self,
        ring_base: *mut u8,
        ring_bytes: usize,
    ) -> Result<(), HalError> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        if self.start_offset_in_ring >= ring_bytes || self.bytes.len() >= ring_bytes {
            return Err(HalError::QueueFull);
        }
        let tail_cap = ring_bytes - self.start_offset_in_ring;
        if self.bytes.len() <= tail_cap {
            // SAFETY: Bounds checked above against `ring_bytes`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.bytes.as_ptr(),
                    ring_base.add(self.start_offset_in_ring),
                    self.bytes.len(),
                );
            }
        } else {
            let head_len = self.bytes.len() - tail_cap;
            // SAFETY: Both `[start_offset_in_ring .. ring_bytes)` and `[0 .. head_len)` are disjoint
            // and in-bounds because `self.bytes.len() < ring_bytes`.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.bytes.as_ptr(),
                    ring_base.add(self.start_offset_in_ring),
                    tail_cap,
                );
                core::ptr::copy_nonoverlapping(
                    self.bytes.as_ptr().add(tail_cap),
                    ring_base,
                    head_len,
                );
            }
        }
        Ok(())
    }
}

/// Builder for sequences of atomic user-mode SDMA packets prior to circular ring placement.
#[derive(Debug, Clone, Default)]
pub struct SdmaRingEncoder {
    dwords: Vec<u32>,
    packet_ranges: Vec<(usize, usize)>,
}

impl SdmaRingEncoder {
    /// Creates an empty [`SdmaRingEncoder`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`SdmaRingEncoder`] pre-sized for `packet_capacity` packets.
    pub fn with_capacity(packet_capacity: usize) -> Self {
        Self {
            dwords: Vec::with_capacity(packet_capacity.saturating_mul(7)),
            packet_ranges: Vec::with_capacity(packet_capacity),
        }
    }

    /// Resets the encoder while retaining allocated backing capacity.
    pub fn clear(&mut self) {
        self.dwords.clear();
        self.packet_ranges.clear();
    }

    /// Returns `true` if no SDMA packets have been encoded.
    pub fn is_empty(&self) -> bool {
        self.packet_ranges.is_empty()
    }

    /// Number of atomic SDMA packets currently queued in this encoder.
    pub fn packet_count(&self) -> usize {
        self.packet_ranges.len()
    }

    /// Total 32-bit dwords across all queued packets (prior to ring wrap NOP padding).
    pub fn total_dwords(&self) -> usize {
        self.dwords.len()
    }

    /// Total bytes across all queued packets (prior to ring wrap NOP padding).
    pub fn total_bytes(&self) -> usize {
        self.dwords.len() * 4
    }

    /// Returns the raw contiguous dword stream across all queued packets.
    pub fn dwords(&self) -> &[u32] {
        &self.dwords
    }

    /// Returns the `index`-th atomic packet slice, if present.
    pub fn packet(&self, index: usize) -> Option<&[u32]> {
        let &(start, len) = self.packet_ranges.get(index)?;
        self.dwords.get(start..start + len)
    }

    /// Iterates over each atomic SDMA packet as a `&[u32]` slice.
    pub fn packets(&self) -> impl Iterator<Item = &[u32]> {
        self.packet_ranges
            .iter()
            .map(|&(start, len)| &self.dwords[start..start + len])
    }

    /// Serializes all queued packets directly to little-endian bytes (without ring wrap padding).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.dwords.len() * 4);
        for &dw in &self.dwords {
            out.extend_from_slice(&dw.to_le_bytes());
        }
        out
    }

    fn push_raw_packet(&mut self, pkt: &[u32]) {
        if pkt.is_empty() {
            return;
        }
        let start = self.dwords.len();
        self.dwords.extend_from_slice(pkt);
        self.packet_ranges.push((start, pkt.len()));
    }

    /// Appends variable-length `SDMA_OP_NOP` padding totaling `pad_dwords` 32-bit words.
    pub fn push_nop(&mut self, mut pad_dwords: usize) {
        while pad_dwords > 0 {
            let chunk = pad_dwords.min(SDMA_NOP_MAX_DWORDS);
            let start = self.dwords.len();
            let header = (((chunk - 1) as u32) << 16) | SDMA_OP_NOP;
            self.dwords.push(header);
            if chunk > 1 {
                self.dwords.resize(start + chunk, 0);
            }
            self.packet_ranges.push((start, chunk));
            pad_dwords -= chunk;
        }
    }

    // SDMA 5.2, matching Linux sdma_v5_2_ring_emit_mem_sync and
    // navi10_sdma_pkt_open.h. Zero base/limit select the full cache.
    // Write back dirty lines before the copy and invalidate stale lines
    // before signalling completion. Keep both requests on the same ring.
    pub(crate) fn push_gfx1030_dtod(&mut self, src: u64, dst: u64, len: usize) {
        const GL2_WB_INV: u32 = (1 << 15) | (1 << 14);
        const GL1_GLV_GLK_INV: u32 = (1 << 9) | (1 << 8) | (1 << 7);
        const GLM_GLI_INV: u32 = (1 << 5) | 1;
        const CONTROL: u32 = GL2_WB_INV | GL1_GLV_GLK_INV | GLM_GLI_INV;
        const GCR_REQ: [u32; 5] = [17, 0, CONTROL << 16, 0, 0];
        self.push_raw_packet(&GCR_REQ);
        self.push_copy_linear(src, dst, len);
        self.push_raw_packet(&GCR_REQ);
    }

    /// Appends one or more `SDMA_OP_COPY` (`SDMA_SUB_OP_COPY_LINEAR`) packets covering `len` bytes
    /// from `src` to `dst`, automatically splitting transfers larger than `2 MiB` (`0x20_0000`).
    pub fn push_copy_linear(&mut self, src: u64, dst: u64, len: usize) {
        let mut offset = 0usize;
        while offset < len {
            let chunk = (len - offset).min(SDMA_MAX_COPY_CHUNK_BYTES);
            let chunk_src = src.wrapping_add(offset as u64);
            let chunk_dst = dst.wrapping_add(offset as u64);
            let pkt = [
                SDMA_COPY_LINEAR_HEADER,
                (chunk - 1) as u32,
                0,
                chunk_src as u32,
                (chunk_src >> 32) as u32,
                chunk_dst as u32,
                (chunk_dst >> 32) as u32,
            ];
            self.push_raw_packet(&pkt);
            offset += chunk;
        }
    }

    /// Appends one or more `SDMA_OP_CONST_FILL` packets filling `[dst .. dst + len)` with `src_data`,
    /// splitting transfers larger than `2 MiB` (`0x20_0000`).
    pub fn push_const_fill(
        &mut self,
        dst: u64,
        src_data: u32,
        len: usize,
        fill_size: SdmaFillSize,
    ) -> Result<(), HalError> {
        if len == 0 {
            return Ok(());
        }
        let align_mask = match fill_size {
            SdmaFillSize::Byte => 0u64,
            SdmaFillSize::Word => 1u64,
            SdmaFillSize::Dword => 3u64,
        };
        if (dst & align_mask) != 0 || ((len as u64) & align_mask) != 0 {
            return Err(HalError::MemoryAccessFault {
                addr: dst,
                size: len,
                reason: format!(
                    "SDMA const fill {:?} requires {}-byte alignment",
                    fill_size,
                    align_mask + 1
                ),
            });
        }
        let mut offset = 0usize;
        while offset < len {
            let chunk = (len - offset).min(SDMA_MAX_COPY_CHUNK_BYTES);
            let pkt = encode_sdma_const_fill_packet(
                dst.wrapping_add(offset as u64),
                src_data,
                chunk as u32,
                fill_size,
            )?;
            self.push_raw_packet(&pkt);
            offset += chunk;
        }
        Ok(())
    }

    /// Appends a 4-dword `SDMA_OP_FENCE` packet writing `data` to `addr`.
    pub fn push_fence(&mut self, isa: IsaTarget, addr: u64, data: u32) {
        let pkt = encode_sdma_fence_packet(isa, addr, data);
        self.push_raw_packet(&pkt);
    }

    /// Appends two 4-dword `SDMA_OP_FENCE` packets writing a 64-bit value (`lo32` then `hi32`)
    /// to `addr` and `addr + 4`.
    ///
    /// Writing `lo32` before `hi32` ensures monotonic `+1` 64-bit fence counters never produce a
    /// torn intermediate value strictly greater than the target across a 32-bit carry boundary.
    pub fn push_fence_u64(&mut self, isa: IsaTarget, addr: u64, value: u64) {
        self.push_fence(isa, addr, value as u32);
        self.push_fence(isa, addr.wrapping_add(4), (value >> 32) as u32);
    }

    /// Appends HSA signal completion writes (`value` lo32 then hi32 to `signal_value_addr`,
    /// followed by optional KFD event mailbox `trigger_data` fence + `SDMA_OP_TRAP`).
    pub fn push_hsa_signal_completion(
        &mut self,
        isa: IsaTarget,
        signal_value_addr: u64,
        value: i64,
        event: Option<SdmaEventNotification>,
    ) {
        self.push_fence_u64(isa, signal_value_addr, value as u64);
        if let Some(ev) = event {
            if ev.mailbox_gpu_va != 0 {
                self.push_fence(isa, ev.mailbox_gpu_va, ev.trigger_data);
            }
            self.push_trap(ev.event_id);
        }
    }

    /// Appends a 6-dword `SDMA_OP_POLL_REGMEM` memory equality packet.
    pub fn push_poll_regmem(
        &mut self,
        addr: u64,
        value: u32,
        mask: u32,
        interval: u16,
        retry_count: u16,
    ) {
        let pkt = encode_sdma_poll_regmem_packet(addr, value, mask, interval, retry_count);
        self.push_raw_packet(&pkt);
    }

    /// Appends a 6-dword `SDMA_OP_POLL_REGMEM` packet waiting on `*(u32 *)addr == expected`.
    pub fn push_poll_mem_eq(&mut self, addr: u64, expected: u32) {
        let pkt = encode_sdma_poll_mem_eq_packet(addr, expected);
        self.push_raw_packet(&pkt);
    }

    /// Appends a 2-dword `SDMA_OP_TRAP` interrupt packet (`[6, event_id & 0x0fff_ffff]`).
    pub fn push_trap(&mut self, event_id: u32) {
        let pkt = encode_sdma_trap_packet(event_id);
        self.push_raw_packet(&pkt);
    }

    /// Plans a circular SDMA ring submission for packets in `packet_range` starting at
    /// `cur_wptr_bytes` within a power-of-two `ring_bytes` ring buffer, inserting `SDMA_OP_NOP`
    /// padding whenever a multi-dword packet would straddle `ring_bytes`.
    pub fn plan_range_submission(
        &self,
        packet_range: Range<usize>,
        cur_wptr_bytes: u64,
        ring_bytes: usize,
    ) -> Result<SdmaRingSubmissionPlan, HalError> {
        if ring_bytes < 32 || !ring_bytes.is_power_of_two() || (ring_bytes & 3) != 0 {
            return Err(HalError::ExecutionError(format!(
                "SDMA ring_bytes ({ring_bytes}) must be a power-of-two >= 32 and dword-aligned"
            )));
        }
        if (cur_wptr_bytes & 3) != 0 {
            return Err(HalError::ExecutionError(format!(
                "SDMA cur_wptr_bytes (0x{cur_wptr_bytes:x}) must be 4-byte aligned"
            )));
        }
        if packet_range.end > self.packet_ranges.len() || packet_range.start > packet_range.end {
            return Err(HalError::ExecutionError(
                "SDMA packet_range out of bounds".to_owned(),
            ));
        }

        let ring_mask = ring_bytes - 1;
        let start_offset_in_ring = (cur_wptr_bytes as usize) & ring_mask;
        let mut wptr = cur_wptr_bytes;
        let mut nop_pad_dwords = 0usize;
        let mut bytes = Vec::with_capacity((packet_range.len().saturating_add(1)) * 28);

        for &(pkt_start, pkt_len) in &self.packet_ranges[packet_range] {
            let pkt = &self.dwords[pkt_start..pkt_start + pkt_len];
            let pkt_bytes = pkt.len() * 4;
            if pkt_bytes >= ring_bytes {
                return Err(HalError::QueueFull);
            }

            let write_off = (wptr as usize) & ring_mask;
            let rem_bytes = ring_bytes - write_off;
            if pkt_bytes > rem_bytes {
                let mut pad_rem = rem_bytes / 4;
                nop_pad_dwords += pad_rem;
                while pad_rem > 0 {
                    let nop_chunk = pad_rem.min(SDMA_NOP_MAX_DWORDS);
                    let nop_hdr = (((nop_chunk - 1) as u32) << 16) | SDMA_OP_NOP;
                    bytes.extend_from_slice(&nop_hdr.to_le_bytes());
                    if nop_chunk > 1 {
                        bytes.resize(bytes.len() + (nop_chunk - 1) * 4, 0);
                    }
                    pad_rem -= nop_chunk;
                }
                wptr = wptr.wrapping_add(rem_bytes as u64);
            }

            for &dw in pkt {
                bytes.extend_from_slice(&dw.to_le_bytes());
            }
            wptr = wptr.wrapping_add(pkt_bytes as u64);
        }

        let emitted_bytes = bytes.len();
        if emitted_bytes >= ring_bytes {
            return Err(HalError::QueueFull);
        }

        Ok(SdmaRingSubmissionPlan {
            bytes,
            start_offset_in_ring,
            emitted_bytes,
            nop_pad_dwords,
            new_wptr_bytes: wptr,
        })
    }

    /// Plans a circular SDMA ring submission for all queued packets in this encoder.
    pub fn plan_submission(
        &self,
        cur_wptr_bytes: u64,
        ring_bytes: usize,
    ) -> Result<SdmaRingSubmissionPlan, HalError> {
        self.plan_range_submission(0..self.packet_ranges.len(), cur_wptr_bytes, ring_bytes)
    }
}

/// Plans a wrap-safe circular SDMA ring submission for `encoder` at `cur_wptr_bytes`.
pub fn plan_sdma_ring_submission(
    encoder: &SdmaRingEncoder,
    cur_wptr_bytes: u64,
    ring_bytes: usize,
) -> Result<SdmaRingSubmissionPlan, HalError> {
    encoder.plan_submission(cur_wptr_bytes, ring_bytes)
}
