//! NVIDIA fatbin container parser and pure-Rust LZ4 / Zlib / Gzip / Zstd payload unpacking.

use crate::deflate;
use crate::error::CompileError;
use crate::zstd_dec;
use amda_elf::IsaTarget;

/// Magic number for an NVIDIA fatbin container (`0xBA55ED50`).
pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
/// Magic number for an NVIDIA `__fatBinC_Wrapper_t` header (`0x466243B1`).
pub const FATBIN_WRAPPER_MAGIC: u32 = 0x4662_43B1;

const FATBIN_KIND_PTX: u16 = 1;
/// AMDA extension entry kind (`"AM"` = `0x414D`) storing native `EM_AMDGPU` ELF64 HSACOs
/// inside a `0xBA55ED50` fatbin without colliding with NVIDIA SASS cubin (`kind = 2`).
pub const FATBIN_KIND_AMDGPU_ELF: u16 = 0x414D;
/// Primary NVIDIA `fatbinary.h` compression flag (`0x1000`).
pub const FATBIN_FLAG_COMPRESS: u64 = 0x1000;
const FATBIN_FLAG_ZLIB: u64 = 0x1000;
const FATBIN_FLAG_LZ4: u64 = 0x2000;
const FATBIN_FLAG_ZSTD: u64 = 0x8000;
const FATBIN_FLAG_COMPRESSED_MASK: u64 =
    FATBIN_FLAG_ZLIB | FATBIN_FLAG_LZ4 | FATBIN_FLAG_ZSTD | 0x4000;

/// Extracted payload from an NVIDIA/AMDA fatbin image or raw module buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtractedInput<'a> {
    /// Raw UTF-8 PTX text directly passed to `cuModuleLoadData`.
    RawPtx(&'a str),
    /// PTX source unpacked from an uncompressed or compressed (LZ4/Zlib/Gzip/Zstd) fatbin container.
    FatbinPtx(String),
    /// Native AMDGPU HSACO ELF64 binary (`\x7FELF`) unpacked from a hybrid/AMDGPU fatbin container.
    FatbinHsaco(Vec<u8>),
    /// Native AMDGPU HSACO ELF64 binary (`\x7FELF`) passed directly.
    Hsaco(&'a [u8]),
}

/// Inspects raw module bytes passed to `cuModuleLoadData` and identifies/unpacks them.
pub fn inspect_module_bytes(data: &[u8]) -> Result<ExtractedInput<'_>, CompileError> {
    inspect_module_bytes_for_target(data, None, true)
}

/// Inspects module bytes with target-aware selection on hybrid (`EM_AMDGPU` HSACO + fallback PTX)
/// fatbins produced by `amda cc` (`prefer_native_hsaco = false` selects PTX on `MockBackend`).
pub fn inspect_module_bytes_for_target(
    data: &[u8],
    target: Option<IsaTarget>,
    prefer_native_hsaco: bool,
) -> Result<ExtractedInput<'_>, CompileError> {
    if data.len() >= 4 && data[0..4] == [0x7F, b'E', b'L', b'F'] {
        return Ok(ExtractedInput::Hsaco(data));
    }

    if data.len() >= 4 {
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if magic == FATBIN_MAGIC {
            return extract_module_from_fatbin(
                data,
                target,
                prefer_native_hsaco,
                cuda_arch_override(),
            );
        }
        if magic == FATBIN_WRAPPER_MAGIC {
            if let Some(pos) = find_fatbin_magic(data) {
                return extract_module_from_fatbin(
                    &data[pos..],
                    target,
                    prefer_native_hsaco,
                    cuda_arch_override(),
                );
            }
            return Err(CompileError::InvalidFatbin(
                "fatbin wrapper does not contain an inline fatbin container".to_owned(),
            ));
        }
    }

    // Otherwise treat as UTF-8 PTX source text (trimmed of trailing NULs).
    let trimmed_bytes = match data.iter().position(|&b| b == 0) {
        Some(nul) => &data[..nul],
        None => data,
    };
    let text = std::str::from_utf8(trimmed_bytes).map_err(|_| {
        CompileError::InvalidFatbin("module payload is neither ELF, fatbin, nor UTF-8 PTX".to_owned())
    })?;
    Ok(ExtractedInput::RawPtx(text))
}

/// Decompresses a raw LZ4 block into a buffer of up to `expected_uncompressed_len` bytes.
pub fn lz4_decompress_block(
    src: &[u8],
    expected_uncompressed_len: usize,
) -> Result<Vec<u8>, CompileError> {
    if src.is_empty() && expected_uncompressed_len == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(expected_uncompressed_len.min(16 * 1024 * 1024));
    let mut pos = 0usize;

    while pos < src.len() {
        let token = src[pos];
        pos += 1;

        // 1. Literal length + literals
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            loop {
                let extra = *src
                    .get(pos)
                    .ok_or_else(|| CompileError::InvalidFatbin("truncated LZ4 literal length".to_owned()))?;
                pos += 1;
                lit_len = lit_len
                    .checked_add(usize::from(extra))
                    .ok_or_else(|| CompileError::InvalidFatbin("LZ4 literal length overflow".to_owned()))?;
                if extra != 255 {
                    break;
                }
            }
        }

        let lit_end = pos
            .checked_add(lit_len)
            .ok_or_else(|| CompileError::InvalidFatbin("LZ4 literal offset overflow".to_owned()))?;
        if lit_end > src.len() {
            return Err(CompileError::InvalidFatbin(
                "truncated LZ4 literal payload".to_owned(),
            ));
        }
        if out.len().saturating_add(lit_len) > expected_uncompressed_len {
            return Err(CompileError::InvalidFatbin(
                "LZ4 decompressed data exceeds expected uncompressed_size".to_owned(),
            ));
        }
        out.extend_from_slice(&src[pos..lit_end]);
        pos = lit_end;

        // Last LZ4 sequence ends right after literals.
        if pos == src.len() {
            break;
        }

        // 2. Match offset (u16 LE) and match length
        if pos + 2 > src.len() {
            return Err(CompileError::InvalidFatbin(
                "truncated LZ4 match offset".to_owned(),
            ));
        }
        let offset = usize::from(u16::from_le_bytes([src[pos], src[pos + 1]]));
        pos += 2;
        if offset == 0 || offset > out.len() {
            return Err(CompileError::InvalidFatbin(format!(
                "invalid LZ4 back-reference offset {offset} (output len {})",
                out.len()
            )));
        }

        let mut match_len = usize::from(token & 0x0F) + 4;
        if (token & 0x0F) == 15 {
            loop {
                let extra = *src
                    .get(pos)
                    .ok_or_else(|| CompileError::InvalidFatbin("truncated LZ4 match length".to_owned()))?;
                pos += 1;
                match_len = match_len
                    .checked_add(usize::from(extra))
                    .ok_or_else(|| CompileError::InvalidFatbin("LZ4 match length overflow".to_owned()))?;
                if extra != 255 {
                    break;
                }
            }
        }

        if out.len().saturating_add(match_len) > expected_uncompressed_len {
            return Err(CompileError::InvalidFatbin(
                "LZ4 match expansion exceeds expected uncompressed_size".to_owned(),
            ));
        }

        // Byte-by-byte copy handles overlapping RLE matches accurately.
        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
    }

    Ok(out)
}

/// Compresses `src` into a standard raw LZ4 block using a greedy hash-table matcher.
pub fn lz4_compress_block(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        return Vec::new();
    }

    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const MIN_MATCH: usize = 4;
    const LAST_LITERALS: usize = 5;
    const MF_LIMIT: usize = 12;

    let mut out = Vec::with_capacity(src.len() + 16);
    if src.len() < MF_LIMIT {
        emit_lz4_literals_only(src, &mut out);
        return out;
    }

    let mut table = [usize::MAX; HASH_SIZE];
    let mut ip = 0usize;
    let mut anchor = 0usize;
    let match_limit = src.len() - LAST_LITERALS;

    while ip + MIN_MATCH <= match_limit {
        let seq = u32::from_le_bytes([src[ip], src[ip + 1], src[ip + 2], src[ip + 3]]);
        let h = ((seq.wrapping_mul(2654435761)) >> (32 - HASH_BITS)) as usize;
        let cand = table[h];
        table[h] = ip;

        if cand != usize::MAX
            && ip > cand
            && (ip - cand) <= 65535
            && src[cand..cand + 4] == src[ip..ip + 4]
        {
            let mut mlen = 4usize;
            while ip + mlen < match_limit && src[cand + mlen] == src[ip + mlen] {
                mlen += 1;
            }

            let lit_len = ip - anchor;
            let match_extra = mlen - MIN_MATCH;
            let token = ((lit_len.min(15) as u8) << 4) | (match_extra.min(15) as u8);
            out.push(token);
            if lit_len >= 15 {
                emit_lz4_ext_len(lit_len - 15, &mut out);
            }
            out.extend_from_slice(&src[anchor..ip]);
            out.extend_from_slice(&((ip - cand) as u16).to_le_bytes());
            if match_extra >= 15 {
                emit_lz4_ext_len(match_extra - 15, &mut out);
            }

            ip += mlen;
            anchor = ip;
        } else {
            ip += 1;
        }
    }

    if anchor < src.len() {
        emit_lz4_literals_only(&src[anchor..], &mut out);
    }

    out
}

fn emit_lz4_literals_only(lits: &[u8], out: &mut Vec<u8>) {
    let lit_len = lits.len();
    out.push((lit_len.min(15) as u8) << 4);
    if lit_len >= 15 {
        emit_lz4_ext_len(lit_len - 15, out);
    }
    out.extend_from_slice(lits);
}

fn emit_lz4_ext_len(mut rem: usize, out: &mut Vec<u8>) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

/// Unpacks PTX text from either an inline NVIDIA fatbin (`0xBA55ED50`) or `__fatBinC_Wrapper_t`.
pub fn unpack_fatbin(data: &[u8]) -> Result<String, CompileError> {
    if data.len() >= 4 {
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        if magic == FATBIN_WRAPPER_MAGIC {
            let pos = find_fatbin_magic(data).ok_or_else(|| {
                CompileError::InvalidFatbin(
                    "fatbin wrapper does not contain an inline fatbin container".to_owned(),
                )
            })?;
            return extract_ptx_from_fatbin(&data[pos..]);
        }
    }
    extract_ptx_from_fatbin(data)
}

fn decompress_fatbin_payload(
    compressed: &[u8],
    uncompressed_size: usize,
) -> Result<Vec<u8>, CompileError> {
    if zstd_dec::starts_with_zstd_magic(compressed) {
        return zstd_dec::decompress_zstd(compressed);
    }
    if compressed.len() >= 2 && compressed[0] == 0x1F && compressed[1] == 0x8B {
        return deflate::decompress_gzip(compressed);
    }
    if compressed.len() >= 2 {
        let b0 = compressed[0];
        let b1 = compressed[1];
        if (b0 & 0x0F) == 8
            && (b0 >> 4) <= 7
            && ((u16::from(b0) << 8) | u16::from(b1)).is_multiple_of(31)
        {
            if let Ok(decompressed) = deflate::decompress_zlib(compressed) {
                return Ok(decompressed);
            }
        }
    }
    let expected = if uncompressed_size > 0 {
        uncompressed_size
    } else {
        compressed.len().saturating_mul(16).max(4096)
    };
    lz4_decompress_block(compressed, expected)
}

/// Ranks embedded `FATBIN_KIND_PTX` architectures so multi-arch fatbins (such as official
/// `llama.cpp` CUDA 12.8 / 13.5 archives) skip legacy Maxwell `sm_50` and Pascal `sm_61`
/// (where `llama.cpp` compiles `mul_mat_f<half2>` as a `vprintf` + `trap;` stub) as well as
/// unsupported Turing `sm_75` (`m8n8k16`), preferring Ampere `sm_80` (`m16n8k16/k32` + `cp.async`).
const fn ptx_arch_rank(arch: u32) -> u8 {
    match arch {
        80 => 100,                  // Ampere: real mmf kernels + m16n8k16/k32 + cp.async
        89 => 95,                   // Ada: adds FP8 mma.sync without Hopper wgmma/TMA
        70 => 85,                   // Volta: real mmf kernels without Turing m8n8k16
        61 => 70,                   // Pascal: clean dp4a fallback (stubbed mmf<half2> in llama.cpp)
        90 => 65,                   // Hopper: fallback when sm_80/sm_89/sm_70 absent
        120 | 121 => 60,            // Blackwell: fallback when older PTX absent
        50 | 52 | 53 | 60 | 62 => 50,
        75 => 10,                   // Turing: emits m8n8k16 (unsupported) — last resort
        _ => 20,
    }
}

/// Returns the PTX architecture of an explicit `AMDA_CUDA_ARCH` override.
///
/// The host code of a CUDA application selects its launch parameters for the reported
/// architecture, so the device code must not come from a newer PTX entry.
fn cuda_arch_override() -> Option<u32> {
    match std::env::var("AMDA_CUDA_ARCH").ok()?.trim().trim_start_matches("sm_") {
        "61" | "6.1" => Some(61),
        "80" | "8.0" | "8" => Some(80),
        "89" | "8.9" => Some(89),
        "90" | "9.0" | "90a" | "9" => Some(90),
        _ => None,
    }
}

fn extract_module_from_fatbin<'a>(
    data: &'a [u8],
    target: Option<IsaTarget>,
    prefer_native_hsaco: bool,
    max_ptx_arch: Option<u32>,
) -> Result<ExtractedInput<'a>, CompileError> {
    if data.len() < 16 {
        return Err(CompileError::InvalidFatbin("truncated fatbin header".to_owned()));
    }
    let magic = read_u32_le(data, 0)?;
    if magic != FATBIN_MAGIC {
        return Err(CompileError::InvalidFatbin(format!(
            "unexpected fatbin magic 0x{magic:08x}"
        )));
    }
    let header_size = usize::from(read_u16_le(data, 6)?);
    let fat_size = read_u64_le(data, 8)? as usize;

    let end = header_size
        .checked_add(fat_size)
        .ok_or_else(|| CompileError::InvalidFatbin("fatbin size overflow".to_owned()))?;
    if header_size < 16 || end > data.len() {
        return Err(CompileError::InvalidFatbin(
            "fatbin payload extends past end of buffer".to_owned(),
        ));
    }

    let mut matched_hsaco: Option<Vec<u8>> = None;
    let mut first_hsaco: Option<Vec<u8>> = None;
    let mut best_ptx: Option<((bool, u8), String)> = None;

    let mut pos = header_size;
    while pos + 48 <= end {
        let kind = read_u16_le(data, pos)?;
        let entry_hdr_size = read_u32_le(data, pos + 4)? as usize;
        let padded_payload_size = read_u64_le(data, pos + 8)? as usize;
        let payload_size = read_u32_le(data, pos + 16)? as usize;
        let arch_code = read_u32_le(data, pos + 28)?;
        let flags = read_u64_le(data, pos + 40)?;
        let uncompressed_size = if entry_hdr_size >= 64 && pos + 64 <= end {
            read_u64_le(data, pos + 56)? as usize
        } else {
            0
        };

        if entry_hdr_size < 48 {
            return Err(CompileError::InvalidFatbin(
                "invalid fatbin entry header size".to_owned(),
            ));
        }

        let payload_start = pos
            .checked_add(entry_hdr_size)
            .ok_or_else(|| CompileError::InvalidFatbin("entry offset overflow".to_owned()))?;
        let payload_end = payload_start
            .checked_add(padded_payload_size)
            .ok_or_else(|| CompileError::InvalidFatbin("entry payload overflow".to_owned()))?;
        if payload_end > end {
            return Err(CompileError::InvalidFatbin(
                "fatbin entry extends past fatbin payload".to_owned(),
            ));
        }

        let actual_len = if payload_size > 0 {
            payload_size.min(padded_payload_size)
        } else {
            padded_payload_size
        };
        let raw = &data[payload_start..payload_start + actual_len];

        if kind == FATBIN_KIND_AMDGPU_ELF {
            let bytes = if (flags & FATBIN_FLAG_COMPRESSED_MASK) != 0 {
                decompress_fatbin_payload(raw, uncompressed_size)?
            } else {
                raw.to_vec()
            };
            if let Some(req) = target {
                if arch_code == req.to_elf_flags() && matched_hsaco.is_none() {
                    matched_hsaco = Some(bytes.clone());
                }
            }
            if first_hsaco.is_none() {
                first_hsaco = Some(bytes);
            }
        } else if kind == FATBIN_KIND_PTX {
            // Entries newer than `max_ptx_arch` are only a fallback.
            let supported = max_ptx_arch.is_none_or(|max| arch_code <= max);
            let rank = (supported, ptx_arch_rank(arch_code));
            let is_better = match &best_ptx {
                None => true,
                Some((best_rank, _)) => rank > *best_rank,
            };
            if is_better {
                let ptx = if (flags & FATBIN_FLAG_COMPRESSED_MASK) != 0 {
                    let decompressed = decompress_fatbin_payload(raw, uncompressed_size)?;
                    decode_utf8_ptx(&decompressed)?
                } else {
                    decode_utf8_ptx(raw)?
                };
                best_ptx = Some((rank, ptx));
            }
        }

        pos = payload_end;
    }

    if prefer_native_hsaco {
        if let Some(h) = matched_hsaco {
            return Ok(ExtractedInput::FatbinHsaco(h));
        }
        if target.is_none() {
            if let Some(h) = first_hsaco {
                return Ok(ExtractedInput::FatbinHsaco(h));
            }
        }
    }
    if let Some((_, ptx)) = best_ptx {
        return Ok(ExtractedInput::FatbinPtx(ptx));
    }
    if let Some(h) = matched_hsaco.or(first_hsaco) {
        return Ok(ExtractedInput::FatbinHsaco(h));
    }

    Err(CompileError::MissingPtxInFatbin)
}

/// Extracts uncompressed or compressed (Zstd, Zlib, Gzip, LZ4) PTX entries from an NVIDIA fatbin (`0xBA55ED50`).
pub fn extract_ptx_from_fatbin(data: &[u8]) -> Result<String, CompileError> {
    match extract_module_from_fatbin(data, None, false, cuda_arch_override())? {
        ExtractedInput::FatbinPtx(ptx) => Ok(ptx),
        _ => Err(CompileError::MissingPtxInFatbin),
    }
}

/// Returns `true` when `data` (a `0xBA55ED50` fatbin or `__fatBinC_Wrapper_t`) contains at least
/// one `FATBIN_KIND_PTX` entry, without decompressing payloads.
pub fn fatbin_has_ptx(data: &[u8]) -> bool {
    let slice = if data.len() >= 4 && read_u32_le(data, 0).ok() == Some(FATBIN_WRAPPER_MAGIC) {
        match find_fatbin_magic(data) {
            Some(pos) => &data[pos..],
            None => return false,
        }
    } else {
        data
    };
    let (Ok(magic), Ok(header_size), Ok(fat_size)) = (
        read_u32_le(slice, 0),
        read_u16_le(slice, 6).map(usize::from),
        read_u64_le(slice, 8).map(|v| v as usize),
    ) else {
        return false;
    };
    if magic != FATBIN_MAGIC || header_size < 16 {
        return false;
    }
    let Some(end) = header_size.checked_add(fat_size) else {
        return false;
    };
    if end > slice.len() {
        return false;
    }
    let mut pos = header_size;
    while pos + 48 <= end {
        let Ok(kind) = read_u16_le(slice, pos) else {
            break;
        };
        let Ok(entry_hdr_size) = read_u32_le(slice, pos + 4).map(|v| v as usize) else {
            break;
        };
        let Ok(padded_payload_size) = read_u64_le(slice, pos + 8).map(|v| v as usize) else {
            break;
        };
        if entry_hdr_size < 48 {
            break;
        }
        let Some(next) = pos
            .checked_add(entry_hdr_size)
            .and_then(|s| s.checked_add(padded_payload_size))
        else {
            break;
        };
        if next > end {
            break;
        }
        if kind == FATBIN_KIND_PTX {
            return true;
        }
        pos = next;
    }
    false
}

/// Scans an ELF `.nv_fatbin` section for concatenated `0xBA55ED50` fatbin records (as produced
/// by `nvcc -dc` / `-rdc=true` device linking), extracts the best PTX module from each record
/// that carries PTX, and links them into a single PTX module via [`link_ptx_modules`].
pub fn extract_and_link_rdc_ptx_from_nv_fatbin_section(
    section: &[u8],
    prefer_arch: Option<u32>,
) -> Result<Option<String>, CompileError> {
    let magic_bytes = FATBIN_MAGIC.to_le_bytes();
    let max_ptx_arch = prefer_arch.or_else(cuda_arch_override);
    let mut ptx_modules: Vec<String> = Vec::new();
    let mut pos = 0usize;

    while pos + 16 <= section.len() {
        if section[pos..pos + 4] != magic_bytes {
            pos += 4;
            continue;
        }
        let header_size = usize::from(read_u16_le(section, pos + 6)?);
        let fat_size = read_u64_le(section, pos + 8)? as usize;
        let total = header_size.checked_add(fat_size);
        let Some(total) = total.filter(|&t| header_size >= 16 && pos + t <= section.len()) else {
            pos += 4;
            continue;
        };
        let record = &section[pos..pos + total];
        if fatbin_has_ptx(record) {
            if let Ok(ExtractedInput::FatbinPtx(ptx)) =
                extract_module_from_fatbin(record, None, false, max_ptx_arch)
            {
                ptx_modules.push(ptx);
            }
        }
        let next = pos + total;
        pos = (next + 7) & !7;
        if pos <= next && next < section.len() {
            pos = next;
        }
    }

    if ptx_modules.is_empty() {
        return Ok(None);
    }
    if ptx_modules.len() == 1 {
        return Ok(ptx_modules.pop());
    }
    Ok(Some(link_ptx_modules(&ptx_modules)?))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PtxItemKind {
    Entry,
    Func,
    Data,
    Other,
}

/// Links multiple PTX modules (from separate `nvcc -dc` compilation units) into one PTX module,
/// merging header directives, deduplicating symbol definitions, and dropping `.extern`
/// declarations satisfied by definitions in any input module.
pub fn link_ptx_modules(modules: &[String]) -> Result<String, CompileError> {
    use std::collections::HashSet;

    if modules.is_empty() {
        return Err(CompileError::InvalidFatbin(
            "cannot link empty PTX module list".to_owned(),
        ));
    }
    if modules.len() == 1 {
        return Ok(modules[0].clone());
    }

    struct PtxItem {
        is_extern: bool,
        kind: PtxItemKind,
        name: Option<String>,
        text: String,
    }

    let mut best_version: Option<(u32, u32)> = None;
    let mut best_target: Option<(u8, u32, String)> = None;
    let mut address_size: Option<u32> = None;
    let mut items: Vec<PtxItem> = Vec::new();
    let mut defined_syms: HashSet<String> = HashSet::new();

    for module in modules {
        for raw_item in split_ptx_top_level_items(module) {
            let trimmed = raw_item.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix(".version") {
                let ver_tok = rest.trim().trim_end_matches(';').trim();
                let mut parts = ver_tok.split('.');
                if let (Some(maj), Some(min)) = (
                    parts.next().and_then(|s| s.parse::<u32>().ok()),
                    parts.next().and_then(|s| s.parse::<u32>().ok()),
                ) {
                    if best_version.is_none_or(|cur| (maj, min) > cur) {
                        best_version = Some((maj, min));
                    }
                }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix(".target") {
                let tgt_tok = rest.trim().trim_end_matches(';').trim();
                let arch_str = tgt_tok
                    .split(',')
                    .next()
                    .unwrap_or(tgt_tok)
                    .trim();
                let digits = arch_str
                    .strip_prefix("sm_")
                    .or_else(|| arch_str.strip_prefix("compute_"))
                    .and_then(|s| {
                        let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
                        s[..end].parse::<u32>().ok()
                    })
                    .unwrap_or(0);
                let rank = ptx_arch_rank(digits);
                if best_target
                    .as_ref()
                    .is_none_or(|(r, d, _)| (rank, digits) > (*r, *d))
                {
                    best_target = Some((rank, digits, tgt_tok.to_owned()));
                }
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix(".address_size") {
                let tok = rest.trim().trim_end_matches(';').trim();
                if let Ok(bits) = tok.parse::<u32>() {
                    address_size = Some(address_size.map_or(bits, |cur| cur.max(bits)));
                }
                continue;
            }
            if trimmed.starts_with(".file") || trimmed.starts_with(".section") {
                continue;
            }

            let is_extern = trimmed.contains(".extern ")
                || trimmed.starts_with(".extern\t")
                || trimmed.starts_with(".extern\n");
            let has_body = ptx_item_has_func_body(trimmed);
            let kind = if trimmed.contains(".entry") {
                PtxItemKind::Entry
            } else if trimmed.contains(".func") {
                PtxItemKind::Func
            } else if trimmed.starts_with(".global")
                || trimmed.starts_with(".visible .global")
                || trimmed.starts_with(".const")
                || trimmed.starts_with(".visible .const")
                || trimmed.starts_with(".shared")
                || trimmed.starts_with(".visible .shared")
                || trimmed.starts_with(".extern .shared")
                || trimmed.starts_with(".extern .global")
                || trimmed.starts_with(".extern .const")
            {
                PtxItemKind::Data
            } else {
                PtxItemKind::Other
            };
            let is_decl_only = is_extern || (kind == PtxItemKind::Func && !has_body);
            let name = extract_ptx_item_name(trimmed, kind);
            if !is_decl_only {
                if let Some(ref sym) = name {
                    defined_syms.insert(sym.clone());
                }
            }
            items.push(PtxItem {
                is_extern: is_decl_only,
                kind,
                name,
                text: trimmed.to_owned(),
            });
        }
    }

    let mut out = String::new();
    let (vmaj, vmin) = best_version.unwrap_or((7, 0));
    out.push_str(&format!(".version {vmaj}.{vmin}\n"));
    let target_str = best_target
        .map(|(_, _, s)| s)
        .unwrap_or_else(|| "sm_80".to_owned());
    out.push_str(&format!(".target {target_str}\n"));
    out.push_str(&format!(".address_size {}\n\n", address_size.unwrap_or(64)));

    let mut emitted_defs: HashSet<String> = HashSet::new();
    let mut emitted_externs: HashSet<String> = HashSet::new();

    // Emit declarations/data first, then `.func` definitions, then `.entry` kernels.
    for pass in [
        PtxItemKind::Data,
        PtxItemKind::Other,
        PtxItemKind::Func,
        PtxItemKind::Entry,
    ] {
        for item in &items {
            if item.kind != pass {
                continue;
            }
            if item.is_extern {
                if let Some(ref sym) = item.name {
                    if defined_syms.contains(sym) || !emitted_externs.insert(sym.clone()) {
                        continue;
                    }
                }
            } else if let Some(ref sym) = item.name {
                if !emitted_defs.insert(sym.clone()) {
                    continue;
                }
            }
            out.push_str(&item.text);
            out.push_str("\n\n");
        }
    }
    Ok(out)
}

fn split_ptx_top_level_items(src: &str) -> Vec<String> {
    let bytes = src.as_bytes();
    let mut items = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_string = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == b'{' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' {
            depth = depth.saturating_sub(1);
            i += 1;
            if depth == 0 {
                let mut peek = i;
                while peek < bytes.len() && bytes[peek].is_ascii_whitespace() {
                    peek += 1;
                }
                if peek < bytes.len() && bytes[peek] == b';' {
                    i = peek + 1;
                }
                items.push(src[start..i].to_owned());
                start = i;
            }
            continue;
        }
        if depth == 0 && b == b';' {
            i += 1;
            items.push(src[start..i].to_owned());
            start = i;
            continue;
        }
        if depth == 0 && b == b'\n' {
            let chunk = src[start..i].trim();
            if chunk.starts_with(".version ")
                || chunk.starts_with(".target ")
                || chunk.starts_with(".address_size ")
            {
                items.push(chunk.to_owned());
                i += 1;
                start = i;
                continue;
            }
        }
        i += 1;
    }
    let tail = src[start..].trim();
    if !tail.is_empty() {
        items.push(tail.to_owned());
    }
    items
}

fn ptx_item_has_func_body(item: &str) -> bool {
    let bytes = item.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == b'{' {
            return true;
        }
        i += 1;
    }
    false
}

fn extract_ptx_item_name(item: &str, kind: PtxItemKind) -> Option<String> {
    let is_ident_char = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.';
    match kind {
        PtxItemKind::Entry | PtxItemKind::Func => {
            let kw = if kind == PtxItemKind::Entry {
                ".entry"
            } else {
                ".func"
            };
            let pos = item.find(kw)?;
            let mut rest = item[pos + kw.len()..].trim_start();
            // Skip optional return parameter list `(...)` on `.func`
            if rest.starts_with('(') {
                let mut depth = 0usize;
                let mut end = 0usize;
                for (idx, ch) in rest.char_indices() {
                    if ch == '(' {
                        depth += 1;
                    } else if ch == ')' {
                        depth -= 1;
                        if depth == 0 {
                            end = idx + 1;
                            break;
                        }
                    }
                }
                if end == 0 {
                    return None;
                }
                rest = rest[end..].trim_start();
            }
            let end = rest
                .find(|c: char| !is_ident_char(c))
                .unwrap_or(rest.len());
            let name = &rest[..end];
            if name.is_empty() {
                None
            } else {
                Some(name.to_owned())
            }
        }
        PtxItemKind::Data => {
            // Find the identifier immediately preceding `;`, `[`, or `=`.
            let head = item.split(&[';', '='][..]).next()?.trim();
            let before_arr = head.split('[').next()?.trim();
            let token = before_arr.split_whitespace().last()?;
            let clean = token.trim_matches(|c: char| !is_ident_char(c));
            if clean.is_empty() || clean.starts_with('.') {
                None
            } else {
                Some(clean.to_owned())
            }
        }
        PtxItemKind::Other => None,
    }
}

fn decode_utf8_ptx(raw: &[u8]) -> Result<String, CompileError> {
    let clean = match raw.iter().position(|&b| b == 0) {
        Some(nul) => &raw[..nul],
        None => raw,
    };
    let ptx = std::str::from_utf8(clean).map_err(|_| {
        CompileError::InvalidFatbin("PTX payload in fatbin is not valid UTF-8".to_owned())
    })?;
    Ok(ptx.to_owned())
}

/// Builds an uncompressed single-PTX fatbin container using publicly documented compiler ABI
/// entry offsets (e.g., Clang/LLVM offloading bundler conventions).
pub fn build_uncompressed_ptx_fatbin(ptx: &str) -> Vec<u8> {
    let mut raw = ptx.as_bytes().to_vec();
    raw.push(0);
    build_ptx_fatbin_entry(&raw, 0, raw.len())
}

/// Builds an LZ4-compressed single-PTX NVIDIA fatbin container (`flags = 0x2000`).
pub fn build_lz4_ptx_fatbin(ptx: &str) -> Vec<u8> {
    let mut raw = ptx.as_bytes().to_vec();
    raw.push(0);
    let compressed = lz4_compress_block(&raw);
    build_ptx_fatbin_entry(&compressed, FATBIN_FLAG_LZ4, raw.len())
}

/// Builds a Zlib-compressed single-PTX NVIDIA fatbin container (`flags = 0x1000`).
pub fn build_zlib_ptx_fatbin(ptx: &str) -> Vec<u8> {
    let mut raw = ptx.as_bytes().to_vec();
    raw.push(0);
    let compressed = deflate::compress_zlib(&raw);
    build_ptx_fatbin_entry(&compressed, FATBIN_FLAG_ZLIB, raw.len())
}

/// Builds a Zstandard-compressed single-PTX NVIDIA fatbin container (`flags = 0x8000`).
pub fn build_zstd_ptx_fatbin(ptx: &str) -> Vec<u8> {
    let mut raw = ptx.as_bytes().to_vec();
    raw.push(0);
    let compressed = zstd_dec::compress_zstd(&raw);
    build_ptx_fatbin_entry(&compressed, FATBIN_FLAG_ZSTD, raw.len())
}

/// Wraps an arbitrary pre-compressed payload into a single-PTX NVIDIA fatbin container.
pub fn build_compressed_ptx_fatbin_from_payload(
    compressed_payload: &[u8],
    flags: u64,
    uncompressed_size: usize,
) -> Vec<u8> {
    build_ptx_fatbin_entry(compressed_payload, flags, uncompressed_size)
}

/// Builds a multi-entry `0xBA55ED50` LZ4 fatbin holding zero or more native `EM_AMDGPU` HSACOs
/// (`FATBIN_KIND_AMDGPU_ELF = 0x414D`) plus an optional portable fallback PTX entry (`kind = 1`).
pub fn build_hybrid_fatbin(
    amdgpu_hsacos: &[(IsaTarget, Vec<u8>)],
    fallback_ptx: Option<&str>,
) -> Vec<u8> {
    let mut entries = Vec::new();
    for (target, hsaco) in amdgpu_hsacos {
        let comp = lz4_compress_block(hsaco);
        append_fatbin_entry(
            &mut entries,
            FATBIN_KIND_AMDGPU_ELF,
            target.to_elf_flags(),
            &comp,
            FATBIN_FLAG_LZ4,
            hsaco.len(),
        );
    }
    if let Some(ptx) = fallback_ptx {
        let mut raw = ptx.as_bytes().to_vec();
        raw.push(0);
        let comp = lz4_compress_block(&raw);
        append_fatbin_entry(&mut entries, FATBIN_KIND_PTX, 80, &comp, FATBIN_FLAG_LZ4, raw.len());
    }
    let mut out = Vec::with_capacity(16 + entries.len());
    out.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    out.extend_from_slice(&entries);
    out
}

fn append_fatbin_entry(
    buf: &mut Vec<u8>,
    kind: u16,
    arch_code: u32,
    payload_bytes: &[u8],
    flags: u64,
    uncompressed_size: usize,
) {
    let actual_len = payload_bytes.len();
    let pad_len = (8 - (actual_len % 8)) % 8;
    let padded_len = actual_len + pad_len;
    let entry_hdr_size = 64usize;

    let mut hdr = [0u8; 64];
    hdr[0..2].copy_from_slice(&kind.to_le_bytes());
    hdr[2..4].copy_from_slice(&1u16.to_le_bytes());
    hdr[4..8].copy_from_slice(&(entry_hdr_size as u32).to_le_bytes());
    hdr[8..16].copy_from_slice(&(padded_len as u64).to_le_bytes());
    hdr[16..20].copy_from_slice(&(actual_len as u32).to_le_bytes());
    hdr[28..32].copy_from_slice(&arch_code.to_le_bytes());
    hdr[40..48].copy_from_slice(&flags.to_le_bytes());
    hdr[56..64].copy_from_slice(&(uncompressed_size as u64).to_le_bytes());

    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(payload_bytes);
    for _ in 0..pad_len {
        buf.push(0);
    }
}

fn build_ptx_fatbin_entry(payload_bytes: &[u8], flags: u64, uncompressed_size: usize) -> Vec<u8> {
    let actual_len = payload_bytes.len();
    let mut padded = payload_bytes.to_vec();
    while !padded.len().is_multiple_of(8) {
        padded.push(0);
    }

    let entry_hdr_size = 64usize;
    let total_entry_size = entry_hdr_size + padded.len();
    let mut out = vec![0u8; 16 + total_entry_size];

    // Fatbin header (16 bytes)
    out[0..4].copy_from_slice(&FATBIN_MAGIC.to_le_bytes());
    out[4..6].copy_from_slice(&1u16.to_le_bytes()); // version
    out[6..8].copy_from_slice(&16u16.to_le_bytes()); // header_size
    out[8..16].copy_from_slice(&(total_entry_size as u64).to_le_bytes());

    // Fatbin entry header (64 bytes, publicly documented Clang/LLVM fatbin container ABI offsets)
    let e = &mut out[16..16 + entry_hdr_size];
    e[0..2].copy_from_slice(&FATBIN_KIND_PTX.to_le_bytes());
    e[2..4].copy_from_slice(&1u16.to_le_bytes()); // version
    e[4..8].copy_from_slice(&(entry_hdr_size as u32).to_le_bytes());
    e[8..16].copy_from_slice(&(padded.len() as u64).to_le_bytes()); // padded_payload_size
    e[16..20].copy_from_slice(&(actual_len as u32).to_le_bytes()); // payload_size
    e[40..48].copy_from_slice(&flags.to_le_bytes());
    e[56..64].copy_from_slice(&(uncompressed_size as u64).to_le_bytes());

    out[16 + entry_hdr_size..].copy_from_slice(&padded);
    out
}

fn find_fatbin_magic(data: &[u8]) -> Option<usize> {
    let target = FATBIN_MAGIC.to_le_bytes();
    data.windows(4).position(|w| w == target)
}

fn read_u16_le(data: &[u8], off: usize) -> Result<u16, CompileError> {
    let slice = data
        .get(off..off + 2)
        .ok_or_else(|| CompileError::InvalidFatbin("truncated u16".to_owned()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(data: &[u8], off: usize) -> Result<u32, CompileError> {
    let slice = data
        .get(off..off + 4)
        .ok_or_else(|| CompileError::InvalidFatbin("truncated u32".to_owned()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(data: &[u8], off: usize) -> Result<u64, CompileError> {
    let slice = data
        .get(off..off + 8)
        .ok_or_else(|| CompileError::InvalidFatbin("truncated u64".to_owned()))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_supported_ptx_arch_over_sm75_and_sm50() {
        let make_multi_ptx = |entries_in: &[(u32, &str)]| -> Vec<u8> {
            let mut entries = Vec::new();
            for &(arch, ptx) in entries_in {
                let mut raw = ptx.as_bytes().to_vec();
                raw.push(0);
                append_fatbin_entry(&mut entries, FATBIN_KIND_PTX, arch, &raw, 0, raw.len());
            }
            let mut out = Vec::with_capacity(16 + entries.len());
            out.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&16u16.to_le_bytes());
            out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            out.extend_from_slice(&entries);
            out
        };

        // CUDA 13.5 layout: sm_75 (m8n8k16) appears first, followed by sm_80 and sm_90.
        let cu135 = make_multi_ptx(&[
            (75, ".version 9.5\n.target sm_75\n"),
            (80, ".version 9.5\n.target sm_80\n"),
            (90, ".version 9.5\n.target sm_90\n"),
        ]);
        assert!(extract_ptx_from_fatbin(&cu135)
            .expect("cu135 extract")
            .contains(".target sm_80"));

        // CUDA 12.8 layout: sm_50 and sm_61 appear first (and stub mul_mat_f<half2>),
        // followed by sm_70, sm_75, sm_80, sm_90. Prefer sm_80 for real kernels + legalize_sm80.
        let cu128 = make_multi_ptx(&[
            (50, ".version 8.7\n.target sm_50\n"),
            (61, ".version 8.7\n.target sm_61\n"),
            (70, ".version 8.7\n.target sm_70\n"),
            (75, ".version 8.7\n.target sm_75\n"),
            (80, ".version 8.7\n.target sm_80\n"),
            (90, ".version 8.7\n.target sm_90\n"),
        ]);
        assert!(extract_ptx_from_fatbin(&cu128)
            .expect("cu128 extract")
            .contains(".target sm_80"));

        // Older layout without sm_80/sm_89 prefers sm_70 over sm_61/sm_50.
        let no_80 = make_multi_ptx(&[
            (50, ".version 8.7\n.target sm_50\n"),
            (61, ".version 8.7\n.target sm_61\n"),
            (70, ".version 8.7\n.target sm_70\n"),
        ]);
        assert!(extract_ptx_from_fatbin(&no_80)
            .expect("no_80 extract")
            .contains(".target sm_70"));

        // Single sm_75 entry still falls back cleanly when no better entry exists.
        let only_75 = make_multi_ptx(&[(75, ".version 9.5\n.target sm_75\n")]);
        assert!(extract_ptx_from_fatbin(&only_75)
            .expect("only_75 extract")
            .contains(".target sm_75"));

        // With an `AMDA_CUDA_ARCH` override, do not select a newer entry than the reported arch.
        let select = |data: &[u8], max| match extract_module_from_fatbin(data, None, false, max) {
            Ok(ExtractedInput::FatbinPtx(ptx)) => ptx,
            other => panic!("expected PTX, got {other:?}"),
        };
        assert!(select(&cu128, Some(61)).contains(".target sm_61"));
        assert!(select(&cu128, Some(80)).contains(".target sm_80"));
        assert!(select(&cu128, Some(90)).contains(".target sm_80"));
        let no_80 = make_multi_ptx(&[
            (75, ".version 9.5\n.target sm_75\n"),
            (90, ".version 9.5\n.target sm_90\n"),
        ]);
        assert!(select(&no_80, Some(89)).contains(".target sm_75"));
        assert!(select(&no_80, None).contains(".target sm_90"));
        // No entry is old enough: keep the default preference.
        assert!(select(&cu135, Some(61)).contains(".target sm_80"));
    }

    #[test]
    fn m10b_nightly_cu130_zstd_flags_0x8011_compute_120_ptx_unpacks() {
        let ptx = ".version 9.0\n.target compute_120\n.address_size 64\n.visible .entry aten_k() { ret; }\n";
        let mut raw = ptx.as_bytes().to_vec();
        raw.push(0);
        let compressed = zstd_dec::compress_zstd(&raw);
        let fatbin = build_compressed_ptx_fatbin_from_payload(&compressed, 0x8011, raw.len());
        let extracted = unpack_fatbin(&fatbin).expect("flags=0x8011 ZSTD fatbin unpacks");
        assert!(extracted.contains(".target compute_120"));
        assert!(extracted.contains("aten_k"));
    }

    #[test]
    fn rdc_fatbin_extraction_and_ptx_linking() {
        // Build a SASS-only (kind = 2, 0 PTX entries) fatbin simulating `dlink.o`.
        let mut dlink_entries = Vec::new();
        append_fatbin_entry(&mut dlink_entries, 2, 80, &[0x7f, b'E', b'L', b'F', 0, 0, 0, 0], 0, 8);
        let mut dlink_fb = Vec::with_capacity(16 + dlink_entries.len());
        dlink_fb.extend_from_slice(&FATBIN_MAGIC.to_le_bytes());
        dlink_fb.extend_from_slice(&1u16.to_le_bytes());
        dlink_fb.extend_from_slice(&16u16.to_le_bytes());
        dlink_fb.extend_from_slice(&(dlink_entries.len() as u64).to_le_bytes());
        dlink_fb.extend_from_slice(&dlink_entries);
        assert!(!fatbin_has_ptx(&dlink_fb));

        let tu_a = ".version 7.0\n.target sm_80\n.address_size 64\n\
                    .extern .func (.param .b32 rv) dev_hash(.param .b32 x);\n\
                    .visible .entry merkle_k(.param .u64 out_p) {\n\
                      .reg .b32 %r0;\n\
                      { .param .b32 p0; .param .b32 r0; st.param.b32 [p0], 7; call (r0), dev_hash, (p0); ld.param.b32 %r0, [r0]; }\n\
                      ret;\n\
                    }\n";
        let tu_b = ".version 7.5\n.target sm_80\n.address_size 64\n\
                    .visible .func (.param .b32 rv) dev_hash(.param .b32 x) {\n\
                      .reg .b32 %r0;\n\
                      ld.param.b32 %r0, [x];\n\
                      add.u32 %r0, %r0, 1;\n\
                      st.param.b32 [rv], %r0;\n\
                      ret;\n\
                    }\n";
        let fb_a = build_uncompressed_ptx_fatbin(tu_a);
        let fb_b = build_lz4_ptx_fatbin(tu_b);
        assert!(fatbin_has_ptx(&fb_a));
        assert!(fatbin_has_ptx(&fb_b));

        // Concatenate as `.nv_fatbin` section (8-byte padded between records).
        let mut nv_fatbin = Vec::new();
        for rec in [&dlink_fb, &fb_a, &fb_b] {
            nv_fatbin.extend_from_slice(rec);
            while nv_fatbin.len() % 8 != 0 {
                nv_fatbin.push(0);
            }
        }

        let linked = extract_and_link_rdc_ptx_from_nv_fatbin_section(&nv_fatbin, None)
            .expect("rdc extract")
            .expect("should yield linked PTX");
        assert_eq!(linked.matches(".version ").count(), 1, "linked:\n{linked}");
        assert!(linked.contains(".version 7.5"), "should pick highest version:\n{linked}");
        assert_eq!(linked.matches(".target ").count(), 1, "linked:\n{linked}");
        assert_eq!(linked.matches(".address_size ").count(), 1, "linked:\n{linked}");
        assert!(!linked.contains(".extern .func"), "resolved extern should be dropped:\n{linked}");
        assert!(linked.contains(".visible .func"), "should keep helper definition:\n{linked}");
        assert!(linked.contains(".visible .entry merkle_k"), "should keep kernel entry:\n{linked}");
    }
}
