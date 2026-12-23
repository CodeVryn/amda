//! Native gfx1201 prefill entry points. Only exact, validated GGML launch
//! layouts can reuse their packed argument block. All other launches use PTX.
use crate::{Context, KernelFunction, LoadedModule};
use amda_compiler::ggml_prefill::Module;
use amda_elf::{IsaTarget, KernelMetadata};
use std::sync::OnceLock;

const Q: &str = "_Z21rms_norm_mul_rope_f32ILi64ELb0EfLb1EEvPKfPT1_iiillllllfS1_lll5uint3S4_S4_S4_iPKifff14rope_corr_dimsfS1_14mrope_sectionsPKlibbb";
const K: &str = "_Z21rms_norm_mul_rope_f32ILi64ELb0E6__halfLb1EEvPKfPT1_iiillllllfS2_lll5uint3S5_S5_S5_iPKifff14rope_corr_dimsfS2_14mrope_sectionsPKlibbb";

/// One loaded object per module and device context. Q and K share an object.
#[derive(Default)]
pub(crate) struct Tables {
    modules: [OnceLock<Option<LoadedModule>>; Module::ALL.len()],
}

impl Tables {
    pub fn get(&self, ctx: &Context, module: Module, symbol: &str) -> Option<&KernelFunction> {
        if !amda_compiler::aot_enabled() {
            return None;
        }
        self.modules[module as usize]
            .get_or_init(|| {
                let image = module.lookup(ctx.device_info().isa)?;
                ctx.load_module(&image).ok()
            })
            .as_ref()?
            .kernels
            .get(symbol)
    }

    pub fn attention_loaded(&self) -> bool {
        matches!(
            self.modules[Module::MaskedAttention as usize].get(),
            Some(Some(_))
        )
    }

    pub fn unload(self, ctx: &Context) {
        for slot in self.modules {
            if let Some(Some(module)) = slot.into_inner() {
                let _ = ctx.unload_module(module);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Spec {
    pub module: Module,
    pub symbol: &'static str,
    pub grid: [u32; 3],
    pub block: [u32; 3],
}

fn layout(meta: &KernelMetadata, sizes: &[u32]) -> bool {
    let mut offset = 0u32;
    meta.args.len() == sizes.len()
        && meta.args.iter().zip(sizes).all(|(arg, &size)| {
            // The two-float rope_corr_dims at offset 196 is only 4-byte aligned.
            let align = match size {
                8 if offset == 196 => 4,
                1 => 1,
                4 | 12 | 16 => 4,
                _ => 8,
            };
            offset = offset.next_multiple_of(align);
            let ok = arg.size == size && arg.offset == offset;
            offset += size;
            ok
        })
}

struct Args<'a>(&'a [u8]);
impl Args<'_> {
    fn word(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.0[off..off + 4].try_into().unwrap())
    }
    fn wide(&self, off: usize) -> u64 {
        u64::from_le_bytes(self.0[off..off + 8].try_into().unwrap())
    }
}

fn rotary(a: &Args<'_>, key: bool, grid: [u32; 3], block: [u32; 3]) -> bool {
    // Single sample, NeoX pairs, 128 rotary dimensions, broadcast weights.
    // Q can alias X. K writes one row per token using 64-bit row indices.
    let rows = a.word(20);
    let heads = grid[0];
    let theta = f32::from_bits(a.word(204));
    if block != [64, 1, 1]
        || grid[1] != rows
        || grid[2] != 1
        || !(16..=65535).contains(&rows)
        || a.word(16) != 128
        || a.word(24) != 1
        || a.word(168) != 128
        || a.0[244..247] != [1, 0, 0]
        || a.word(188) != 0
        || a.wide(208) != 0
        || !theta.is_finite()
        || theta <= 0.0
        || !(1..=256).contains(&heads)
        || a.wide(32) != 128
        || a.wide(56) != 128
        || a.wide(40) != u64::from(heads) * 128
        || a.wide(64) != u64::from(heads) * 128
        || ![0, 8, 88, 176].iter().all(|&off| a.wide(off) != 0)
        || a.0[120..168].chunks_exact(12).enumerate().any(|(i, div)| {
            let expected = if i == 0 { [1u32, 7, 128] } else { [1, 0, 1] };
            div.chunks_exact(4)
                .zip(expected)
                .any(|(v, x)| v != x.to_le_bytes())
        })
    {
        return false;
    }
    if key {
        a.wide(232) != 0 && a.word(240) >= heads * 128 && a.word(240) <= i32::MAX as u32
    } else {
        a.wide(232) == 0 && a.word(240) == 0
    }
}

pub const ATTENTION: &str = "_Z18flash_attn_ext_f16ILi128ELi128ELi32ELi2ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
pub const ATTENTION4: &str = "_Z18flash_attn_ext_f16ILi128ELi128ELi16ELi4ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";

/// Parameter widths for the specific GGML half KV, no-bias template.
pub const FA_WIDTHS: [u32; 39] = [
    8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 4, 4,
    8, 4, 4, 4, 4, 8, 8, 40,
];

/// Validate the public PTX parameter layout before attempting a direct launch.
/// Reject static shared storage to keep the dynamic shared memory limit unchanged.
pub fn registered_attention(image: &[u8], name: &str) -> bool {
    use amda_compiler::fatbin::{inspect_module_bytes, ExtractedInput};
    if !matches!(name, ATTENTION | ATTENTION4) {
        return false;
    }
    let Ok(ExtractedInput::FatbinPtx(src)) = inspect_module_bytes(image) else {
        return false;
    };
    let Ok(module) = amda_compiler::parse_ptx(&src) else {
        return false;
    };
    let Some(k) = module.kernels.iter().find(|k| k.name == name) else {
        return false;
    };
    module.address_size == 64
        && module.target == "sm_80"
        && k.maxntid
            .or(k.reqntid)
            .is_some_and(|v| v.into_iter().try_fold(1u32, u32::checked_mul) == Some(128))
        && module
            .shared_decls
            .iter()
            .chain(&k.shared_decls)
            .all(|d| d.is_extern)
        && k.params.len() == FA_WIDTHS.len()
        && k.params.iter().zip(FA_WIDTHS).all(|(p, n)| {
            let align = if matches!(n, 4 | 12) { 4 } else { 8 };
            p.ty.byte_size().checked_mul(p.count) == Some(n)
                && p.align.is_none_or(|declared| declared == align)
        })
}

#[derive(Debug)]
pub(crate) struct UniformFixup {
    pub dst: u64,
    pub parts: u64,
    pub grid: [u32; 3],
}

impl UniformFixup {
    pub fn matches(&self, ptrs: Option<(u64, u64)>, grid: [u32; 3], block: [u32; 3]) -> bool {
        ptrs == Some((self.dst, self.parts)) && grid == self.grid && block == [128, 1, 1]
    }
}

type DirectLaunch = (Spec, Option<(u64, u64)>);

/// Direct CUDA launches can substitute a complete attention calculation
/// for a uniform stream-K launch. Return the expected fixup buffer pair.
pub(crate) fn direct(
    gqa4: bool,
    raw: &[u8; 256],
    grid: [u32; 3],
    block: [u32; 3],
) -> Option<DirectLaunch> {
    let a = Args(raw);
    // 32x2 and 16x4 cover the same tile count on whole multiples of 32.
    if gqa4 && (a.word(140) == 0 || !(a.word(112) / a.word(140)).is_multiple_of(4)) {
        return None;
    }
    let partials = a.wide(64);
    if partials == 0 {
        return attention(&a, grid, block).map(|s| (s, None));
    }
    let tiles = (a.word(108) / 32).checked_mul(a.word(112) / 2)?;
    if tiles == 0 || grid[0] <= tiles || !grid[0].is_multiple_of(tiles) {
        return None;
    }
    // Only an integral number of blocks per output tile uses uniform fixup.
    let mut whole = *raw;
    whole[64..72].fill(0);
    let spec = attention(&Args(&whole), [tiles, grid[1], grid[2]], block)?;
    Some((spec, Some((a.wide(56), partials))))
}

fn attention(a: &Args<'_>, grid: [u32; 3], block: [u32; 3]) -> Option<Spec> {
    let (rows, heads, keys, groups) = (a.word(108), a.word(112), a.word(136), a.word(140));
    // Require whole output tiles. A split stream-K launch would require
    // emulating or suppressing its matching fixup. Leave that pair intact.
    if block != [32, 4, 1]
        || grid[1..] != [1, 1]
        || !(32..=65504).contains(&rows)
        || !rows.is_multiple_of(32)
        || !(1..=256).contains(&heads)
        || !(1..=heads).contains(&groups)
        || !heads.is_multiple_of(groups)
        || !(heads / groups).is_multiple_of(2)
        || grid[0] == 0
        || !((rows / 32) * (heads / 2)).is_multiple_of(grid[0])
        || !(16..=65536).contains(&keys)
        || !keys.is_multiple_of(16)
        || ![0, 8, 16, 24, 56].iter().all(|&i| a.wide(i) != 0)
        || [32, 40, 48, 64, 216, 224, 232, 240, 248]
            .iter()
            .any(|&i| a.wide(i) != 0)
        || !f32::from_bits(a.word(72)).is_finite()
        || a.word(76) != 0
        || a.word(92) != 0
        || a.word(96) != 128
        || a.word(132) != 128
        || a.word(116) != 1
        || a.word(144) != 1
        || a.word(184) < rows
        || a.word(188) != 1
        || a.word(192) != 1
        || a.word(196) < keys
        || a.word(196) > i32::MAX as u32
        || [120, 124, 148, 152, 168, 172]
            .iter()
            .any(|&i| !(64..=i32::MAX as u32).contains(&a.word(i)))
    {
        return None;
    }
    Some(Spec {
        module: Module::MaskedAttention,
        symbol: "amda_ggml_wmma128",
        grid: [rows / 16, heads, 1],
        block: [32, 1, 1],
    })
}

pub(crate) fn select(
    isa: IsaTarget,
    meta: &KernelMetadata,
    raw: &[u8],
    grid: [u32; 3],
    block: [u32; 3],
) -> Option<Spec> {
    if isa != IsaTarget::Gfx1201 {
        return None;
    }
    let a = Args(raw);
    match meta.name.as_str() {
        Q | K
            if raw.len() == 248
                && layout(
                    meta,
                    &[
                        8, 8, 4, 4, 4, 8, 8, 8, 8, 8, 8, 4, 8, 8, 8, 8, 12, 12, 12, 12, 4, 8, 4, 4,
                        4, 8, 4, 8, 16, 8, 4, 1, 1, 1,
                    ],
                ) =>
        {
            let key = meta.name == K;
            if !rotary(&a, key, grid, block)
                || std::env::var_os("AMDA_DISABLE_NATIVE_ROTARY").is_some()
            {
                return None;
            }
            Some(Spec {
                module: Module::Rotary,
                symbol: if key {
                    "amda_rotary_key"
                } else {
                    "amda_rotary_query"
                },
                grid,
                block: [32, 1, 1],
            })
        }
        ATTENTION
            if raw.len() == 256
                && layout(meta, &FA_WIDTHS)
                && std::env::var("AMDA_DISABLE_NATIVE_FATTN").as_deref() != Ok("1") =>
        {
            attention(&a, grid, block)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotary_accepts_only_supported_prefill() {
        let mut b = [0u8; 248];
        for (off, x) in [
            (0, 1u32),
            (8, 1),
            (16, 128),
            (20, 512),
            (24, 1),
            (32, 128),
            (40, 2048),
            (56, 128),
            (64, 2048),
            (88, 1),
            (120, 1),
            (124, 7),
            (128, 128),
            (132, 1),
            (140, 1),
            (144, 1),
            (152, 1),
            (156, 1),
            (164, 1),
            (168, 128),
            (176, 1),
            (204, 0.8f32.to_bits()),
            (244, 1),
        ] {
            b[off..off + 4].copy_from_slice(&x.to_le_bytes());
        }
        let ok = |bytes: &[u8], key| rotary(&Args(bytes), key, [16, 512, 1], [64, 1, 1]);
        assert!(ok(&b, false));
        assert!(!ok(&b, true));
        for i in [20, 24, 32, 40, 56, 64, 128, 168, 188, 208, 232, 244, 245] {
            let mut bad = b;
            bad[i] ^= 1;
            assert!(!ok(&bad, false));
        }
        b[232] = 1;
        b[240..244].copy_from_slice(&2048u32.to_le_bytes());
        assert!(ok(&b, true));
        assert!(!ok(&b, false));
        assert!(!rotary(&Args(&b), true, [16, 1, 1], [64, 1, 1]));
        b[204..208].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(!ok(&b, true));
    }

    #[test]
    fn dense_gqa_requires_whole_tiles_and_a_plain_mask() {
        let mut raw = [0u8; 256];
        for (i, x) in [
            (0, 1u32),
            (8, 1),
            (16, 1),
            (24, 1),
            (56, 1),
            (96, 128),
            (108, 512),
            (112, 16),
            (116, 1),
            (120, 1024),
            (124, 64),
            (132, 128),
            (136, 2048),
            (140, 8),
            (144, 1),
            (148, 512),
            (152, 64),
            (168, 512),
            (172, 64),
            (184, 512),
            (188, 1),
            (192, 1),
            (196, 2048),
        ] {
            raw[i..i + 4].copy_from_slice(&x.to_le_bytes());
        }
        let select = |b: &[u8], x| attention(&Args(b), [x, 1, 1], [32, 4, 1]);
        // 512 / 32 * 16 / 2 = 128 output tiles, while the stream-K
        // scheduler may assign fewer blocks without splitting a tile.
        assert_eq!(select(&raw, 128).unwrap().grid, [32, 16, 1]);
        assert!(select(&raw, 0).is_none());
        assert!(select(&raw, 63).is_none());
        assert!(attention(&Args(&raw), [128, 2, 1], [32, 4, 1]).is_none());
        assert!(attention(&Args(&raw), [128, 1, 1], [64, 2, 1]).is_none());
        assert!(select(&raw, 256).is_none());
        assert!(direct(true, &raw, [64, 1, 1], [32, 4, 1]).is_none());
        let mut grouped = raw;
        grouped[112] = 32;
        assert_eq!(
            direct(true, &grouped, [64, 1, 1], [32, 4, 1])
                .unwrap()
                .0
                .grid,
            [32, 32, 1]
        );
        let mut split = raw;
        split[64] = 3;
        assert!(direct(false, &split, [64, 1, 1], [32, 4, 1]).is_none());
        assert!(direct(false, &split, [150, 1, 1], [32, 4, 1]).is_none());
        assert_eq!(
            direct(false, &split, [256, 1, 1], [32, 4, 1]).unwrap().1,
            Some((1, 3))
        );
        for off in [
            24, 32, 40, 48, 64, 76, 92, 96, 108, 116, 136, 140, 188, 192, 216,
        ] {
            let mut bad = raw;
            bad[off] ^= 1;
            assert!(select(&bad, 128).is_none(), "{off}");
        }
    }

    #[test]
    fn uniform_fixup_checks_both_pointers_and_geometry() {
        let expected = UniformFixup {
            dst: 10,
            parts: 20,
            grid: [32, 32, 2],
        };
        let grid = [32, 32, 2];
        let block = [128, 1, 1];
        assert!(expected.matches(Some((10, 20)), grid, block));
        assert!(!expected.matches(Some((11, 20)), grid, block));
        assert!(!expected.matches(Some((10, 21)), grid, block));
        assert!(!expected.matches(None, grid, block));
        assert!(!expected.matches(Some((10, 20)), [31, 32, 2], block));
        assert!(!expected.matches(Some((10, 20)), [32, 16, 4], block));
        assert!(!expected.matches(Some((10, 20)), grid, [64, 1, 1]));
    }

    #[test]
    fn registration_rejects_unverified_bytes() {
        assert!(!registered_attention(b"invalid fatbin", ATTENTION));
        assert!(!registered_attention(b"", ATTENTION4));
        assert!(!registered_attention(b"", "another_entry"));
    }
}
