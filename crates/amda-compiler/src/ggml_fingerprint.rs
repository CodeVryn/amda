//! Structural `IrKernel` + generic Itanium template fingerprinter (`ArgBindingMap`) for
//! upstream `llama.cpp` / `ggml-cuda` PTX kernels (`rms_norm_f32`, `mul_mat_vec_q`,
//! `mul_mat_q`, `flash_attn_tile`, `quantize_q8_1`).
//!
//! Decouples AMDA graph interception and fusion from fragile exact mangled string prefixes
//! and fixed trailing parameter counts across `llama.cpp` revisions.

use crate::attention::ParsedGgmlFattnTileSymbol;
use crate::ir::{AddressSpace, IrKernel, IrOp, UnaryMathOp};
use crate::mmq::ParsedGgmlMmqSymbol;
use crate::q4_gemv::{GgmlMmQuantType, GgmlMmvqAbi, ParsedGgmlMmvqSymbol};
use amda_elf::{KernelMetadata, ValueKind};

/// Parsed token inside an Itanium C++ template parameter list (`I...E`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItaniumTemplateArg {
    /// Integer literal template value (`Li1024E`, `Li-1E`).
    Int(i64),
    /// Boolean template value (`Lb0E` / `Lb1E`).
    Bool(bool),
    /// Enum literal template value (`L9ggml_type2E` -> type="ggml_type", val=2).
    EnumLiteral { enum_name: String, val: i64 },
    /// Substitution enum literal (`LS0_1E` -> val=1).
    SubstLiteral { subst_idx: u32, val: i64 },
    /// Type name or compound type token (e.g., `"f"`, `"block_q8_1"`, `"PKf"`).
    TypeName(String),
}

impl ItaniumTemplateArg {
    /// Returns the integer/enum payload when this token encodes a compile-time constant.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) | Self::EnumLiteral { val: v, .. } | Self::SubstLiteral { val: v, .. } => {
                Some(*v)
            }
            Self::Bool(b) => Some(i64::from(*b)),
            Self::TypeName(_) => None,
        }
    }

    /// Returns `Some(bool)` when this token is `Lb0E`/`Lb1E`.
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Returns `Some(i64)` when this token is an enum or integer literal (excluding `Bool`).
    pub const fn as_enum_val(&self) -> Option<i64> {
        match self {
            Self::EnumLiteral { val, .. } | Self::SubstLiteral { val, .. } | Self::Int(val) => {
                Some(*val)
            }
            Self::Bool(_) | Self::TypeName(_) => None,
        }
    }
}

/// Decoded Itanium C++ mangled template function header (`_Z<len><base_name>I<args>E...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItaniumTemplateInfo {
    /// Unmangled base identifier (e.g. `"rms_norm_f32"`, `"mul_mat_vec_q"`).
    pub base_name: String,
    /// Ordered template arguments parsed inside the top-level `I...E`.
    pub template_args: Vec<ItaniumTemplateArg>,
    /// Remaining function-parameter encoding after the closing `E`.
    pub fn_params_mangled: String,
}

fn parse_unsigned_digits(s: &str) -> Option<(usize, &str)> {
    let n = s.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    let val: usize = s[..n].parse().ok()?;
    Some((val, &s[n..]))
}

fn parse_signed_i64(s: &str) -> Option<(i64, &str)> {
    let (neg, rest) = if let Some(after_n) = s.strip_prefix('n') {
        (true, after_n)
    } else {
        (false, s)
    };
    let n = rest.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    let mag: i64 = rest[..n].parse().ok()?;
    let val = if neg { mag.checked_neg()? } else { mag };
    Some((val, &rest[n..]))
}

fn parse_len_ident(s: &str) -> Option<(&str, &str)> {
    let (len, rest) = parse_unsigned_digits(s)?;
    if rest.len() < len {
        return None;
    }
    Some((&rest[..len], &rest[len..]))
}

fn parse_subst_ref(s: &str) -> Option<(u32, &str)> {
    // `S_` => index 0; `S<base36>_` => index + 1.
    let rest = s.strip_prefix('S')?;
    if let Some(after) = rest.strip_prefix('_') {
        return Some((0, after));
    }
    let end = rest.find('_')?;
    let code = &rest[..end];
    if code.is_empty() {
        return Some((0, &rest[end + 1..]));
    }
    let val = u32::from_str_radix(code, 36).ok()?;
    Some((val + 1, &rest[end + 1..]))
}

fn skip_compound_type(mut s: &str) -> Option<(String, &str)> {
    let orig = s;
    let mut depth = 0usize;
    loop {
        if s.starts_with('P') || s.starts_with('K') || s.starts_with('R') || s.starts_with('V') {
            s = &s[1..];
            continue;
        }
        if let Some(after_len) = s.as_bytes().first().filter(|b| b.is_ascii_digit()) {
            let _ = after_len;
            let (ident, rem) = parse_len_ident(s)?;
            if let Some(after_i) = rem.strip_prefix('I') {
                depth += 1;
                s = after_i;
                let mut guard = 0usize;
                while depth > 0 && !s.is_empty() && guard < 128 {
                    guard += 1;
                    if let Some(after_e) = s.strip_prefix('E') {
                        depth -= 1;
                        s = after_e;
                    } else if s.starts_with('L') {
                        let (_, rem_lit) = parse_template_arg(s)?;
                        s = rem_lit;
                    } else {
                        let (_, rem_ty) = skip_compound_type(s)?;
                        s = rem_ty;
                    }
                }
                let consumed = orig.len() - s.len();
                return Some((orig[..consumed].to_owned(), s));
            }
            if depth == 0 {
                return Some((ident.to_owned(), rem));
            }
            let consumed = orig.len() - rem.len();
            return Some((orig[..consumed].to_owned(), rem));
        }
        if s.starts_with('S') {
            let (_, rem) = parse_subst_ref(s)?;
            let consumed = orig.len() - rem.len();
            return Some((orig[..consumed].to_owned(), rem));
        }
        // Single-char builtin type (`v`, `f`, `d`, `i`, `j`, `l`, `m`, `c`, `h`, `t`, `s`, `a`, `b`)
        let ch = s.chars().next()?;
        let rem = &s[ch.len_utf8()..];
        let consumed = orig.len() - rem.len();
        return Some((orig[..consumed].to_owned(), rem));
    }
}

fn parse_template_arg(s: &str) -> Option<(ItaniumTemplateArg, &str)> {
    if let Some(body) = s.strip_prefix('L') {
        if let Some(after_b) = body.strip_prefix('b') {
            let val = match after_b.as_bytes().first().copied() {
                Some(b'0') => false,
                Some(b'1') => true,
                _ => return None,
            };
            let rem = after_b.get(1..)?.strip_prefix('E')?;
            return Some((ItaniumTemplateArg::Bool(val), rem));
        }
        if let Some(after_i) = body.strip_prefix("i").or_else(|| body.strip_prefix("j"))
            .or_else(|| body.strip_prefix("l"))
            .or_else(|| body.strip_prefix("m"))
            .or_else(|| body.strip_prefix("x"))
            .or_else(|| body.strip_prefix("y"))
        {
            let (val, rem) = parse_signed_i64(after_i)?;
            let rem = rem.strip_prefix('E')?;
            return Some((ItaniumTemplateArg::Int(val), rem));
        }
        if body.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            let (enum_name, after_name) = parse_len_ident(body)?;
            let (val, rem) = parse_signed_i64(after_name)?;
            let rem = rem.strip_prefix('E')?;
            return Some((
                ItaniumTemplateArg::EnumLiteral {
                    enum_name: enum_name.to_owned(),
                    val,
                },
                rem,
            ));
        }
        if body.starts_with('S') {
            let (subst_idx, after_subst) = parse_subst_ref(body)?;
            let (val, rem) = parse_signed_i64(after_subst)?;
            let rem = rem.strip_prefix('E')?;
            return Some((ItaniumTemplateArg::SubstLiteral { subst_idx, val }, rem));
        }
        // Generic `L<type><digits>E`: consume until matching `E`.
        if let Some(end_e) = body.find('E') {
            return Some((
                ItaniumTemplateArg::TypeName(body[..end_e].to_owned()),
                &body[end_e + 1..],
            ));
        }
        return None;
    }
    let (ty, rem) = skip_compound_type(s)?;
    Some((ItaniumTemplateArg::TypeName(ty), rem))
}

/// Parses an Itanium-mangled C++ template kernel name (`_Z<len><name>I...E...`).
pub fn parse_itanium_template(name: &str) -> Option<ItaniumTemplateInfo> {
    let rest = name.strip_prefix("_Z")?;
    let (base_name, after_base) = parse_len_ident(rest)?;
    let mut cursor = after_base.strip_prefix('I')?;
    let mut template_args = Vec::new();
    while !cursor.is_empty() && !cursor.starts_with('E') {
        let (arg, next) = parse_template_arg(cursor)?;
        template_args.push(arg);
        cursor = next;
    }
    let fn_params_mangled = cursor.strip_prefix('E')?.to_owned();
    Some(ItaniumTemplateInfo {
        base_name: base_name.to_owned(),
        template_args,
        fn_params_mangled,
    })
}

/// Verified argument binding map for `rms_norm_f32` (with optional fused `convert_dst<block_q8_1>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RmsNormArgMap {
    pub x_idx: usize,
    pub dst_idx: usize,
    pub ncols_idx: usize,
    pub nchannels_idx: usize,
    pub nsamples_idx: usize,
    pub stride_row_idx: usize,
    pub eps_idx: usize,
    pub mul_ptr_idx: usize,
    pub mul_stride_row_idx: usize,
    pub mul_ncols_u3_idx: usize,
    pub mul_nrows_u3_idx: usize,
    pub add_ptr_idx: usize,
    pub add_stride_row_idx: usize,
    pub add_ncols_u3_idx: usize,
    pub add_nrows_u3_idx: usize,
    pub scale_out_idx: usize,
    pub convert_dst_idx: Option<usize>,
    pub do_mul: bool,
    pub do_add: bool,
    pub do_scale: bool,
}

/// Structural fingerprinter for `ggml-cuda` `rms_norm_f32` kernels.
///
/// Works with exact or extended trailing template parameters (e.g. `rms_norm_f32<1024, 4, ...>`),
/// AND via `IrKernel` body structure (`Rsqrt` + warp/shared reduction + `4 x 12B uint3` fastdiv blocks)
/// if symbol mangling changes completely.
pub fn fingerprint_ggml_rms_norm_f32(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<RmsNormArgMap> {
    let a = &meta.args;
    if a.len() < 26 {
        return None;
    }

    let (mut do_mul, mut do_add, mut do_scale, mut expect_convert) = (false, false, false, false);
    let mut matched_name = false;

    if let Some(info) = parse_itanium_template(name) {
        if info.base_name == "rms_norm_f32" && info.template_args.len() >= 7 {
            let is_f32 = matches!(&info.template_args[0], ItaniumTemplateArg::TypeName(t) if t == "f");
            let has_bs = info.template_args[1].as_i64().is_some_and(|v| v > 0);
            let has_vpt = info.template_args[2].as_i64().is_some_and(|v| v > 0);
            let b_norm = info.template_args[3].as_bool().is_some();
            if is_f32 && has_bs && has_vpt && b_norm {
                if let (Some(m), Some(ad), Some(sc)) = (
                    info.template_args[4].as_bool(),
                    info.template_args[5].as_bool(),
                    info.template_args[6].as_bool(),
                ) {
                    do_mul = m;
                    do_add = ad;
                    do_scale = sc;
                    expect_convert = info
                        .template_args
                        .iter()
                        .skip(7)
                        .any(|t| matches!(t, ItaniumTemplateArg::TypeName(s) if s == "block_q8_1"));
                    matched_name = true;
                }
            }
        }
    }

    // Structural fallback via `IrKernel` when symbol name was stripped/renamed/altered.
    let mut k_ref: Option<&IrKernel> = None;
    if !matched_name {
        let k = ir?;
        if !ir_looks_like_rms_norm(k) {
            return None;
        }
        k_ref = Some(k);
        expect_convert = a.len() >= 27 && a.last().is_some_and(|last| last.size >= 32);
    }

    // Validate base head args and locate the two `4 x uint3(12B)` fastdiv groups dynamically
    // in case upstream adds scalar args between groups.
    if a[0].size != 8
        || a[1].size != 8
        || a[2].size != 4
        || a[3].size != 4
        || a[4].size != 4
        || a[5].size != 8
        || a[8].size != 4
    {
        return None;
    }

    // Find runs of 4 consecutive `12`-byte `uint3` fastdiv args: first group = mul dims, second = add dims.
    let mut u3_groups = Vec::new();
    let mut i = 9usize;
    while i + 3 < a.len() {
        if a[i].size == 12 && a[i + 1].size == 12 && a[i + 2].size == 12 && a[i + 3].size == 12 {
            u3_groups.push(i);
            i += 4;
        } else {
            i += 1;
        }
    }
    if u3_groups.len() < 2 {
        return None;
    }
    let mul_u3_start = u3_groups[0];
    let add_u3_start = u3_groups[1];
    if mul_u3_start < 11 || add_u3_start < mul_u3_start + 6 {
        return None;
    }
    let mul_ptr_idx = mul_u3_start - 4;
    let mul_stride_row_idx = mul_u3_start - 3;
    let mul_ncols_u3_idx = mul_u3_start;
    let mul_nrows_u3_idx = mul_u3_start + 1;

    let add_ptr_idx = add_u3_start - 4;
    let add_stride_row_idx = add_u3_start - 3;
    let add_ncols_u3_idx = add_u3_start;
    let add_nrows_u3_idx = add_u3_start + 1;

    if a[mul_ptr_idx].size != 8
        || a[mul_stride_row_idx].size != 8
        || a[add_ptr_idx].size != 8
        || a[add_stride_row_idx].size != 8
    {
        return None;
    }

    let scale_out_idx = add_u3_start + 4;
    if scale_out_idx >= a.len() || a[scale_out_idx].size != 4 {
        return None;
    }

    let convert_dst_idx = if matched_name && !expect_convert {
        None
    } else {
        a.iter()
            .enumerate()
            .skip(scale_out_idx + 1)
            .find(|(_, arg)| arg.size >= 32)
            .map(|(idx, _)| idx)
    };

    if matched_name && expect_convert && convert_dst_idx.is_none() {
        return None;
    }
    if let Some(k) = k_ref {
        // Without template booleans, check which optional parameter indices are actually loaded
        // in `IrKernel` (nvcc eliminates unused `do_mul`/`do_add`/`do_scale` param loads).
        let uses_param = |pidx: usize| -> bool {
            k.insts
                .iter()
                .any(|inst| matches!(inst.op, IrOp::LoadParam { param_idx, .. } if param_idx as usize == pidx))
        };
        do_mul = uses_param(mul_ptr_idx);
        do_add = uses_param(add_ptr_idx);
        do_scale = uses_param(scale_out_idx);
    }

    Some(RmsNormArgMap {
        x_idx: 0,
        dst_idx: 1,
        ncols_idx: 2,
        nchannels_idx: 3,
        nsamples_idx: 4,
        stride_row_idx: 5,
        eps_idx: 8,
        mul_ptr_idx,
        mul_stride_row_idx,
        mul_ncols_u3_idx,
        mul_nrows_u3_idx,
        add_ptr_idx,
        add_stride_row_idx,
        add_ncols_u3_idx,
        add_nrows_u3_idx,
        scale_out_idx,
        convert_dst_idx,
        do_mul,
        do_add,
        do_scale,
    })
}

/// Verified argument binding map for `quantize_q8_1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizeQ8ArgMap {
    pub x_idx: usize,
    pub vy_idx: usize,
    pub ne00_idx: usize,
    pub ne0_idx: usize,
    pub ne1_idx: usize,
    pub ne2_u3_idx: usize,
}

/// Structural fingerprinter for `ggml-cuda` `quantize_q8_1<float>`.
pub fn fingerprint_ggml_quantize_q8_1(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<QuantizeQ8ArgMap> {
    let a = &meta.args;
    if a.len() != 9 {
        return None;
    }
    if a[0].size != 8
        || a[1].size != 8
        || a[2].size != 8
        || a[3].size != 8
        || a[4].size != 8
        || a[5].size != 8
        || a[6].size != 8
        || a[7].size != 4
        || a[8].size != 12
    {
        return None;
    }
    let matched_name = parse_itanium_template(name).is_some_and(|info| {
        info.base_name == "quantize_q8_1"
            && matches!(info.template_args.first(), Some(ItaniumTemplateArg::TypeName(t)) if t == "f")
    });
    if !matched_name {
        let k = ir?;
        if !ir_looks_like_quantize_q8_1(k) {
            return None;
        }
    }
    Some(QuantizeQ8ArgMap {
        x_idx: 0,
        vy_idx: 1,
        ne00_idx: 2,
        ne0_idx: 6,
        ne1_idx: 7,
        ne2_u3_idx: 8,
    })
}

/// Structural + generic Itanium fingerprinter for `mul_mat_vec_q` (`ncols_dst == 1`).
pub fn fingerprint_ggml_mmvq(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<ParsedGgmlMmvqSymbol> {
    let a = &meta.args;
    if let Some(info) = parse_itanium_template(name) {
        if info.base_name == "mul_mat_vec_q" && info.template_args.len() >= 2 {
            let type_id = u32::try_from(info.template_args[0].as_i64()?).ok()?;
            let qtype = GgmlMmQuantType::from_ggml_type_id(type_id)?;
            let ncols_dst = info.template_args[1].as_i64()?;
            if ncols_dst != 1 {
                return None;
            }
            if info.template_args.len() == 2 && a.len() == 7 {
                let sizes_ok = a[0..3].iter().all(|x| x.size == 8)
                    && a[3..7].iter().all(|x| x.size == 4);
                return sizes_ok.then_some(ParsedGgmlMmvqSymbol {
                    qtype,
                    abi: GgmlMmvqAbi::V1B5062,
                });
            }
            if info.template_args.len() >= 3 {
                let has_fusion = info.template_args[2].as_bool()?;
                let small_k = info
                    .template_args
                    .get(3)
                    .and_then(ItaniumTemplateArg::as_bool)
                    .unwrap_or(false);
                if let Some(abi) = classify_mmvq_master_abi(meta, has_fusion, small_k) {
                    return Some(ParsedGgmlMmvqSymbol { qtype, abi });
                }
            }
        }
    }

    // Structural `IrKernel` fallback: matches even when symbol mangling/name is completely different.
    let k = ir?;
    let qtype = infer_qtype_from_ir_and_name(name, k)?;
    if ir_looks_like_mmvq(k, meta) {
        if let Some(abi) = classify_mmvq_master_abi(meta, true, false) {
            return Some(ParsedGgmlMmvqSymbol { qtype, abi });
        }
    }
    None
}

fn classify_mmvq_master_abi(
    meta: &KernelMetadata,
    has_fusion: bool,
    small_k: bool,
) -> Option<GgmlMmvqAbi> {
    let a = &meta.args;
    let common_head_ok = a.len() >= 19
        && a[0].size == 8
        && a[1].size == 8
        && a[2].size == 8
        && a[3].size >= 76
        && a[4].size == 8;
    if !common_head_ok {
        return None;
    }
    let check_nch_tail = |nch_base: usize| -> bool {
        a.len() >= nch_base + 13
            && a[nch_base].size == 12
            && a[nch_base + 1].size == 4
            && a[nch_base + 2].size == 4
            && a[nch_base + 3].size == 4
            && a[nch_base + 4].size == 12
            && a[nch_base + 5].size == 4
            && a[nch_base + 6].size == 4
            && a[nch_base + 7].size == 4
            && a[nch_base + 8].size == 12
            && a[nch_base + 9].size == 4
            && a[nch_base + 10].size == 4
            && a[nch_base + 11].size == 4
            && a[nch_base + 12].size == 4
    };
    if a.len() == 19 && a[5].size == 4 && check_nch_tail(6) {
        return Some(GgmlMmvqAbi::V2Master {
            has_fusion,
            small_k,
        });
    }
    if a.len() >= 20 && a[5].size == 4 && a[6].size == 4 && check_nch_tail(7) {
        return Some(GgmlMmvqAbi::V3Master {
            has_fusion,
            small_k,
        });
    }
    // `b13603+`: `type_dst` (a[5]), `ncols_x` (a[6]), `nrows_dst` (a[7]), `nchannels_y..` (a[8..]).
    if a.len() >= 21 && a[5].size == 4 && a[6].size == 4 && a[7].size == 4 && check_nch_tail(8) {
        return Some(GgmlMmvqAbi::V4Master {
            has_fusion,
            small_k,
        });
    }
    None
}

/// Parsed template specialization metadata for `ggml-cuda` `mul_mat_q_few`
/// (`mmq-few.cu:735`, `<ggml_type type, int ncg, int nmt, bool has_ids, bool fp4>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedGgmlMmqFewSymbol {
    pub qtype: GgmlMmQuantType,
    pub ncg: u32,
    pub nmt: u32,
    pub has_ids: bool,
}

/// Fingerprinter for `ggml-cuda` `mul_mat_q_few<type, ncg, nmt, has_ids, fp4>` (`19` args, `120` B).
pub fn fingerprint_ggml_mmq_few(
    name: &str,
    meta: &KernelMetadata,
) -> Option<ParsedGgmlMmqFewSymbol> {
    const EXPECTED_SIZES: [u32; 19] = [
        8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8, 4,
    ];
    if meta.args.len() != EXPECTED_SIZES.len()
        || !meta
            .args
            .iter()
            .zip(EXPECTED_SIZES)
            .all(|(arg, sz)| arg.size == sz)
    {
        return None;
    }
    let info = parse_itanium_template(name)?;
    if info.base_name != "mul_mat_q_few" || info.template_args.len() < 5 {
        return None;
    }
    let t = &info.template_args;
    let type_id = u32::try_from(t[0].as_enum_val()?).ok()?;
    let qtype = GgmlMmQuantType::from_ggml_type_id(type_id)?;
    if !matches!(
        qtype,
        GgmlMmQuantType::Q8_0
            | GgmlMmQuantType::Q4K
            | GgmlMmQuantType::Q5K
            | GgmlMmQuantType::Q6K
            | GgmlMmQuantType::Iq4Xs
    ) {
        return None;
    }
    let ncg = u32::try_from(t[1].as_i64()?).ok()?;
    let nmt = u32::try_from(t[2].as_i64()?).ok()?;
    if !(1..=3).contains(&ncg) || !(1..=2).contains(&nmt) {
        return None;
    }
    let has_ids = t[3].as_bool()?;
    let fp4 = t[4].as_bool()?;
    if fp4 || (has_ids && (ncg != 1 || nmt != 1)) {
        return None;
    }
    Some(ParsedGgmlMmqFewSymbol {
        qtype,
        ncg,
        nmt,
        has_ids,
    })
}

/// Structural + generic Itanium fingerprinter for `mul_mat_q`.
pub fn fingerprint_ggml_mmq(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<ParsedGgmlMmqSymbol> {
    let a = &meta.args;
    if !(a.len() == 30 || (a.len() == 31 && a[30].size == 4)) {
        return None;
    }
    if !check_mmq_30_arg_sizes(a) {
        return None;
    }
    if let Some(info) = parse_itanium_template(name) {
        if info.base_name == "mul_mat_q" && info.template_args.len() >= 5 {
            let type_id = u32::try_from(info.template_args[0].as_i64()?).ok()?;
            let qtype = GgmlMmQuantType::from_ggml_type_id(type_id)?;
            let upstream_j = u32::try_from(info.template_args[1].as_i64()?).ok()?;
            let _fixup_bool = info.template_args[2].as_bool()?;
            let _prec = info.template_args[3].as_i64()?;
            let has_fusion = info.template_args[4].as_bool()?;
            return Some(ParsedGgmlMmqSymbol {
                qtype,
                upstream_j,
                has_fusion,
            });
        }
    }
    let k = ir?;
    if ir_looks_like_mmq(k) {
        let qtype = infer_qtype_from_ir_and_name(name, k)?;
        return Some(ParsedGgmlMmqSymbol {
            qtype,
            upstream_j: 1,
            has_fusion: false,
        });
    }
    None
}

fn check_mmq_30_arg_sizes(a: &[amda_elf::KernelArgMetadata]) -> bool {
    if !(a.len() == 30 || (a.len() == 31 && a[30].size == 4)) {
        return false;
    }
    if a[0..8].iter().any(|arg| arg.size != 8) {
        return false;
    }
    if a[8].size != 4
        || a[9].size != 4
        || a[10].size != 8
        || a[11].size != 8
        || a[12].size != 12
        || a[18].size != 12
        || a[19].size != 12
        || a[23].size != 12
        || a[24].size != 12
        || a[28].size != 12
        || a[29].size != 12
    {
        return false;
    }
    [13, 14, 15, 16, 17, 20, 21, 22, 25, 26, 27]
        .iter()
        .all(|&idx| a[idx].size == 4)
}

/// Structural + generic Itanium fingerprinter for `flash_attn_tile` and `flash_attn_ext_f16`.
///
/// Both upstream `llama.cpp` kernels share the exact 39-argument parameter layout
/// (`fattn-tile.cuh` and `fattn-mma-f16.cuh`). Callers must check
/// `crate::attention::is_ggml_fattn_stream_k_symbol` to handle stream-K fixup elision for
/// `flash_attn_ext_f16`.
pub fn fingerprint_ggml_fattn_tile(
    name: &str,
    meta: &KernelMetadata,
    ir: Option<&IrKernel>,
) -> Option<ParsedGgmlFattnTileSymbol> {
    let a = &meta.args;
    if a.len() < 39
        || a[0..9].iter().any(|x| x.size != 8)
        || a[16].size != 12
        || a[28].size != 8
        || a[31].size != 8
        || a[36].size != 8
        || a[37].size != 8
    {
        return None;
    }
    if let Some(info) = parse_itanium_template(name) {
        if info.base_name == "flash_attn_tile" && info.template_args.len() >= 10 {
            let dkq = u32::try_from(info.template_args[0].as_i64()?).ok()?;
            let dv = u32::try_from(info.template_args[1].as_i64()?).ok()?;
            let ncols1 = u32::try_from(info.template_args[2].as_i64()?).ok()?;
            let ncols2 = u32::try_from(info.template_args[3].as_i64()?).ok()?;
            let softcap = info.template_args[4].as_bool()?;
            let sparse = info.template_args[5].as_bool()?;
            let tk = info.template_args[6].as_i64()?;
            let tv = info.template_args[7].as_i64()?;
            let kv_rows = info.template_args[8].as_bool()?;
            let bias_idx = info.template_args[9].as_bool()?;
            if dkq != dv
                || !matches!(dkq, 64 | 128 | 256)
                || softcap
                || sparse
                || tk != 1
                || tv != 1
                || kv_rows
                || bias_idx
            {
                return None;
            }
            return Some(ParsedGgmlFattnTileSymbol {
                dkq,
                dv,
                ncols1,
                ncols2,
            });
        }
        // `flash_attn_ext_f16`:
        // - 9-arg (`b13146`–`b13603`): `<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse, type_K, type_V>`
        // - 10-arg (`master`):         `<DKQ, DV, ncols1, ncols2, use_logit_softcap, bias_indexed, V_is_K_view, use_sparse, type_K, type_V>`
        if info.base_name == "flash_attn_ext_f16" && info.template_args.len() >= 9 {
            let dkq = u32::try_from(info.template_args[0].as_i64()?).ok()?;
            let dv = u32::try_from(info.template_args[1].as_i64()?).ok()?;
            let ncols1 = u32::try_from(info.template_args[2].as_i64()?).ok()?;
            let ncols2 = u32::try_from(info.template_args[3].as_i64()?).ok()?;
            let softcap = info.template_args[4].as_bool()?;
            let (bias_idx, v_is_k_view, sparse, tk, tv) =
                if info.template_args.len() >= 10 && info.template_args[7].as_bool().is_some() {
                    (
                        info.template_args[5].as_bool()?,
                        info.template_args[6].as_bool()?,
                        info.template_args[7].as_bool()?,
                        info.template_args[8].as_enum_val()?,
                        info.template_args[9].as_enum_val()?,
                    )
                } else {
                    (
                        false,
                        info.template_args[5].as_bool()?,
                        info.template_args[6].as_bool()?,
                        info.template_args[7].as_enum_val()?,
                        info.template_args[8].as_enum_val()?,
                    )
                };
            if dkq != dv
                || !matches!(dkq, 64 | 128 | 256)
                || softcap
                || bias_idx
                || v_is_k_view
                || sparse
                || tk != 1
                || tv != 1
            {
                return None;
            }
            return Some(ParsedGgmlFattnTileSymbol {
                dkq,
                dv,
                ncols1,
                ncols2,
            });
        }
    }
    let k = ir?;
    if a.len() == 39 && ir_looks_like_fattn_tile(k) {
        return Some(ParsedGgmlFattnTileSymbol {
            dkq: 128,
            dv: 128,
            ncols1: 1,
            ncols2: 1,
        });
    }
    None
}

fn ir_looks_like_rms_norm(k: &IrKernel) -> bool {
    let mut has_rsqrt = false;
    let mut has_shfl = false;
    let mut has_global_load = false;
    let mut has_global_store = false;
    for inst in &k.insts {
        match inst.op {
            IrOp::UnaryMath {
                op: UnaryMathOp::Rsqrt,
                ..
            } => has_rsqrt = true,
            IrOp::WarpShuffle { .. } => has_shfl = true,
            IrOp::Load {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } => has_global_load = true,
            IrOp::Store {
                space: AddressSpace::Global | AddressSpace::Generic,
                ..
            } => has_global_store = true,
            _ => {}
        }
    }
    has_rsqrt && (has_shfl || k.shared_bytes > 0) && has_global_load && has_global_store
}

fn ir_looks_like_quantize_q8_1(k: &IrKernel) -> bool {
    let mut has_shfl = false;
    let mut has_rcp = false;
    for inst in &k.insts {
        match inst.op {
            IrOp::WarpShuffle { .. } => has_shfl = true,
            IrOp::UnaryMath {
                op: UnaryMathOp::Rcp,
                ..
            } => has_rcp = true,
            _ => {}
        }
    }
    has_shfl && has_rcp && !ir_looks_like_rms_norm(k)
}

fn ir_looks_like_mmvq(k: &IrKernel, meta: &KernelMetadata) -> bool {
    let has_dp4a = k
        .insts
        .iter()
        .any(|i| matches!(i.op, IrOp::Dp4a { .. } | IrOp::Bfe { .. }));
    let has_shfl = k
        .insts
        .iter()
        .any(|i| matches!(i.op, IrOp::WarpShuffle { .. }));
    let has_fusion_struct = meta.args.iter().any(|a| a.size >= 76 && a.value_kind == ValueKind::ByValue);
    has_dp4a && has_shfl && has_fusion_struct
}

fn ir_looks_like_mmq(k: &IrKernel) -> bool {
    let has_mma_or_dp4a = k
        .insts
        .iter()
        .any(|i| matches!(i.op, IrOp::Dp4a { .. } | IrOp::MmaSync { .. }));
    has_mma_or_dp4a && k.shared_bytes >= 1024
}

fn ir_looks_like_fattn_tile(k: &IrKernel) -> bool {
    let mut has_ex2 = false;
    let mut has_rcp = false;
    let mut has_shfl = false;
    for inst in &k.insts {
        match inst.op {
            IrOp::UnaryMath {
                op: UnaryMathOp::Ex2,
                ..
            } => has_ex2 = true,
            IrOp::UnaryMath {
                op: UnaryMathOp::Rcp,
                ..
            } => has_rcp = true,
            IrOp::WarpShuffle { .. } => has_shfl = true,
            _ => {}
        }
    }
    has_ex2 && has_rcp && has_shfl && k.shared_bytes >= 1024
}

fn infer_qtype_from_ir_and_name(name: &str, k: &IrKernel) -> Option<GgmlMmQuantType> {
    if name.contains("q4_0") || name.contains("type2E") {
        return Some(GgmlMmQuantType::Q4_0);
    }
    if name.contains("q4_1") || name.contains("type3E") {
        return Some(GgmlMmQuantType::Q4_1);
    }
    if name.contains("q8_0") || name.contains("type8E") {
        return Some(GgmlMmQuantType::Q8_0);
    }
    if name.contains("q4_K") || name.contains("type12E") {
        return Some(GgmlMmQuantType::Q4K);
    }
    if name.contains("q5_K") || name.contains("Q5_K") || name.contains("type13E") {
        return Some(GgmlMmQuantType::Q5K);
    }
    if name.contains("q6_K") || name.contains("type14E") {
        return Some(GgmlMmQuantType::Q6K);
    }
    if name.contains("iq4_nl") || name.contains("IQ4_NL") || name.contains("type20E") {
        return Some(GgmlMmQuantType::Iq4Nl);
    }
    if name.contains("iq4_xs") || name.contains("IQ4_XS") || name.contains("type23E") {
        return Some(GgmlMmQuantType::Iq4Xs);
    }
    // Structural hint: signed `Dp4a` without asymmetric zero-point BFE pattern -> cannot uniquely
    // distinguish Q4_0 vs Q8_0 purely from IR without byte stride constants; check stride constants.
    for inst in &k.insts {
        if let IrOp::Bin { rhs, .. } = &inst.op {
            let val = match *rhs {
                crate::ir::IrOperand::ImmU64(c) => Some(c),
                crate::ir::IrOperand::ImmI64(c) if c > 0 => Some(c as u64),
                _ => None,
            };
            if let Some(c) = val {
                match c {
                    18 => return Some(GgmlMmQuantType::Q4_0),
                    20 => return Some(GgmlMmQuantType::Q4_1),
                    34 => return Some(GgmlMmQuantType::Q8_0),
                    144 => return Some(GgmlMmQuantType::Q4K),
                    176 => return Some(GgmlMmQuantType::Q5K),
                    210 => return Some(GgmlMmQuantType::Q6K),
                    136 => return Some(GgmlMmQuantType::Iq4Xs),
                    _ => {}
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BinOp, IrOperand, IrParam, IrType, ShuffleMode, WaveMode};
    use amda_elf::KernelArgMetadata;

    fn arg(size: u32, offset: u32, is_ptr: bool) -> KernelArgMetadata {
        KernelArgMetadata {
            name: String::new(),
            offset,
            size,
            value_kind: if is_ptr {
                ValueKind::GlobalBuffer
            } else {
                ValueKind::ByValue
            },
        }
    }

    fn rms_norm_test_meta(with_convert: bool, extra_scalar_before_convert: bool) -> KernelMetadata {
        let mut off = 0u32;
        let mut args = Vec::new();
        let sizes = [
            8, 8, 4, 4, 4, 8, 8, 8, 4, // 0..8
            8, 8, 8, 8, 12, 12, 12, 12, // 9..16 (mul + 4xu3)
            8, 8, 8, 8, 12, 12, 12, 12, // 17..24 (add + 4xu3)
            4, // 25: scale
        ];
        for (i, &sz) in sizes.iter().enumerate() {
            let align = if sz >= 8 { 8 } else { 4 };
            off = off.div_ceil(align) * align;
            args.push(arg(sz, off, matches!(i, 0 | 1 | 9 | 17)));
            off += sz;
        }
        if extra_scalar_before_convert {
            args.push(arg(4, off, false));
            off += 4;
        }
        if with_convert {
            off = off.div_ceil(8) * 8;
            args.push(arg(32, off, false));
            off += 32;
        }
        KernelMetadata {
            name: "test".to_owned(),
            symbol: "test.kd".to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args,
        }
    }

    #[test]
    fn rms_norm_matches_upstream_and_future_trailing_templates() {
        let meta26 = rms_norm_test_meta(false, false);
        let sym26 = "_Z12rms_norm_f32IfLi1024ELi4ELb1ELb1ELb0ELb0EfEvPKT_PS1_iiilllfPKflll5uint3S7_S7_S7_PKT0_lllS7_S7_S7_S7_f";
        let m26 = fingerprint_ggml_rms_norm_f32(sym26, &meta26, None).expect("26-arg must match");
        assert!(m26.do_mul && !m26.do_add && !m26.do_scale && m26.convert_dst_idx.is_none());

        let meta27 = rms_norm_test_meta(true, false);
        let sym27 = "_Z12rms_norm_f32IfLi256ELi1ELb1ELb1ELb1ELb1Ef10block_q8_1EvPKT_PS1_...";
        let m27 = fingerprint_ggml_rms_norm_f32(sym27, &meta27, None).expect("27-arg must match");
        assert_eq!(m27.convert_dst_idx, Some(26));
        assert!(m27.do_scale);

        // Synthetic future version adding trailing `ELb1ELi8E` and an extra i32 param before convert_dst
        let meta28 = rms_norm_test_meta(true, true);
        let sym_future = "_Z12rms_norm_f32IfLi256ELi1ELb1ELb0ELb0ELb0Ef10block_q8_1Lb1ELi8EEv...";
        let m28 = fingerprint_ggml_rms_norm_f32(sym_future, &meta28, None).expect("future must match");
        assert_eq!(m28.convert_dst_idx, Some(27));

        // Exact live Qwen4-35B-A3B Q8_0 pp512 signatures from `prof_v27b.txt`.
        let live_1 = "_Z12rms_norm_f32IfLi512ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let live_2 = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb0ELb0ELb1EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let live_3 = "_Z12rms_norm_f32IfLi32ELi1ELb1ELb1ELb0ELb0EfEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f";
        let ml1 = fingerprint_ggml_rms_norm_f32(live_1, &meta26, None).expect("live #1 must match");
        assert!(ml1.do_mul && !ml1.do_add && !ml1.do_scale && ml1.convert_dst_idx.is_none());
        let ml2 = fingerprint_ggml_rms_norm_f32(live_2, &meta26, None).expect("live #2 must match");
        assert!(!ml2.do_mul && !ml2.do_add && ml2.do_scale && ml2.convert_dst_idx.is_none());
        let ml3 = fingerprint_ggml_rms_norm_f32(live_3, &meta26, None).expect("live #3 must match");
        assert!(ml3.do_mul && !ml3.do_add && !ml3.do_scale && ml3.convert_dst_idx.is_none());
        assert_eq!(ml2.scale_out_idx, 25);
    }

    #[test]
    fn renamed_kernel_matches_via_ir_structural_fingerprint() {
        let meta = rms_norm_test_meta(true, false);
        let dummy_inst = |op| crate::ir::IrInst { pred: None, op };
        let k = IrKernel {
            name: "completely_renamed_norm_q8".to_owned(),
            params: vec![
                IrParam {
                    name: "p0".to_owned(),
                    ty: IrType::U64,
                    size: 8,
                    align: 8,
                    offset: 0,
                    is_global_ptr: true,
                },
                IrParam {
                    name: "p1".to_owned(),
                    ty: IrType::U64,
                    size: 8,
                    align: 8,
                    offset: 8,
                    is_global_ptr: true,
                },
            ],
            reg_types: vec![IrType::F32; 8],
            shared_bytes: 128,
            private_bytes: 0,
            wave_mode: WaveMode::NativeWave64,
            insts: vec![
                dummy_inst(IrOp::LoadParam {
                    dst: 1,
                    ty: IrType::U64,
                    param_idx: 25,
                    offset: meta.args[25].offset,
                }),
                dummy_inst(IrOp::Load {
                    dst: 0,
                    ty: IrType::F32,
                    space: AddressSpace::Global,
                    base: IrOperand::Reg(1),
                    offset: 0,
                }),
                dummy_inst(IrOp::WarpShuffle {
                    dst: 2,
                    mode: ShuffleMode::Bfly,
                    src: IrOperand::Reg(0),
                    lane_delta: IrOperand::ImmU64(16),
                    width: 32,
                }),
                dummy_inst(IrOp::UnaryMath {
                    op: UnaryMathOp::Rsqrt,
                    dst: 3,
                    ty: IrType::F32,
                    src: IrOperand::Reg(2),
                }),
                dummy_inst(IrOp::Bin {
                    op: BinOp::Mul,
                    dst: 4,
                    ty: IrType::F32,
                    lhs: IrOperand::Reg(0),
                    rhs: IrOperand::Reg(3),
                }),
                dummy_inst(IrOp::Store {
                    ty: IrType::F32,
                    space: AddressSpace::Global,
                    base: IrOperand::Reg(5),
                    offset: 0,
                    src: IrOperand::Reg(4),
                }),
            ],
            metadata: meta.clone(),
            const_data: Vec::new(),
            llvm_spans: Vec::new(),
            vec4_global_pcs: Vec::new(),
            atomic_modes: Vec::new(),
        };
        let matched = fingerprint_ggml_rms_norm_f32("completely_renamed_norm_q8", &meta, Some(&k))
            .expect("IR structural match must succeed on renamed kernel");
        assert_eq!(matched.convert_dst_idx, Some(26));
        assert_eq!(matched.scale_out_idx, 25);
        assert!(matched.do_scale && !matched.do_mul && !matched.do_add);

        // `b13603`: `rms_norm_f32<..., void>` appends a trailing `rms_norm_convert_dst<void>` arg
        // even when `do_convert == false`; `convert_dst_idx` must stay `None`.
        let void_conv_meta = meta.clone();
        let void_conv_sym =
            "_Z12rms_norm_f32IfLi512ELi1ELb1ELb1ELb0ELb0EfvEvPKT_PS0_iiilllfPKflll5uint3S6_S6_S6_PKT6_lllS6_S6_S6_S6_f20rms_norm_convert_dstIT7_E";
        let matched_void =
            fingerprint_ggml_rms_norm_f32(void_conv_sym, &void_conv_meta, None).expect("b13603 void convert");
        assert!(matched_void.do_mul && !matched_void.do_add && !matched_void.do_scale);
        assert!(matched_void.convert_dst_idx.is_none());
    }

    #[test]
    fn mmvq_mmq_and_fattn_tolerate_extended_template_params() {
        let mut mmvq_args = Vec::new();
        for sz in [8, 8, 8, 80, 8, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 4] {
            mmvq_args.push(arg(sz, 0, false));
        }
        let mmvq_meta = KernelMetadata {
            name: String::new(),
            symbol: "k.kd".to_owned(),
            kernarg_segment_size: 200,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 64,
            args: mmvq_args,
        };
        let sym_ext = "_Z13mul_mat_vec_qIL9ggml_type2ELi1ELb1ELb0ELb1ELi4ELb0EEvPKv";
        let parsed = fingerprint_ggml_mmvq(sym_ext, &mmvq_meta, None).expect("extended mmvq");
        assert_eq!(parsed.qtype, GgmlMmQuantType::Q4_0);
        assert_eq!(
            parsed.abi,
            GgmlMmvqAbi::V3Master {
                has_fusion: true,
                small_k: false
            }
        );

        // `b13603+` `V4Master`: 21 args adding `nrows_dst` (`a[7]`).
        let mmvq_v4_meta = KernelMetadata {
            args: [8, 8, 8, 80, 8, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 12, 4, 4, 4, 4]
                .into_iter()
                .map(|sz| arg(sz, 0, false))
                .collect(),
            ..mmvq_meta.clone()
        };
        let sym_v4 = "_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0ELb0EEvPKv";
        let parsed_v4 = fingerprint_ggml_mmvq(sym_v4, &mmvq_v4_meta, None).expect("v4 mmvq");
        assert_eq!(parsed_v4.qtype, GgmlMmQuantType::Q8_0);
        assert_eq!(
            parsed_v4.abi,
            GgmlMmvqAbi::V4Master {
                has_fusion: false,
                small_k: false
            }
        );

        let mmq_sizes = [
            8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 8, 8, 12, 4, 4, 4, 4, 4, 12, 12, 4, 4, 4, 12, 12, 4, 4,
            4, 12, 12,
        ];
        let mmq_meta = KernelMetadata {
            args: mmq_sizes.iter().map(|&sz| arg(sz, 0, sz == 8)).collect(),
            ..mmvq_meta.clone()
        };
        let mmq_sym_ext = "_Z9mul_mat_qIL9ggml_type2ELi1ELb1EL9ggml_prec0ELb1ELb0EEv";
        let parsed_mmq = fingerprint_ggml_mmq(mmq_sym_ext, &mmq_meta, None).expect("extended mmq");
        assert_eq!(parsed_mmq.qtype, GgmlMmQuantType::Q4_0);
        assert_eq!(parsed_mmq.upstream_j, 1);
        assert!(parsed_mmq.has_fusion);
    }

    #[test]
    fn fattn_ext_f16_b13146_matches_and_rejects_unsupported_variants() {
        let mut sizes = [4u32; 39];
        for item in sizes.iter_mut().take(9) {
            *item = 8;
        }
        sizes[16] = 12;
        sizes[28] = 8;
        sizes[31] = 8;
        sizes[36] = 8;
        sizes[37] = 8;
        sizes[38] = 40;
        let meta = KernelMetadata {
            name: String::new(),
            symbol: "fa.kd".to_owned(),
            kernarg_segment_size: 320,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            wavefront_size: 64,
            max_flat_workgroup_size: 256,
            args: sizes.iter().map(|&sz| arg(sz, 0, sz == 8)).collect(),
        };

        // Exact b13146 sm_89 symbol (D=256, ncols1=8, ncols2=8, softcap=0, V_is_K_view=0, sparse=0, F16/F16)
        let sym_ok = "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type1ELS0_1EEvPK6float2PKcS5_PK6__halfPKfPKiSC_PfPS1_ffffjfi5uint3iiiiiiiiiiiliiliiiill18fattn_bias_indexed";
        let parsed = fingerprint_ggml_fattn_tile(sym_ok, &meta, None).expect("b13146 ext_f16 match");
        assert_eq!(
            parsed,
            ParsedGgmlFattnTileSymbol {
                dkq: 256,
                dv: 256,
                ncols1: 8,
                ncols2: 8,
            }
        );

        // Reject V_is_K_view=true, use_sparse=true, softcap=true, non-F16 KV types.
        for bad in [
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb1ELb0EL9ggml_type1ELS0_1EEv",
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb1EL9ggml_type1ELS0_1EEv",
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb1ELb0ELb0EL9ggml_type1ELS0_1EEv",
            "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi8ELb0ELb0ELb0EL9ggml_type8ELS0_8EEv",
        ] {
            assert!(
                fingerprint_ggml_fattn_tile(bad, &meta, None).is_none(),
                "must reject {bad}"
            );
        }

        // 10-arg master symbol (`bias_indexed` at template arg index 5): accept false, reject true.
        let sym_10_ok = "_Z18flash_attn_ext_f16ILi128ELi128ELi8ELi4ELb0ELb0ELb0ELb0EL9ggml_type1ELS0_1EEv";
        assert_eq!(
            fingerprint_ggml_fattn_tile(sym_10_ok, &meta, None),
            Some(ParsedGgmlFattnTileSymbol {
                dkq: 128,
                dv: 128,
                ncols1: 8,
                ncols2: 4,
            })
        );
        let sym_10_bias = "_Z18flash_attn_ext_f16ILi128ELi128ELi8ELi4ELb0ELb1ELb0ELb0EL9ggml_type1ELS0_1EEv";
        assert!(fingerprint_ggml_fattn_tile(sym_10_bias, &meta, None).is_none());
    }

    #[test]
    fn mmq_few_fingerprint_matches_supported_types_and_rejects_invalid() {
        const SIZES: [u32; 19] = [8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 1, 8, 4];
        let mut off = 0u32;
        let args: Vec<KernelArgMetadata> = SIZES
            .iter()
            .map(|&sz| {
                let a = arg(sz, off, sz == 8);
                off += sz;
                a
            })
            .collect();
        let meta = KernelMetadata {
            name: String::new(),
            symbol: "few.kd".to_owned(),
            kernarg_segment_size: off,
            group_segment_fixed_size: 69_632,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 128,
            args,
        };
        // Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23
        for (tid, expected_qt) in [
            (8, GgmlMmQuantType::Q8_0),
            (12, GgmlMmQuantType::Q4K),
            (13, GgmlMmQuantType::Q5K),
            (14, GgmlMmQuantType::Q6K),
            (23, GgmlMmQuantType::Iq4Xs),
        ] {
            let sym = format!("_Z13mul_mat_q_fewIL9ggml_type{tid}ELi2ELi1ELb0ELb0EEv");
            assert_eq!(
                fingerprint_ggml_mmq_few(&sym, &meta),
                Some(ParsedGgmlMmqFewSymbol {
                    qtype: expected_qt,
                    ncg: 2,
                    nmt: 1,
                    has_ids: false,
                })
            );
        }
        // MoE has_ids=true, ncg=1, nmt=1
        assert_eq!(
            fingerprint_ggml_mmq_few("_Z13mul_mat_q_fewIL9ggml_type8ELi1ELi1ELb1ELb0EEv", &meta),
            Some(ParsedGgmlMmqFewSymbol {
                qtype: GgmlMmQuantType::Q8_0,
                ncg: 1,
                nmt: 1,
                has_ids: true,
            })
        );
        // Reject fp4=true, unsupported Q4_0=2, has_ids with ncg=2, ncg=4, wrong nmt=3.
        for bad in [
            "_Z13mul_mat_q_fewIL9ggml_type8ELi1ELi1ELb0ELb1EEv",
            "_Z13mul_mat_q_fewIL9ggml_type2ELi1ELi1ELb0ELb0EEv",
            "_Z13mul_mat_q_fewIL9ggml_type8ELi2ELi1ELb1ELb0EEv",
            "_Z13mul_mat_q_fewIL9ggml_type8ELi4ELi1ELb0ELb0EEv",
            "_Z13mul_mat_q_fewIL9ggml_type8ELi1ELi3ELb0ELb0EEv",
        ] {
            assert!(
                fingerprint_ggml_mmq_few(bad, &meta).is_none(),
                "must reject {bad}"
            );
        }
    }
}
