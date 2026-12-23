//! AOT contract shared by the GGML prefill packer and per-context loader.
use crate::{lookup_aot_hsaco, ArtifactCache, CompileTier};
use amda_elf::{parse_hsaco, IsaTarget, KernelMetadata, ValueKind};

#[derive(Debug, Clone, Copy)]
pub enum Module {
    Rotary,
    MaskedAttention,
}

impl Module {
    pub const ALL: &'static [Self] = &[Self::Rotary, Self::MaskedAttention];

    pub fn source_name(self) -> &'static str {
        match self {
            Self::Rotary => "rotary",
            Self::MaskedAttention => "attention",
        }
    }

    /// The tag versions both the code and the packed launch ABI.
    pub fn key(self, target: IsaTarget) -> Option<[u8; 32]> {
        if target != IsaTarget::Gfx1201 {
            return None;
        }
        let tag: &[u8] = match self {
            Self::Rotary => b"ggml-rotary-v1",
            Self::MaskedAttention => b"ggml-masked-attention-v1",
        };
        Some(ArtifactCache::compute_aot_key(
            target,
            CompileTier::Tier1Optimizing,
            tag,
        ))
    }

    fn exports(self) -> (&'static [&'static str], u32) {
        match self {
            Self::Rotary => (&["amda_rotary_query", "amda_rotary_key"], 248),
            Self::MaskedAttention => (&["amda_ggml_wmma128"], 256),
        }
    }

    // Also check external packs. A matching filename/key alone cannot attest
    // that the object implements the packed, by-value GGML ABI.
    pub fn accepts(self, target: IsaTarget, image: &[u8]) -> bool {
        let Ok(obj) = parse_hsaco(image) else {
            return false;
        };
        let (symbols, size) = self.exports();
        target == IsaTarget::Gfx1201
            && obj.isa == target
            && obj.kernels.len() == symbols.len()
            && symbols.iter().all(|sym| {
                obj.kernels
                    .iter()
                    .any(|k| k.name == *sym && compatible(k, size))
            })
    }

    pub fn lookup(self, target: IsaTarget) -> Option<Vec<u8>> {
        let image = lookup_aot_hsaco(&self.key(target)?)?;
        self.accepts(target, &image).then_some(image)
    }
}

fn compatible(k: &KernelMetadata, size: u32) -> bool {
    k.kernarg_segment_size == size
        && k.private_segment_fixed_size == 0
        && k.group_segment_fixed_size == 0
        && k.wavefront_size == 32
        && k.max_flat_workgroup_size == 32
        && matches!(k.args.as_slice(), [a] if a.offset == 0 && a.size == size && a.value_kind == ValueKind::ByValue)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AotIndex, CORE_BUILTIN_AOT_BYTES};

    #[test]
    fn embedded_prefill_entries_survive_full_rebuilds() {
        // Inspect the committed bytes even with external packs or AOT disabled.
        let idx = AotIndex::from_static(CORE_BUILTIN_AOT_BYTES).unwrap();
        for &module in Module::ALL {
            let target = IsaTarget::Gfx1201;
            let key = module.key(target).unwrap();
            let image = idx.get(&key).unwrap_or_else(|| {
                panic!(
                    "missing {module:?} ({}), run kernels/build.sh",
                    crate::to_hex(&key)
                )
            });
            assert!(module.accepts(target, &image));
            assert!(module.key(IsaTarget::Gfx1200).is_none());
            assert!(!module.accepts(IsaTarget::Gfx1200, &image));
            assert!(!module.accepts(target, &[]));
            let mut k = parse_hsaco(&image).unwrap().kernels.remove(0);
            let size = k.kernarg_segment_size;
            k.args[0].offset = 4;
            assert!(!compatible(&k, size));
            k.args[0].offset = 0;
            k.wavefront_size = 64;
            assert!(!compatible(&k, size));
        }
    }
}
