//! AMDGPU HSACO ELF64 parser/builder and `amdhsa` MessagePack metadata codec.

pub mod descriptor;
pub mod elf64;
pub mod error;
pub mod metadata;

pub use descriptor::{
    AmdhsaKernelDescriptor, AMDHSA_PROP_ENABLE_SGPR_DISPATCH_PTR,
    AMDHSA_PROP_ENABLE_SGPR_KERNARG_SEGMENT_PTR, AMDHSA_PROP_ENABLE_WAVEFRONT_SIZE32,
};
pub use elf64::{
    append_amda_sections_to_hsaco, build_hsaco, build_hsaco_with_rodata, build_ir_only_hsaco,
    parse_hsaco, ElfSection, HsacoImage, IsaTarget, ELF_MAGIC, EM_AMDGPU, NT_AMDGPU_METADATA,
};
pub use error::ElfError;
pub use metadata::{
    decode_amdhsa_metadata, encode_amdhsa_metadata, KernelArgMetadata, KernelMetadata, ValueKind,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_kernels() -> Vec<KernelMetadata> {
        vec![KernelMetadata {
            name: "vector_add".to_owned(),
            symbol: "vector_add.kd".to_owned(),
            kernarg_segment_size: 28,
            group_segment_fixed_size: 256,
            private_segment_fixed_size: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: 1024,
            args: vec![
                KernelArgMetadata {
                    name: "a".to_owned(),
                    offset: 0,
                    size: 8,
                    value_kind: ValueKind::GlobalBuffer,
                },
                KernelArgMetadata {
                    name: "b".to_owned(),
                    offset: 8,
                    size: 8,
                    value_kind: ValueKind::GlobalBuffer,
                },
                KernelArgMetadata {
                    name: "c".to_owned(),
                    offset: 16,
                    size: 8,
                    value_kind: ValueKind::GlobalBuffer,
                },
                KernelArgMetadata {
                    name: "n".to_owned(),
                    offset: 24,
                    size: 4,
                    value_kind: ValueKind::ByValue,
                },
            ],
        }]
    }

    #[test]
    fn round_trip_hsaco_and_metadata() {
        let kernels = sample_kernels();
        let code = [0x00, 0x00, 0x81, 0xBF, 0x01, 0x02, 0x03, 0x04];
        let ir_payload = b"AMDA_IR_TEST_PAYLOAD";

        let hsaco = build_hsaco(IsaTarget::Gfx1100, &kernels, &code, Some(ir_payload));
        assert_eq!(&hsaco[0..4], &ELF_MAGIC);

        let parsed = parse_hsaco(&hsaco).expect("HSACO should parse cleanly");
        assert_eq!(parsed.isa, IsaTarget::Gfx1100);
        assert_eq!(parsed.kernels, kernels);
        assert_eq!(parsed.amda_ir_payload.as_deref(), Some(ir_payload.as_slice()));

        let text_sec = parsed
            .sections
            .iter()
            .find(|s| s.name == ".text")
            .expect(".text section must exist");
        assert_eq!(text_sec.data, code);
    }

    #[test]
    fn ir_only_hsaco_contains_no_machine_code() {
        let kernels = sample_kernels();
        let ir_payload = b"AMDA_IR_TEST_PAYLOAD";

        let hsaco = build_ir_only_hsaco(IsaTarget::Gfx1150, &kernels, ir_payload);
        let parsed = parse_hsaco(&hsaco).expect("IR-only HSACO must parse");

        assert_eq!(parsed.kernels, kernels);
        assert_eq!(parsed.amda_ir_payload.as_deref(), Some(ir_payload.as_slice()));
        assert!(parsed.sections.iter().any(|s| s.name == ".text" && s.data.is_empty()));
        assert!(!parsed.has_machine_code());
        assert!(!parsed.has_legacy_placeholder_layout());
    }

    #[test]
    fn detects_only_the_legacy_placeholder_layout() {
        let mut kernels = sample_kernels();
        let mut second_kernel = kernels[0].clone();
        second_kernel.name = "second".to_owned();
        second_kernel.symbol = "second.kd".to_owned();
        second_kernel.group_segment_fixed_size = 512;
        kernels.push(second_kernel);

        for (isa, endpgm) in [
            (IsaTarget::Gfx1150, 0xBFB0_0000u32),
            (IsaTarget::Gfx942, 0xBF81_0000u32),
        ] {
            for meta in &mut kernels {
                meta.wavefront_size = isa.native_wave_size();
            }
            let mut placeholder_text = vec![0; 68];
            placeholder_text[..4].copy_from_slice(&endpgm.to_le_bytes());
            placeholder_text[64..].copy_from_slice(&endpgm.to_le_bytes());
            let rodata: Vec<_> = kernels
                .iter()
                .enumerate()
                .flat_map(|(idx, meta)| {
                    AmdhsaKernelDescriptor::new(
                        isa,
                        8,
                        16,
                        meta.group_segment_fixed_size,
                        meta.kernarg_segment_size,
                        (idx * 64) as i64,
                    )
                    .to_bytes()
                })
                .collect();
            let hsaco = build_hsaco_with_rodata(
                isa,
                &kernels,
                Some(&rodata),
                &placeholder_text,
                Some(b"IR"),
            );
            let parsed = parse_hsaco(&hsaco).expect("legacy placeholder must parse");
            assert!(parsed.has_machine_code());
            assert!(parsed.has_legacy_placeholder_layout());

            let single_hsaco = build_hsaco_with_rodata(
                isa,
                &kernels[..1],
                Some(&rodata[..64]),
                &endpgm.to_le_bytes(),
                Some(b"IR"),
            );
            let single = parse_hsaco(&single_hsaco).expect("single-kernel placeholder must parse");
            assert!(single.has_legacy_placeholder_layout());

            let mut with_code = parsed.clone();
            let text = with_code.sections.iter_mut().find(|s| s.name == ".text").unwrap();
            text.data[4] = 1;
            assert!(!with_code.has_legacy_placeholder_layout());

            let mut wrong_descriptor = parsed.clone();
            wrong_descriptor.kernel_descriptors[1].kernel_code_entry_byte_offset = 256;
            assert!(!wrong_descriptor.has_legacy_placeholder_layout());

            let mut llvm_layout = parsed.clone();
            let note = llvm_layout.sections.iter_mut().find(|s| s.name == ".note").unwrap();
            note.name = ".note.amda".to_owned();
            assert!(!llvm_layout.has_legacy_placeholder_layout());

            let native_noop = build_hsaco(isa, &kernels[..1], &endpgm.to_le_bytes(), None);
            let native_noop = parse_hsaco(&native_noop).expect("native noop must parse");
            assert!(native_noop.has_machine_code());
            assert!(!native_noop.has_legacy_placeholder_layout());
        }
    }

    #[test]
    fn round_trip_cdna_gfx942_flags() {
        let mut kernels = sample_kernels();
        kernels[0].wavefront_size = 64;
        let hsaco = build_hsaco(IsaTarget::Gfx942, &kernels, &[], None);
        let parsed = parse_hsaco(&hsaco).expect("gfx942 HSACO should parse");
        assert_eq!(parsed.isa, IsaTarget::Gfx942);
        assert_eq!(parsed.isa.native_wave_size(), 64);
        assert!(parsed.amda_ir_payload.is_none());
    }

    #[test]
    fn rejects_invalid_magic_and_machine() {
        assert_eq!(parse_hsaco(b"not an elf"), Err(ElfError::Truncated));

        let mut bad_magic = build_hsaco(IsaTarget::Gfx1100, &sample_kernels(), &[], None);
        bad_magic[0] = b'X';
        assert_eq!(parse_hsaco(&bad_magic), Err(ElfError::InvalidMagic));

        let mut bad_machine = build_hsaco(IsaTarget::Gfx1100, &sample_kernels(), &[], None);
        bad_machine[18] = 62; // EM_X86_64
        bad_machine[19] = 0;
        assert_eq!(
            parse_hsaco(&bad_machine),
            Err(ElfError::UnsupportedMachine(62))
        );
    }

    #[test]
    fn round_trip_amdhsa_kernel_descriptor_and_rodata() {
        let kernels = sample_kernels();
        let desc_rdna = AmdhsaKernelDescriptor::new(IsaTarget::Gfx1100, 12, 16, 256, 28, -4096);
        let raw_rdna = desc_rdna.to_bytes();
        let decoded_rdna = AmdhsaKernelDescriptor::from_bytes(&raw_rdna);
        assert_eq!(decoded_rdna, desc_rdna);
        assert!(decoded_rdna.is_wave32());
        assert_eq!(decoded_rdna.granulated_vgprs(), 1); // ceil(12/8)-1 = 1
        assert_eq!(decoded_rdna.group_segment_fixed_size, 256);
        assert_eq!((decoded_rdna.compute_pgm_rsrc2 >> 15) & 0x1ff, 0);
        assert_eq!(decoded_rdna.kernel_code_entry_byte_offset, -4096);

        let desc_cdna1 = AmdhsaKernelDescriptor::new(IsaTarget::Gfx908, 12, 16, 256, 28, -4096);
        assert!(!desc_cdna1.is_wave32());
        assert_eq!(desc_cdna1.granulated_vgprs(), 2); // ceil(12/4)-1 = 2 on gfx908
        assert_eq!(desc_cdna1.granulated_sgprs(), 2); // ceil((16+6)/8)-1 = 2
        assert_eq!(desc_cdna1.group_segment_fixed_size, 256);
        assert_eq!((desc_cdna1.compute_pgm_rsrc2 >> 15) & 0x1ff, 0);
        assert_eq!(desc_cdna1.compute_pgm_rsrc3, 0);

        let desc_mi300x = AmdhsaKernelDescriptor::new(IsaTarget::Gfx942, 56, 30, 0, 76, 0);
        assert!(!desc_mi300x.is_wave32());
        assert_eq!(desc_mi300x.granulated_vgprs(), 6); // ceil(56/8)-1 = 6 on gfx942
        assert_eq!(desc_mi300x.granulated_sgprs(), 4); // ceil((30+6)/8)-1 = 4
        assert_eq!(desc_mi300x.compute_pgm_rsrc3, 13); // ceil(56/4)-1 = 13
        assert_eq!(desc_mi300x.compute_pgm_rsrc1, 0x00AF_0106);

        for gfx12 in [IsaTarget::Gfx1200, IsaTarget::Gfx1201] {
            let desc_gfx12 = AmdhsaKernelDescriptor::new(gfx12, 16, 24, 512, 32, 0);
            assert!(desc_gfx12.is_wave32());
            assert_eq!(desc_gfx12.compute_pgm_rsrc1 & ((1 << 21) | (1 << 23)), 0);
            assert_eq!((desc_gfx12.compute_pgm_rsrc2 >> 15) & 0x1ff, 0);
            assert_eq!(desc_gfx12.group_segment_fixed_size, 512);
        }

        let code = 0xBFB0_0000u32.to_le_bytes();
        let hsaco = build_hsaco_with_rodata(
            IsaTarget::Gfx1100,
            &kernels,
            Some(&raw_rdna),
            &code,
            None,
        );
        let parsed = parse_hsaco(&hsaco).expect("HSACO with .rodata must parse");
        assert_eq!(parsed.kernel_descriptors, vec![desc_rdna]);
        assert!(parsed.sections.iter().any(|s| s.name == ".rodata"));
    }

    #[test]
    fn round_trip_rdna3_apu_gfx1103() {
        assert_eq!(IsaTarget::Gfx1103.to_elf_flags(), 0x044);
        assert_eq!(IsaTarget::from_str("gfx1103"), Ok(IsaTarget::Gfx1103));
        assert_eq!(IsaTarget::Gfx1103.native_wave_size(), 32);

        let desc = AmdhsaKernelDescriptor::new(IsaTarget::Gfx1103, 10, 14, 0, 16, 0);
        assert!(desc.is_wave32());

        let hsaco = build_hsaco_with_rodata(
            IsaTarget::Gfx1103,
            &sample_kernels(),
            Some(&desc.to_bytes()),
            &0xBFB0_0000u32.to_le_bytes(),
            None,
        );
        let parsed = parse_hsaco(&hsaco).expect("gfx1103 HSACO should parse");
        assert_eq!(parsed.isa, IsaTarget::Gfx1103);
        assert_eq!(parsed.kernel_descriptors, vec![desc]);

        // Verify exact LLVM ELF e_flags round-trip across all 13 canonical ISA targets (including
        // corrected gfx1101=0x046, gfx1102=0x047, gfx1150=0x043, gfx1151=0x04a Strix Halo, gfx950=0x04f).
        for &target in IsaTarget::ALL {
            let flags = target.to_elf_flags();
            assert_eq!(IsaTarget::from_elf_flags(flags), Ok(target));
            assert_eq!(IsaTarget::from_str(target.as_str()), Ok(target));
        }
        assert_eq!(IsaTarget::Gfx1101.to_elf_flags(), 0x046);
        assert_eq!(IsaTarget::Gfx1102.to_elf_flags(), 0x047);
        assert_eq!(IsaTarget::Gfx1150.to_elf_flags(), 0x043);
        assert_eq!(IsaTarget::Gfx1151.to_elf_flags(), 0x04a);
        assert_eq!(IsaTarget::Gfx950.to_elf_flags(), 0x04f);
        assert!(IsaTarget::Gfx1151.is_apu());
        assert!(!IsaTarget::Gfx1100.is_apu());
    }

    #[test]
    fn decodes_llvm18_msgpack_booleans_nil_and_hidden_args() {
        // Construct a MsgPack map mirroring LLVM 18's `.note` payload:
        // { "amdhsa.version": [1, 2], "amdhsa.kernels": [{
        //     ".name": "row_softmax",
        //     ".kernarg_segment_size": 16,
        //     ".uses_dynamic_stack": false (0xc2),
        //     ".has_trap": true (0xc3),
        //     ".extra_nil": nil (0xc0),
        //     ".args": [
        //       { ".name": "in", ".offset": 0, ".size": 8, ".value_kind": "global_buffer" },
        //       { ".offset": 16, ".size": 4, ".value_kind": "hidden_block_count_x" }
        //     ]
        // }] }
        let mut raw = Vec::new();
        raw.push(0x82); // map(2)
        raw.extend_from_slice(b"\xaeadmhsa.version"); // wait: 14 bytes "amdhsa.version"
        raw.clear();

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.push(0xa0 | (s.len() as u8));
            b.extend_from_slice(s.as_bytes());
        };
        raw.push(0x82);
        push_str(&mut raw, "amdhsa.version");
        raw.extend_from_slice(&[0x92, 0x01, 0x02]);
        push_str(&mut raw, "amdhsa.kernels");
        raw.push(0x91); // array(1)
        raw.push(0x86); // map(6)
        push_str(&mut raw, ".name");
        push_str(&mut raw, "row_softmax");
        push_str(&mut raw, ".kernarg_segment_size");
        raw.push(16);
        push_str(&mut raw, ".uses_dynamic_stack");
        raw.push(0xc2); // false
        push_str(&mut raw, ".has_trap");
        raw.push(0xc3); // true
        push_str(&mut raw, ".extra_nil");
        raw.push(0xc0); // nil
        push_str(&mut raw, ".args");
        raw.push(0x92); // array(2)
        // Explicit user arg
        raw.push(0x84);
        push_str(&mut raw, ".name");
        push_str(&mut raw, "in_ptr");
        push_str(&mut raw, ".offset");
        raw.push(0);
        push_str(&mut raw, ".size");
        raw.push(8);
        push_str(&mut raw, ".value_kind");
        push_str(&mut raw, "global_buffer");
        // Hidden compiler arg (must be skipped cleanly)
        raw.push(0x83);
        push_str(&mut raw, ".offset");
        raw.push(16);
        push_str(&mut raw, ".size");
        raw.push(4);
        push_str(&mut raw, ".value_kind");
        push_str(&mut raw, "hidden_block_count_x");

        let decoded = decode_amdhsa_metadata(&raw).expect("LLVM 18 MsgPack metadata must decode");
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].name, "row_softmax");
        assert_eq!(decoded[0].args.len(), 1);
        assert_eq!(decoded[0].args[0].name, "in_ptr");
        assert_eq!(decoded[0].args[0].value_kind, ValueKind::GlobalBuffer);
    }
}
