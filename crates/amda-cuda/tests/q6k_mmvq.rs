//! Live numerical verification of native `amda_ggml_mmvq_{w64,w256}_q6_k` across even and odd
//! `210`-byte `Q6_K` super-blocks (`210 % 4 == 2`), guarding aligned `<2 x i32>` + `i16` + `fshl`
//! loading on RDNA2 (`gfx1032`) and all other AMDGPU targets.

use amda_cuda::{
    cuCtxCreate_v2, cuCtxDestroy_v2, cuDeviceGet, cuInit, cuLaunchKernel, cuMemAlloc_v2,
    cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2, cuModuleGetFunction, cuModuleLoadData,
    cuModuleUnload, cuStreamSynchronize, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUmodule,
    CUresult, CU_LAUNCH_PARAM_BUFFER_POINTER, CU_LAUNCH_PARAM_BUFFER_SIZE, CU_LAUNCH_PARAM_END,
};
use core::ffi::c_void;

const Q6_K_BLOCK_BYTES: usize = 210;
const Q6_K_QK: usize = 256;
const Q8_1_BLOCK_BYTES: usize = 36;
const MMVQ_KERNARG_BYTES: usize = 160;
const Q4_GEMV_SENTINEL: &[u8] = b"; AMDA_Q4_GEMV_MODULE\0";

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    let e = exp - 127 + 15;
    if e <= 0 {
        return sign;
    }
    if e >= 31 {
        return sign | 0x7C00;
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        return f32::from_bits(sign);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let e = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | e | (mant << 13))
}

fn pack_mmvq_kernarg(
    vx_ptr: u64,
    vy_ptr: u64,
    dst_ptr: u64,
    ncols_x: u32,
    nrows_dst: u32,
    stride_row_x: u32,
) -> [u8; MMVQ_KERNARG_BYTES] {
    let mut ka = [0u8; MMVQ_KERNARG_BYTES];
    ka[0..8].copy_from_slice(&vx_ptr.to_le_bytes());
    ka[8..16].copy_from_slice(&vy_ptr.to_le_bytes());
    ka[16..24].copy_from_slice(&dst_ptr.to_le_bytes());
    ka[48..52].copy_from_slice(&ncols_x.to_le_bytes());
    ka[52..56].copy_from_slice(&nrows_dst.to_le_bytes());
    ka[56..60].copy_from_slice(&stride_row_x.to_le_bytes());
    ka[68..72].copy_from_slice(&1u32.to_le_bytes()); // channel_ratio_d
    ka[84..88].copy_from_slice(&1u32.to_le_bytes()); // sample_ratio_d
    ka[144..148].copy_from_slice(&1u32.to_le_bytes()); // nchannels_y
    ka
}

fn build_q6k_and_q8_1(rows: usize, blocks_per_row: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let cols = blocks_per_row * Q6_K_QK;
    let q8_blocks = cols / 32;
    let mut w = vec![0u8; rows * blocks_per_row * Q6_K_BLOCK_BYTES];
    let mut y = vec![0u8; q8_blocks * Q8_1_BLOCK_BYTES];
    let mut y_d = vec![0.0f32; q8_blocks];
    let mut y_q = vec![0i8; cols];

    for yb in 0..q8_blocks {
        let d_bits = f32_to_f16_bits(0.0625 * ((yb % 4) as f32 + 1.0));
        let d_val = f16_bits_to_f32(d_bits);
        let base = yb * Q8_1_BLOCK_BYTES;
        y[base..base + 2].copy_from_slice(&d_bits.to_le_bytes());
        y[base + 2..base + 4].copy_from_slice(&0u16.to_le_bytes());
        y_d[yb] = d_val;
        for i in 0..32 {
            let q = (((yb * 17 + i * 7 + 3) % 15) as i8) - 7;
            y[base + 4 + i] = q as u8;
            y_q[yb * 32 + i] = q;
        }
    }

    let mut cpu = vec![0.0f32; rows];
    for (r, cpu_slot) in cpu.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            let gblk = r * blocks_per_row + b;
            let base = gblk * Q6_K_BLOCK_BYTES;
            let d_bits = f32_to_f16_bits(0.03125 * ((gblk % 5) as f32 + 1.0));
            let d_val = f16_bits_to_f32(d_bits);
            w[base + 208..base + 210].copy_from_slice(&d_bits.to_le_bytes());
            for s in 0..16 {
                let sc = (((gblk * 11 + s * 5 + 1) % 13) as i8) - 6;
                w[base + 192 + s] = sc as u8;
            }
            for i in 0..128 {
                w[base + i] = ((gblk * 37 + i * 29 + 13) & 0xFF) as u8;
            }
            for i in 0..64 {
                w[base + 128 + i] = ((gblk * 53 + i * 19 + 7) & 0xFF) as u8;
            }

            // Reference Q6_K x Q8_1 dot matching ggml block_q6_K layout.
            for n in 0..2 {
                let ql_base = base + n * 64;
                let qh_base = base + 128 + n * 32;
                let sc_base = base + 192 + n * 8;
                let y_base = b * Q6_K_QK + n * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let qh = w[qh_base + l];
                    let q1 = (((w[ql_base + l] & 0x0F) | ((qh & 0x03) << 4)) as i8) - 32;
                    let q2 = (((w[ql_base + l + 32] & 0x0F) | (((qh >> 2) & 0x03) << 4)) as i8) - 32;
                    let q3 = (((w[ql_base + l] >> 4) | (((qh >> 4) & 0x03) << 4)) as i8) - 32;
                    let q4 = (((w[ql_base + l + 32] >> 4) | (((qh >> 6) & 0x03) << 4)) as i8) - 32;
                    let s1 = w[sc_base + is] as i8 as i32;
                    let s2 = w[sc_base + is + 2] as i8 as i32;
                    let s3 = w[sc_base + is + 4] as i8 as i32;
                    let s4 = w[sc_base + is + 6] as i8 as i32;
                    let vals = [
                        (y_base + l, s1 * q1 as i32),
                        (y_base + l + 32, s2 * q2 as i32),
                        (y_base + l + 64, s3 * q3 as i32),
                        (y_base + l + 96, s4 * q4 as i32),
                    ];
                    for (idx, wq) in vals {
                        let yb = idx / 32;
                        acc += d_val * y_d[yb] * (wq * y_q[idx] as i32) as f32;
                    }
                }
            }
        }
        *cpu_slot = acc;
    }
    (w, y, cpu)
}

#[test]
fn mmvq_q6_k_even_and_odd_blocks_match_cpu() {
    if std::env::var("AMDA_BACKEND").as_deref() != Ok("kfd") {
        eprintln!("skipping live Q6_K MMVQ test (set AMDA_BACKEND=kfd to run on GPU)");
        return;
    }
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut dev: CUdevice = 0;
    assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
    let mut ctx: CUcontext = core::ptr::null_mut();
    assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, Q4_GEMV_SENTINEL.as_ptr().cast()),
        CUresult::CUDA_SUCCESS
    );

    let rows = 5usize;
    let blocks_per_row = 3usize; // odd stride so rows & blocks alternate 0/2 mod 4
    let cols = blocks_per_row * Q6_K_QK;
    let (h_w, h_y, cpu_y) = build_q6k_and_q8_1(rows, blocks_per_row);

    let mut d_w: CUdeviceptr = 0;
    let mut d_y: CUdeviceptr = 0;
    let mut d_dst: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_w, h_w.len()), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_y, h_y.len()), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemAlloc_v2(&mut d_dst, rows * 4), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(d_w, h_w.as_ptr().cast(), h_w.len()),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuMemcpyHtoD_v2(d_y, h_y.as_ptr().cast(), h_y.len()),
        CUresult::CUDA_SUCCESS
    );

    for (kname, block_x, grid_x) in [
        (c"amda_ggml_mmvq_w64_q6_k", 64u32, rows as u32),
        (c"amda_ggml_mmvq_w256_q6_k", 128u32, rows.div_ceil(4) as u32),
    ] {
        let mut func: CUfunction = core::ptr::null_mut();
        assert_eq!(
            cuModuleGetFunction(&mut func, module, kname.as_ptr()),
            CUresult::CUDA_SUCCESS
        );
        let mut ka = pack_mmvq_kernarg(
            d_w,
            d_y,
            d_dst,
            cols as u32,
            rows as u32,
            blocks_per_row as u32,
        );
        let mut ka_len = ka.len();
        let mut extra = [
            CU_LAUNCH_PARAM_BUFFER_POINTER,
            ka.as_mut_ptr().cast::<c_void>(),
            CU_LAUNCH_PARAM_BUFFER_SIZE,
            (&mut ka_len as *mut usize).cast::<c_void>(),
            CU_LAUNCH_PARAM_END,
        ];
        assert_eq!(
            cuLaunchKernel(
                func,
                grid_x,
                1,
                1,
                block_x,
                1,
                1,
                0,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                extra.as_mut_ptr(),
            ),
            CUresult::CUDA_SUCCESS
        );
        assert_eq!(cuStreamSynchronize(core::ptr::null_mut()), CUresult::CUDA_SUCCESS);

        let mut gpu_y = vec![0.0f32; rows];
        assert_eq!(
            cuMemcpyDtoH_v2(gpu_y.as_mut_ptr().cast(), d_dst, rows * 4),
            CUresult::CUDA_SUCCESS
        );
        for (r, (&g, &c)) in gpu_y.iter().zip(cpu_y.iter()).enumerate() {
            let err = (g - c).abs();
            let tol = 1e-3 * c.abs().max(1.0);
            assert!(
                err <= tol,
                "{} mismatch at r={r} ({rows}x{cols}): gpu={g} cpu={c} err={err} tol={tol}",
                kname.to_str().unwrap_or("?"),
            );
        }
    }

    assert_eq!(cuMemFree_v2(d_w), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_y), CUresult::CUDA_SUCCESS);
    assert_eq!(cuMemFree_v2(d_dst), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}
