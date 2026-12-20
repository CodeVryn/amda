//! Integration test exercising per-lane `.local` private scratch memory with a dynamic index.
//!
//! Guards the GFX11/GFX12 per-SE `COMPUTE_TMPRING_SIZE.WAVES` fix (#6 / #13): without per-SE
//! division, a kernel using a 1 KiB `.local` array hits a TCP page fault on multi-SE GPUs such
//! as Radeon AI PRO R9700 (`gfx1201`).

use amda_cuda::{
    cuCtxCreate_v2, cuCtxDestroy_v2, cuDeviceGet, cuInit, cuLaunchKernel, cuMemAlloc_v2,
    cuMemFree_v2, cuMemcpyDtoH_v2, cuModuleGetFunction, cuModuleLoadData, cuModuleUnload,
    cuStreamSynchronize, CUcontext, CUdevice, CUdeviceptr, CUfunction, CUmodule, CUresult,
};
use core::ffi::c_void;

const SCRATCH_LOCAL_PTX: &str = concat!(
    ".version 7.8\n",
    ".target sm_80\n",
    ".address_size 64\n",
    ".visible .entry scratch_local_dyn(\n",
    "    .param .u64 out_ptr,\n",
    "    .param .u32 k\n",
    ") {\n",
    "    .local .align 4 .b8 arr[1024];\n",
    "    .reg .pred %p<2>;\n",
    "    .reg .b32 %r<8>;\n",
    "    .reg .b64 %rd<8>;\n",
    "    mov.u32 %r0, %tid.x;\n",
    "    mov.u32 %r1, %ctaid.x;\n",
    "    mov.u32 %r2, %ntid.x;\n",
    "    mad.lo.u32 %r3, %r1, %r2, %r0;\n",
    "    mov.u64 %rd0, arr;\n",
    "    mov.u32 %r4, 0;\n",
    "$L_INIT:\n",
    "    mul.lo.u32 %r5, %r3, 257;\n",
    "    add.u32 %r5, %r5, %r4;\n",
    "    mul.wide.u32 %rd1, %r4, 4;\n",
    "    add.u64 %rd2, %rd0, %rd1;\n",
    "    st.local.u32 [%rd2], %r5;\n",
    "    add.u32 %r4, %r4, 1;\n",
    "    setp.lt.u32 %p0, %r4, 256;\n",
    "    @%p0 bra $L_INIT;\n",
    "    ld.param.u32 %r6, [k];\n",
    "    add.u32 %r6, %r6, %r3;\n",
    "    and.b32 %r6, %r6, 255;\n",
    "    mul.wide.u32 %rd3, %r6, 4;\n",
    "    add.u64 %rd4, %rd0, %rd3;\n",
    "    ld.local.u32 %r7, [%rd4];\n",
    "    ld.param.u64 %rd5, [out_ptr];\n",
    "    cvta.to.global.u64 %rd5, %rd5;\n",
    "    mul.wide.u32 %rd6, %r3, 4;\n",
    "    add.u64 %rd7, %rd5, %rd6;\n",
    "    st.global.u32 [%rd7], %r7;\n",
    "    ret;\n",
    "}\n\0"
);

#[test]
fn scratch_local_1kib_dynamic_index() {
    if std::env::var_os("AMDA_TIER").is_none() {
        std::env::set_var("AMDA_TIER", "1");
    }

    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    let mut dev: CUdevice = -1;
    assert_eq!(cuDeviceGet(&mut dev, 0), CUresult::CUDA_SUCCESS);
    let mut ctx: CUcontext = core::ptr::null_mut();
    assert_eq!(cuCtxCreate_v2(&mut ctx, 0, dev), CUresult::CUDA_SUCCESS);

    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, SCRATCH_LOCAL_PTX.as_ptr().cast()),
        CUresult::CUDA_SUCCESS
    );
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, c"scratch_local_dyn".as_ptr()),
        CUresult::CUDA_SUCCESS
    );

    const BLOCKS: u32 = 16;
    const THREADS: u32 = 128;
    const N: usize = (BLOCKS * THREADS) as usize;
    let k: u32 = 37;

    let mut d_out: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d_out, N * 4), CUresult::CUDA_SUCCESS);

    let mut arg_out = d_out;
    let mut arg_k = k;
    let mut params: [*mut c_void; 2] = [
        (&mut arg_out as *mut CUdeviceptr).cast(),
        (&mut arg_k as *mut u32).cast(),
    ];
    assert_eq!(
        cuLaunchKernel(
            func,
            BLOCKS,
            1,
            1,
            THREADS,
            1,
            1,
            0,
            core::ptr::null_mut(),
            params.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuStreamSynchronize(core::ptr::null_mut()),
        CUresult::CUDA_SUCCESS
    );

    let mut got = vec![0u32; N];
    assert_eq!(
        cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_out, N * 4),
        CUresult::CUDA_SUCCESS
    );
    for (gid, &val) in got.iter().enumerate() {
        let g = gid as u32;
        let idx = g.wrapping_add(k) & 255;
        let expected = g.wrapping_mul(257).wrapping_add(idx);
        assert_eq!(val, expected, "mismatch at gid={gid}");
    }

    assert_eq!(cuMemFree_v2(d_out), CUresult::CUDA_SUCCESS);
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
    assert_eq!(cuCtxDestroy_v2(ctx), CUresult::CUDA_SUCCESS);
}
