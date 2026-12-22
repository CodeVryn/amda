//! 64-bit `sub.s64` on divergent (VGPR pair) and uniform (SGPR pair) operands, including
//! borrows out of the low 32 bits, checked against a CPU reference on the Tier 0 native path.

use amda_cuda::{
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuMemcpyHtoD_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamSynchronize, cudaSetDevice,
    CUdeviceptr, CUfunction, CUmodule, CUresult, CudaErrorT,
};
use core::ffi::c_void;

const PTX: &str = r#"
.version 7.8
.target sm_80
.address_size 64

.visible .entry sub64_divergent(.param .u64 pa, .param .u64 pb, .param .u64 pd)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<11>;
    ld.param.u64 %rd1, [pa];
    ld.param.u64 %rd2, [pb];
    ld.param.u64 %rd3, [pd];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd4, %r1, 8;
    add.s64 %rd5, %rd1, %rd4;
    add.s64 %rd6, %rd2, %rd4;
    add.s64 %rd7, %rd3, %rd4;
    ld.global.u64 %rd8, [%rd5];
    ld.global.u64 %rd9, [%rd6];
    sub.s64 %rd10, %rd8, %rd9;
    st.global.u64 [%rd7], %rd10;
    ret;
}

.visible .entry sub64_uniform(.param .u64 pd, .param .u64 pu, .param .u64 pv)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [pd];
    ld.param.u64 %rd2, [pu];
    ld.param.u64 %rd3, [pv];
    sub.s64 %rd4, %rd2, %rd3;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd5, %r1, 8;
    add.s64 %rd6, %rd1, %rd5;
    st.global.u64 [%rd6], %rd4;
    ret;
}
"#;

fn alloc_with(data: &[u64]) -> CUdeviceptr {
    let bytes = core::mem::size_of_val(data);
    let mut d: CUdeviceptr = 0;
    assert_eq!(cuMemAlloc_v2(&mut d, bytes), CUresult::CUDA_SUCCESS);
    assert_eq!(
        cuMemcpyHtoD_v2(d, data.as_ptr() as *const c_void, bytes),
        CUresult::CUDA_SUCCESS
    );
    d
}

fn launch(module: CUmodule, kernel: &core::ffi::CStr, threads: u32, params: &mut [*mut c_void]) {
    let mut func: CUfunction = core::ptr::null_mut();
    assert_eq!(
        cuModuleGetFunction(&mut func, module, kernel.as_ptr()),
        CUresult::CUDA_SUCCESS
    );
    assert_eq!(
        cuLaunchKernel(
            func,
            1,
            1,
            1,
            threads,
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
}

fn read_back(d: CUdeviceptr, len: usize) -> Vec<u64> {
    let mut out = vec![0u64; len];
    assert_eq!(
        cuMemcpyDtoH_v2(
            out.as_mut_ptr() as *mut c_void,
            d,
            core::mem::size_of_val(out.as_slice())
        ),
        CUresult::CUDA_SUCCESS
    );
    out
}

#[test]
fn ptx_sub64_borrows_across_32_bits_on_vgpr_and_sgpr_pairs() {
    if std::env::var_os("AMDA_TIER").is_none() {
        std::env::set_var("AMDA_TIER", "0");
    }
    assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let ptx = format!("{PTX}\0");
    let mut module: CUmodule = core::ptr::null_mut();
    assert_eq!(
        cuModuleLoadData(&mut module, ptx.as_ptr() as *const c_void),
        CUresult::CUDA_SUCCESS
    );

    let a = [5u64, 0x1_0000_0000, 0, 1 << 63, 0x1234_5678_9abc_def0, 1];
    let b = [3u64, 1, 1, 1, 0x0fed_cba9_8765_4321, 0x1_0000_0002];
    let (da, db) = (alloc_with(&a), alloc_with(&b));
    let mut dd = alloc_with(&[0; 6]);
    let (mut pa, mut pb) = (da, db);
    launch(
        module,
        c"sub64_divergent",
        a.len() as u32,
        &mut [
            (&mut pa as *mut CUdeviceptr).cast(),
            (&mut pb as *mut CUdeviceptr).cast(),
            (&mut dd as *mut CUdeviceptr).cast(),
        ],
    );
    let got = read_back(dd, a.len());
    for i in 0..a.len() {
        assert_eq!(
            got[i],
            a[i].wrapping_sub(b[i]),
            "divergent {:#x} - {:#x}",
            a[i],
            b[i]
        );
    }

    let (mut u, mut v) = (0x1_0000_0000u64, 1u64);
    launch(
        module,
        c"sub64_uniform",
        4,
        &mut [
            (&mut dd as *mut CUdeviceptr).cast(),
            (&mut u as *mut u64).cast(),
            (&mut v as *mut u64).cast(),
        ],
    );
    assert_eq!(
        read_back(dd, 4),
        vec![u.wrapping_sub(v); 4],
        "uniform {u:#x} - {v:#x}"
    );

    for d in [da, db, dd] {
        assert_eq!(cuMemFree_v2(d), CUresult::CUDA_SUCCESS);
    }
    assert_eq!(cuModuleUnload(module), CUresult::CUDA_SUCCESS);
}
