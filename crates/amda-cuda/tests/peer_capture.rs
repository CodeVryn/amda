//! Isolate two-device mock configuration from the other CUDA tests.
use amda_cuda::*;
use std::ptr::null_mut;

#[test]
fn peer_copy_invalidates_only_the_captured_stream_without_writing() {
    std::env::set_var("AMDA_BACKEND", "mock");
    std::env::set_var("AMDA_MOCK_DEVICES", "2");
    let mut buffers = [null_mut(); 2];
    let mut contexts = [null_mut(); 2];
    for i in 0..2 {
        assert_eq!(cudaSetDevice(i as i32), CudaErrorT::CudaSuccess);
        assert_eq!(cuCtxGetCurrent(&mut contexts[i]), CUresult::CUDA_SUCCESS);
        assert_eq!(cudaMalloc(&mut buffers[i], 17), CudaErrorT::CudaSuccess);
        assert_eq!(cudaMemset(buffers[i], 7 + i as i32, 17), CudaErrorT::CudaSuccess);
        assert_eq!(cudaDeviceSynchronize(), CudaErrorT::CudaSuccess);
    }
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    let mut stream = null_mut();
    assert_eq!(cudaStreamCreate(&mut stream), CudaErrorT::CudaSuccess);
    for st in [stream, null_mut()] {
        let mode = CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed;
        assert_eq!(cudaStreamBeginCapture(st, mode), CudaErrorT::CudaSuccess);
        let copy = |n| cudaMemcpyPeerAsync(buffers[1], 1, buffers[0], 0, n, st);
        assert_eq!(copy(0), CudaErrorT::CudaSuccess);
        assert_eq!(copy(17), CudaErrorT::CudaErrorStreamCaptureUnsupported);
        assert_eq!(copy(17), CudaErrorT::CudaErrorStreamCaptureInvalidated);
        let mut graph = null_mut();
        assert_eq!(
            cudaStreamEndCapture(st, &mut graph),
            CudaErrorT::CudaErrorStreamCaptureInvalidated
        );
        assert!(graph.is_null());
    }

    assert_eq!(
        cudaStreamBeginCapture(stream, CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed),
        CudaErrorT::CudaSuccess
    );
    let driver_copy = || {
        cuMemcpyPeerAsync(
            buffers[1] as u64, contexts[1], buffers[0] as u64, contexts[0], 17, stream,
        )
    };
    assert_eq!(driver_copy(), CUresult::CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    assert_eq!(driver_copy(), CUresult::CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    let mut graph = null_mut();
    assert_eq!(
        cudaStreamEndCapture(stream, &mut graph),
        CudaErrorT::CudaErrorStreamCaptureInvalidated
    );
    assert_eq!(cudaStreamDestroy(stream), CudaErrorT::CudaSuccess);
    assert_eq!(cudaSetDevice(1), CudaErrorT::CudaSuccess);
    let mut bytes = [0u8; 17];
    assert_eq!(
        cudaMemcpy(bytes.as_mut_ptr().cast(), buffers[1], 17, CudaMemcpyKind::DeviceToHost),
        CudaErrorT::CudaSuccess
    );
    assert_eq!(bytes, [8; 17]);
    assert_eq!(cudaFree(buffers[1]), CudaErrorT::CudaSuccess);
    assert_eq!(cudaSetDevice(0), CudaErrorT::CudaSuccess);
    assert_eq!(cudaFree(buffers[0]), CudaErrorT::CudaSuccess);
}
