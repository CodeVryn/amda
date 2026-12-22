//! The profile sink is initialized once per process. Keep this test isolated.
use amda_cuda::*;
use std::ptr::null_mut;

#[test]
fn profile_distinguishes_graph_replay_and_topology_changes() {
    use CudaErrorT::CudaSuccess as ok;
    let directory = std::env::temp_dir().join(format!("amda-graph-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("events.jsonl");
    std::env::set_var("AMDA_BACKEND", "mock");
    std::env::set_var("AMDA_PROFILE_LOG", &path);
    std::env::remove_var("AMDA_DISABLE_GRAPH_INPLACE_UPDATE");
    let mut st = null_mut();
    let mut dst = null_mut();
    assert_eq!(cudaStreamCreate(&mut st), ok);
    assert_eq!(cudaMalloc(&mut dst, 16), ok);
    let capture = |nodes| {
        let mode = CudaStreamCaptureMode::cudaStreamCaptureModeRelaxed;
        assert_eq!(cudaStreamBeginCapture(st, mode), ok);
        for i in 0..nodes {
            assert_eq!(cudaMemsetAsync(dst, i + 1, 16, st), ok);
        }
        let mut graph = null_mut();
        assert_eq!(cudaStreamEndCapture(st, &mut graph), ok);
        graph
    };
    let first = capture(1);
    let mut exec = null_mut();
    assert_eq!(cudaGraphInstantiate(&mut exec, first, 0), ok);
    assert_eq!(cudaGraphLaunch(exec, st), ok);
    assert_eq!(cudaStreamSynchronize(st), ok);
    let mut info = CudaGraphExecUpdateResultInfo {
        result: CudaGraphExecUpdateResult::cudaGraphExecUpdateError,
        errorNode: null_mut(),
        errorFromNode: null_mut(),
    };
    assert_eq!(cudaGraphExecUpdate(exec, first, &mut info), ok);
    let second = capture(2);
    assert_eq!(cudaGraphExecUpdate(exec, second, &mut info), ok);
    assert_eq!(cudaGraphLaunch(exec, st), ok);
    assert_eq!(cudaStreamSynchronize(st), ok);
    assert_eq!(cudaGraphExecDestroy(exec), ok);
    assert_eq!(cudaGraphDestroy(first), ok);
    assert_eq!(cudaGraphDestroy(second), ok);
    assert_eq!(cudaFree(dst), ok);
    assert_eq!(cudaStreamDestroy(st), ok);
    let events = amda_runtime::load_profile_events_jsonl(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
    let events: Vec<_> = events.iter().filter(|e| e.category == "graph").collect();
    assert!(events
        .iter()
        .all(|e| !e.hw_timed && e.device == 0 && e.dur_us > 0.0));
    let names: Vec<_> = events.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "capture",
            "instantiate",
            "launch",
            "update_in_place",
            "capture",
            "update_rebuild",
            "launch"
        ]
    );
    assert_eq!(events[4].details, "nodes=2");
    assert_eq!(events[6].details, "steps=2");
}
