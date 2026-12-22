#!/usr/bin/env bash
# After cargo build --release --workspace, select two idle physical KFD ordinals.
# Set CUDA_VISIBLE_DEVICES to the two ordinals, then run bash scripts/test_nccl_mp.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! ${CUDA_VISIBLE_DEVICES:-} =~ ^([0-9]+),([0-9]+)$ || ${BASH_REMATCH[1]} == "${BASH_REMATCH[2]}" ]]; then
    echo "Select two distinct KFD ordinals with CUDA_VISIBLE_DEVICES" >&2
    exit 2
fi
devices=("${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}")
build=${CARGO_TARGET_DIR:-target}/release
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
bash scripts/install_dropin_shims.sh "$build" "$tmp/lib" > "$tmp/shims.log"
export LD_LIBRARY_PATH="$tmp/lib:${LD_LIBRARY_PATH:-}" AMDA_BACKEND=kfd
cc -std=c11 -O2 -Wall -Wextra -Werror -Icrates/amda-cuda/include -Icrates/amda-nccl/include \
    examples/c_nccl_mp_allreduce.c -L"$build" -lamda_nccl -lamda_cuda -o "$tmp/test"
# Keep the standard boundary but use small staging buffers to exercise multiple chunks.
export AMDA_NCCL_ONESHOT_MAX_BYTES=2097152 AMDA_NCCL_MP_STAGE_MB=4
unset AMDA_NCCL_DISABLE_XGMI AMDA_NCCL_INPROC_ONLY AMDA_DISABLE_COMPUTE_DTOD
# Global synchronization can hide missing release fences on the staged path.
unset AMDA_ASYNC_SYSTEM_FENCE AMDA_SYNC_LAUNCH
"$tmp/test" id > "$tmp/uid"
pids=()
for rank in 0 1; do
    CUDA_VISIBLE_DEVICES="${devices[rank]}" HIP_VISIBLE_DEVICES="${devices[rank]}" \
        timeout -k 3 60 "$tmp/test" "$rank" < "$tmp/uid" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
