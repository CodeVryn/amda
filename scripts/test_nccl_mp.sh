#!/usr/bin/env bash
# After cargo build --release --workspace, select two or four idle physical KFD ordinals.
# Set CUDA_VISIBLE_DEVICES to their comma-separated ordinals, then run bash scripts/test_nccl_mp.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+(,[0-9]+){1,3}$ ]]; then
    echo "Select two or four KFD ordinals with CUDA_VISIBLE_DEVICES" >&2
    exit 2
fi
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
nranks=${#devices[@]}
if (( nranks != 2 && nranks != 4 )); then
    echo "Expected two or four ranks" >&2
    exit 2
fi
declare -A seen=()
for gpu in "${devices[@]}"; do
    if [[ $gpu == 0?* || -n ${seen[$gpu]:-} ]]; then
        echo "Use distinct decimal ordinals without leading zeros" >&2
        exit 2
    fi
    seen[$gpu]=1
done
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
for rank in "${!devices[@]}"; do
    CUDA_VISIBLE_DEVICES="${devices[rank]}" HIP_VISIBLE_DEVICES="${devices[rank]}" \
        timeout -k 3 60 "$tmp/test" "$rank" "$nranks" < "$tmp/uid" > "$tmp/$rank.log" 2>&1 &
    pids+=("$!")
done
status=0
for rank in "${!pids[@]}"; do
    wait "${pids[rank]}" || {
        echo "Rank $rank on GPU ${devices[rank]} failed with status $?" >&2
        status=1
    }
    cat "$tmp/$rank.log"
done
exit "$status"
