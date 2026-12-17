#!/usr/bin/env bash
# package_release.sh — Build AMDA's Two-Layer Distribution:
#   Layer 1: dist/amda-core-<os>-<arch>.tar.gz  (hard gate: < 25 MiB compressed)
#            Contains stripped drop-in CUDA/cuBLAS/cuBLASLt/NCCL/NVML/NVRTC/compat shims, `amda` CLI,
#            embedded multi-SKU LZ4 AOT HSACO bundle, Tier 0 native ISA JIT, and headers.
#            Requires ZERO `/opt/rocm` userspace and ZERO host LLVM (`llc` / `ld.lld`).
#   Layer 2: dist/amda-llvm-sidecar-<os>-<arch>.tar.gz  (optional Tier 1 LLVM Sidecar)
#            Extracts into the same prefix (`sidecar/bin/{opt,llc,ld.lld}` + `sidecar/lib/`)
#            and is auto-discovered by `LlvmToolchain::discover()` with zero env vars.
#
# Usage:
#   ./scripts/package_release.sh [--core-only] [--skip-build] [--dist-dir dist]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CORE_ONLY=0
SKIP_BUILD=0
DIST_DIR="${REPO_ROOT}/dist"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --core-only)  CORE_ONLY=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --dist-dir)   DIST_DIR="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

OS_NAME="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH_NAME="$(uname -m)"
PLATFORM="${OS_NAME}-${ARCH_NAME}"

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    echo "==> Building release workspace..."
    cargo build --release --workspace
fi

CORE_NAME="amda-core-${PLATFORM}"
CORE_STAGE="${DIST_DIR}/${CORE_NAME}"
rm -rf "${CORE_STAGE}" "${DIST_DIR}/${CORE_NAME}.tar.gz"
mkdir -p "${CORE_STAGE}/bin" "${CORE_STAGE}/lib" "${CORE_STAGE}/include" "${CORE_STAGE}/share/amda/aot" "${CORE_STAGE}/share/doc/amda"

strip_bin() {
    local target_file="$1"
    if [[ "${OS_NAME}" == "darwin" ]]; then
        strip -x "${target_file}" 2>/dev/null || true
    else
        strip --strip-unneeded "${target_file}" 2>/dev/null || strip "${target_file}" 2>/dev/null || true
    fi
}

cp "${REPO_ROOT}/target/release/amda" "${CORE_STAGE}/bin/amda"
chmod +x "${CORE_STAGE}/bin/amda"
strip_bin "${CORE_STAGE}/bin/amda"
cp "${REPO_ROOT}/scripts/amda-nvcc" "${CORE_STAGE}/bin/amda-nvcc"
chmod +x "${CORE_STAGE}/bin/amda-nvcc"
cp "${REPO_ROOT}/scripts/amda-run" "${CORE_STAGE}/bin/amda-run"
chmod +x "${CORE_STAGE}/bin/amda-run"
cp "${REPO_ROOT}/LICENSE" "${CORE_STAGE}/share/doc/amda/LICENSE"
cp "${REPO_ROOT}/NOTICE" "${CORE_STAGE}/share/doc/amda/NOTICE"

if [[ "${OS_NAME}" == "darwin" ]]; then
    LIB_EXT="dylib"
else
    LIB_EXT="so"
fi

for crate_lib in libamda_cuda libamda_cublas libamda_nccl libamda_nvml libamda_nvrtc libamda_compat; do
    cp "${REPO_ROOT}/target/release/${crate_lib}.${LIB_EXT}" "${CORE_STAGE}/lib/${crate_lib}.${LIB_EXT}"
    strip_bin "${CORE_STAGE}/lib/${crate_lib}.${LIB_EXT}"
done

# Drop-in NVIDIA CUDA 12/13, NCCL 2, NVRTC, & companion SONAME symlinks
(
    cd "${CORE_STAGE}/lib"
    if [[ "${OS_NAME}" == "darwin" ]]; then
        ln -sf libamda_cuda.dylib libcuda.dylib
        ln -sf libamda_cuda.dylib libcudart.dylib
        ln -sf libamda_cublas.dylib libcublas.dylib
        ln -sf libamda_cublas.dylib libcublasLt.dylib
        ln -sf libamda_nccl.dylib libnccl.dylib
        ln -sf libamda_nccl.dylib libnccl.2.dylib
        ln -sf libamda_nvml.dylib libnvidia-ml.dylib
        ln -sf libamda_nvrtc.dylib libnvrtc.dylib
        ln -sf libamda_nvrtc.dylib libnvrtc.12.dylib
        ln -sf libamda_nvrtc.dylib libnvrtc.13.dylib
        ln -sf libamda_compat.dylib libcurand.dylib
        ln -sf libamda_compat.dylib libcudnn.dylib
        ln -sf libamda_compat.dylib libcusparse.dylib
        ln -sf libamda_compat.dylib libcusolver.dylib
        ln -sf libamda_compat.dylib libcufft.dylib
    else
        ln -sf libamda_cuda.so libcuda.so.1
        ln -sf libcuda.so.1 libcuda.so
        ln -sf libamda_cuda.so libcudart.so.12
        ln -sf libamda_cuda.so libcudart.so.13
        ln -sf libcudart.so.12 libcudart.so
        ln -sf libamda_cublas.so libcublas.so.12
        ln -sf libamda_cublas.so libcublas.so.13
        ln -sf libcublas.so.12 libcublas.so
        ln -sf libamda_cublas.so libcublasLt.so.12
        ln -sf libamda_cublas.so libcublasLt.so.13
        ln -sf libcublasLt.so.12 libcublasLt.so
        ln -sf libamda_nccl.so libnccl.so.2
        ln -sf libnccl.so.2 libnccl.so
        ln -sf libamda_nvml.so libnvidia-ml.so.1
        ln -sf libnvidia-ml.so.1 libnvidia-ml.so
        ln -sf libamda_nvrtc.so libnvrtc.so.12
        ln -sf libamda_nvrtc.so libnvrtc.so.13
        ln -sf libnvrtc.so.12 libnvrtc.so
        ln -sf libamda_nvrtc.so libnvrtc-builtins.so
        for soname in \
            libcurand.so libcurand.so.10 \
            libcudnn.so libcudnn.so.9 \
            libcusparse.so libcusparse.so.12 \
            libcusparseLt.so libcusparseLt.so.0 \
            libcusolver.so libcusolver.so.11 libcusolver.so.12 \
            libcufft.so libcufft.so.11 libcufft.so.12 \
            libnvJitLink.so libnvJitLink.so.12 libnvJitLink.so.13 \
            libcufile.so libcufile.so.0 \
            libcupti.so libcupti.so.12 libcupti.so.13 \
            libnvToolsExt.so libnvToolsExt.so.1 \
            libnvshmem_host.so libnvshmem_host.so.3; do
            ln -sf libamda_compat.so "${soname}"
        done
    fi
)

# Public & drop-in C/C++ headers
cp "${REPO_ROOT}/crates/amda-cuda/include/amda_cuda.h" "${CORE_STAGE}/include/amda_cuda.h"
cp "${REPO_ROOT}/crates/amda-cuda/include/amda_cuda_device.h" "${CORE_STAGE}/include/amda_cuda_device.h"
cp "${REPO_ROOT}/crates/amda-cublas/include/amda_cublas.h" "${CORE_STAGE}/include/amda_cublas.h"
cp "${REPO_ROOT}/crates/amda-nccl/include/amda_nccl.h" "${CORE_STAGE}/include/amda_nccl.h"
cp "${REPO_ROOT}/crates/amda-nvml/include/amda_nvml.h" "${CORE_STAGE}/include/amda_nvml.h"
(
    cd "${CORE_STAGE}/include"
    ln -sf amda_cuda.h cuda.h
    ln -sf amda_cuda_device.h cuda_runtime.h
    ln -sf amda_cuda_device.h cuda_fp16.h
    ln -sf amda_cublas.h cublas_v2.h
    ln -sf amda_cublas.h cublasLt.h
    ln -sf amda_nccl.h nccl.h
    ln -sf amda_nvml.h nvml.h
)

CORE_TAR="${DIST_DIR}/${CORE_NAME}.tar.gz"
tar -C "${DIST_DIR}" -czf "${CORE_TAR}" "${CORE_NAME}"

CORE_BYTES="$(wc -c < "${CORE_TAR}" | tr -d ' ')"
CORE_MIB="$(awk -v b="${CORE_BYTES}" 'BEGIN { printf "%.2f", b / (1024.0 * 1024.0) }')"
CORE_UNCOMP_KB="$(du -sk "${CORE_STAGE}" | awk '{print $1}')"
MAX_CORE_BYTES=$((25 * 1024 * 1024))

echo "==> Layer 1 Core Package: ${CORE_TAR}"
echo "    Unpacked directory : ${CORE_UNCOMP_KB} KiB"
echo "    Compressed tarball : ${CORE_BYTES} bytes (${CORE_MIB} MiB)"

if [[ "${CORE_BYTES}" -ge "${MAX_CORE_BYTES}" ]]; then
    echo "ERROR: Core package (${CORE_BYTES} B) exceeds 25 MiB gate (${MAX_CORE_BYTES} B)!" >&2
    exit 1
fi
echo "    [<25 MiB Core Gate : PASS]"

if [[ "${CORE_ONLY}" -eq 1 ]]; then
    exit 0
fi

# ---------------------------------------------------------------------------
# Layer 2: Optional Tier 1 LLVM Sidecar (`sidecar/bin/{opt,llc,ld.lld}`)
# ---------------------------------------------------------------------------
find_tool() {
    local candidates=("$@")
    local dirs=()
    IFS=':' read -ra pdirs <<< "${PATH:-}"
    dirs+=("${pdirs[@]}" "/opt/rocm/llvm/bin" "/usr/lib/llvm-22/bin" "/usr/lib/llvm-21/bin" "/usr/lib/llvm-20/bin" "/usr/lib/llvm-19/bin" "/usr/lib/llvm-18/bin" "/opt/homebrew/opt/llvm/bin" "/usr/local/opt/llvm/bin")
    for d in "${dirs[@]}"; do
        [[ -d "${d}" ]] || continue
        for c in "${candidates[@]}"; do
            if [[ -x "${d}/${c}" ]]; then
                echo "${d}/${c}"
                return 0
            fi
        done
    done
    return 1
}

LLC_BIN="${AMDA_LLC:-$(find_tool llc llc-22 llc-21 llc-20 llc-19 llc-18 || true)}"
OPT_BIN="${AMDA_OPT:-$(find_tool opt opt-22 opt-21 opt-20 opt-19 opt-18 || true)}"
LLD_BIN="${AMDA_LLD:-$(find_tool ld.lld ld.lld-22 ld.lld-21 ld.lld-20 ld.lld-19 ld.lld-18 || true)}"
CLANG_BIN="${AMDA_CLANG:-$(find_tool clang++-22 clang++-21 clang++-20 clang++-19 clang++-18 clang++ || true)}"
if [[ -z "${LLD_BIN}" ]] && command -v rustc >/dev/null 2>&1; then
    RS_SYS="$(rustc --print sysroot)"
    RS_HOST="$(rustc -vV | sed -n 's/^host: //p')"
    RS_LLD="${RS_SYS}/lib/rustlib/${RS_HOST}/bin/gcc-ld/ld.lld"
    [[ -x "${RS_LLD}" ]] && LLD_BIN="${RS_LLD}"
fi

if [[ -z "${LLC_BIN}" || -z "${LLD_BIN}" ]]; then
    echo "==> Skipping Layer 2 LLVM Sidecar (llc or ld.lld not present on build host)"
    exit 0
fi

SIDECAR_NAME="amda-llvm-sidecar-${PLATFORM}"
SIDECAR_STAGE="${DIST_DIR}/${SIDECAR_NAME}"
rm -rf "${SIDECAR_STAGE}" "${DIST_DIR}/${SIDECAR_NAME}.tar.gz"
mkdir -p "${SIDECAR_STAGE}/sidecar/bin" "${SIDECAR_STAGE}/sidecar/libexec" "${SIDECAR_STAGE}/sidecar/lib"

stage_sidecar_tool() {
    local src="$1"
    local dst_name="$2"
    [[ -n "${src}" && -x "${src}" ]] || return 0
    cp -L "${src}" "${SIDECAR_STAGE}/sidecar/libexec/${dst_name}"
    chmod +x "${SIDECAR_STAGE}/sidecar/libexec/${dst_name}"
    strip_bin "${SIDECAR_STAGE}/sidecar/libexec/${dst_name}"

    if [[ "${OS_NAME}" == "linux" ]] && command -v ldd >/dev/null 2>&1; then
        ldd "${src}" 2>/dev/null | awk '/=> \// {print $3}' | while read -r dep; do
            case "${dep}" in
                /lib/*|/lib64/*|/usr/lib/x86_64-linux-gnu/libc.so*|/usr/lib/x86_64-linux-gnu/libm.so*|/usr/lib/x86_64-linux-gnu/libpthread.so*|/usr/lib/x86_64-linux-gnu/libdl.so*|/usr/lib/x86_64-linux-gnu/librt.so*)
                    ;;
                *)
                    if [[ -f "${dep}" ]]; then
                        local base
                        base="$(basename "${dep}")"
                        if [[ ! -f "${SIDECAR_STAGE}/sidecar/lib/${base}" ]]; then
                            cp -L "${dep}" "${SIDECAR_STAGE}/sidecar/lib/${base}"
                            strip_bin "${SIDECAR_STAGE}/sidecar/lib/${base}"
                        fi
                    fi
                    ;;
            esac
        done
    fi

    cat > "${SIDECAR_STAGE}/sidecar/bin/${dst_name}" <<EOF
#!/usr/bin/env bash
SELF_DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
if [[ "\$(uname -s)" == "Darwin" ]]; then
    export DYLD_LIBRARY_PATH="\${SELF_DIR}/../lib\${DYLD_LIBRARY_PATH:+:\${DYLD_LIBRARY_PATH}}"
else
    export LD_LIBRARY_PATH="\${SELF_DIR}/../lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
fi
exec "\${SELF_DIR}/../libexec/${dst_name}" "\$@"
EOF
    chmod +x "${SIDECAR_STAGE}/sidecar/bin/${dst_name}"
}

echo "==> Staging Layer 2 Optional Tier 1 LLVM Sidecar..."
stage_sidecar_tool "${LLC_BIN}" "llc"
stage_sidecar_tool "${OPT_BIN}" "opt"
stage_sidecar_tool "${LLD_BIN}" "ld.lld"
stage_sidecar_tool "${CLANG_BIN}" "clang++"
if [[ -n "${CLANG_BIN}" && -x "${CLANG_BIN}" ]]; then
    CLANG_RES_DIR="$("${CLANG_BIN}" -print-resource-dir 2>/dev/null || true)"
    if [[ -n "${CLANG_RES_DIR}" && -d "${CLANG_RES_DIR}/include" ]]; then
        CLANG_VER_DIR="$(basename "${CLANG_RES_DIR}")"
        mkdir -p "${SIDECAR_STAGE}/sidecar/lib/clang/${CLANG_VER_DIR}"
        cp -RL "${CLANG_RES_DIR}/include" "${SIDECAR_STAGE}/sidecar/lib/clang/${CLANG_VER_DIR}/include"
    fi
fi

SIDECAR_TAR="${DIST_DIR}/${SIDECAR_NAME}.tar.gz"
tar -C "${DIST_DIR}" -czf "${SIDECAR_TAR}" "${SIDECAR_NAME}"
SIDECAR_BYTES="$(wc -c < "${SIDECAR_TAR}" | tr -d ' ')"
SIDECAR_MIB="$(awk -v b="${SIDECAR_BYTES}" 'BEGIN { printf "%.2f", b / (1024.0 * 1024.0) }')"
echo "==> Layer 2 Sidecar Package: ${SIDECAR_TAR} (${SIDECAR_MIB} MiB)"
