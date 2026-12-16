#!/usr/bin/env bash
# hardware_report.sh — Generate a structured hardware test report for contributor PRs.
#
# Runs amda info, the full bench suite, and Stage 0 workspace tests on the current GPU,
# then writes a Markdown report to docs/hardware_reports/<gpu>-<date>-<short_sha>.md.
#
# Usage:
#   ./scripts/hardware_report.sh [--iters N] [--target gfx1100|gfx942|...]
#
# Output file is printed to stdout at the end. Include it in your PR under docs/hardware_reports/.
#
# Environment variables (optional):
#   AMDA_ALLOW_ANY_KFD_GPU=1   Accept any supported AMD GPU (not just MI300X/MI325X).
#   AMDA_LLC / AMDA_OPT / AMDA_LLD   Override LLVM tool paths.
#   AMDA_TIER                  Force JIT tier for bench (0 or 1); default is unset (auto).
#   AMDA_TRACE                 Set to 1 to include trace output in report.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BENCH_ITERS=50
BENCH_TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --iters) BENCH_ITERS="$2"; shift 2 ;;
        --target) BENCH_TARGET="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
ts() { date -u "+%Y-%m-%dT%H:%M:%SZ"; }

find_llvm_bin() {
    local candidates=("$@")
    local dirs=()
    IFS=':' read -ra path_dirs <<< "${PATH:-}"
    dirs+=("${path_dirs[@]}" "/opt/rocm/llvm/bin" "/usr/local/opt/llvm/bin")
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

if [[ -z "${AMDA_LLC:-}" ]]; then
    AMDA_LLC="$(find_llvm_bin llc llc-22 llc-21 llc-20 llc-19 llc-18 llc-17 || true)"
fi
if [[ -z "${AMDA_OPT:-}" ]]; then
    if [[ -n "${AMDA_LLC:-}" && -x "${AMDA_LLC/llc/opt}" ]]; then
        AMDA_OPT="${AMDA_LLC/llc/opt}"
    else
        AMDA_OPT="$(find_llvm_bin opt opt-22 opt-21 opt-20 opt-19 opt-18 opt-17 || true)"
    fi
fi
if [[ -z "${AMDA_LLD:-}" ]]; then
    AMDA_LLD="$(find_llvm_bin ld.lld ld.lld-22 ld.lld-21 ld.lld-20 ld.lld-19 ld.lld-18 ld.lld-17 || true)"
    if [[ -z "${AMDA_LLD:-}" ]] && command -v rustc >/dev/null 2>&1; then
        RUST_SYSROOT="$(rustc --print sysroot)"
        RUST_HOST="$(rustc -vV | sed -n 's/^host: //p')"
        RUST_LLD="${RUST_SYSROOT}/lib/rustlib/${RUST_HOST}/bin/gcc-ld/ld.lld"
        [[ -x "${RUST_LLD}" ]] && AMDA_LLD="${RUST_LLD}"
    fi
fi
export AMDA_OPT AMDA_LLC AMDA_LLD

# ---------------------------------------------------------------------------
# Identify GPU and backend
# ---------------------------------------------------------------------------
HAS_KFD=0
DETECTED_GFX=""
DETECTED_VRAM_MIB=0
DETECTED_SIMD=0
DETECTED_XCC=0
BACKEND="mock"

if [[ -r /dev/kfd && -w /dev/kfd ]]; then
    HAS_KFD=1
    BACKEND="kfd"
    for prop in /sys/class/kfd/kfd/topology/nodes/*/properties; do
        [[ -f "${prop}" ]] || continue
        gfx_ver="$(awk '$1 == "gfx_target_version" { print $2; exit }' "${prop}")"
        simd_cnt="$(awk '$1 == "simd_count" { print $2; exit }' "${prop}")"
        [[ -z "${gfx_ver}" || "${gfx_ver}" == "0" || -z "${simd_cnt}" || "${simd_cnt}" == "0" ]] && continue
        # Map gfx_target_version to gfx string
        case "${gfx_ver}" in
            90008)   g="gfx908"  ;;
            90010)   g="gfx90a"  ;;
            904*)    g="gfx942"  ;;
            905*)    g="gfx950"  ;;
            1003*)   g="gfx1030" ;;
            110000)  g="gfx1100" ;;
            110001)  g="gfx1101" ;;
            110002)  g="gfx1102" ;;
            1100*)   g="gfx1103" ;;
            110500)  g="gfx1150" ;;
            1105*)   g="gfx1151" ;;
            120000)     g="gfx1200" ;;
            12000[1-9]) g="gfx1201" ;;
            1201*)      g="gfx1201" ;;
            *)       g="gfx${gfx_ver}" ;;
        esac
        DETECTED_GFX="${g}"
        DETECTED_SIMD="${simd_cnt}"
        DETECTED_XCC="$(awk '$1 == "num_xcc" { print $2; exit }' "${prop}")"
        DETECTED_XCC="${DETECTED_XCC:-1}"
        node_dir="$(dirname "${prop}")"
        for bank in "${node_dir}"/mem_banks/*/properties; do
            [[ -f "${bank}" ]] || continue
            heap="$(awk '$1 == "heap_type" { print $2; exit }' "${bank}")"
            [[ "${heap}" == "1" || "${heap}" == "2" ]] || continue
            sz="$(awk '$1 == "size_in_bytes" { print $2; exit }' "${bank}")"
            if [[ -n "${sz}" ]]; then
                DETECTED_VRAM_MIB=$(( DETECTED_VRAM_MIB + sz / 1048576 ))
            fi
        done
        break
    done
fi

if [[ -z "${DETECTED_GFX}" ]]; then
    DETECTED_GFX="${BENCH_TARGET:-gfx1100}"
    BACKEND="mock"
fi
[[ -z "${BENCH_TARGET}" ]] && BENCH_TARGET="${DETECTED_GFX}"

# ---------------------------------------------------------------------------
# Output file
# ---------------------------------------------------------------------------
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo "nogit")"
REPORT_DATE="$(date -u "+%Y%m%d")"
REPORT_DIR="${REPO_ROOT}/docs/hardware_reports"
mkdir -p "${REPORT_DIR}"
REPORT_FILE="${REPORT_DIR}/${DETECTED_GFX}-${REPORT_DATE}-${GIT_SHA}.md"
TMP_LOG="$(mktemp /tmp/amda-report.XXXXXX)"
trap 'rm -f "${TMP_LOG}"' EXIT

log() { printf '%s\n' "$@" | tee -a "${TMP_LOG}"; }
log_code() {
    printf '```\n' | tee -a "${TMP_LOG}"
    tee -a "${TMP_LOG}"
    printf '```\n' | tee -a "${TMP_LOG}"
}

# ---------------------------------------------------------------------------
# Collect system info
# ---------------------------------------------------------------------------
OS_NAME="$(uname -s)"
KERNEL_VER="$(uname -r)"
CPU_MODEL="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | xargs || sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'unknown')"
RUST_VER="$(rustc --version 2>/dev/null || echo 'not found')"
LLC_VER="$( "${AMDA_LLC:-/nonexistent}" --version 2>/dev/null | head -1 || echo 'not found')"
CARGO_FEATURES=""

AMDGPU_DKMS="$(dpkg -l amdgpu-dkms 2>/dev/null | awk '/^ii/ {print $3}' || echo 'n/a')"

# Build CLI if not already built
if [[ ! -x "${REPO_ROOT}/target/release/amda" ]]; then
    echo "Building amda-cli release binary..." >&2
    cargo build --release -p amda-cli 2>&1 | tail -5
fi
AMDA_CLI="${REPO_ROOT}/target/release/amda"

# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------
echo "Running workspace tests..." >&2
TEST_STATUS="PASS"
TEST_OUTPUT="$(AMDA_BACKEND=mock RUSTFLAGS="-D warnings" cargo test --workspace 2>&1)" || TEST_STATUS="FAIL"

echo "Running amda info..." >&2
INFO_OUTPUT="$(AMDA_BACKEND="${BACKEND}" "${AMDA_CLI}" info 2>&1)" || true

echo "Running bench (--iters ${BENCH_ITERS} --target ${BENCH_TARGET})..." >&2
BENCH_ARGS=("--iters" "${BENCH_ITERS}" "--target" "${BENCH_TARGET}")
BENCH_STATUS="PASS"
BENCH_OUTPUT="$(AMDA_BACKEND="${BACKEND}" "${AMDA_CLI}" bench "${BENCH_ARGS[@]}" 2>&1)" || BENCH_STATUS="FAIL"

# ---------------------------------------------------------------------------
# Write Markdown report
# ---------------------------------------------------------------------------
{
cat <<EOF
# AMDA Hardware Report — ${DETECTED_GFX}

| Field | Value |
| --- | --- |
| **GPU ISA** | \`${DETECTED_GFX}\` |
| **VRAM** | ${DETECTED_VRAM_MIB} MiB |
| **SIMD count** | ${DETECTED_SIMD} |
| **XCC count** | ${DETECTED_XCC} |
| **Backend** | ${BACKEND} |
| **Commit** | \`${GIT_SHA}\` |
| **Date (UTC)** | $(ts) |
| **OS** | ${OS_NAME} ${KERNEL_VER} |
| **CPU** | ${CPU_MODEL} |
| **Rust** | ${RUST_VER} |
| **llc** | ${LLC_VER} |
| **amdgpu-dkms** | ${AMDGPU_DKMS} |
| **cargo test** | **${TEST_STATUS}** |
| **amda bench** | **${BENCH_STATUS}** |

## amda info

\`\`\`
${INFO_OUTPUT}
\`\`\`

## Bench Results (--iters ${BENCH_ITERS} --target ${BENCH_TARGET})

\`\`\`
${BENCH_OUTPUT}
\`\`\`

## cargo test --workspace

\`\`\`
$(echo "${TEST_OUTPUT}" | tail -40)
\`\`\`
EOF
} > "${REPORT_FILE}"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "================================================================"
if [[ "${TEST_STATUS}" == "PASS" && "${BENCH_STATUS}" == "PASS" ]]; then
    echo " Hardware report PASSED — ${DETECTED_GFX} / ${BACKEND}"
else
    echo " Hardware report COMPLETED WITH FAILURES"
    echo "   cargo test : ${TEST_STATUS}"
    echo "   amda bench : ${BENCH_STATUS}"
fi
echo " Report written to: ${REPORT_FILE}"
echo "================================================================"
echo ""
echo "To include in your PR, commit this file:"
echo "  git add ${REPORT_FILE}"
echo "  git commit -m 'hardware: add ${DETECTED_GFX} test report (${GIT_SHA})'"
