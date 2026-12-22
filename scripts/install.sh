#!/usr/bin/env bash
# install.sh — Distro-agnostic installer for AMDA core runtime on Linux x86_64.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/cleett/amda/main/scripts/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/cleett/amda/main/scripts/install.sh | bash -s -- --version 261222.157
#   bash install.sh [--version TAG] [--prefix DIR] [--uninstall]

set -euo pipefail

REPO="cleett/amda"
VERSION=""
PREFIX=""
BIN_DIR=""
UNINSTALL=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)   VERSION="$2"; shift 2 ;;
        --prefix)    PREFIX="$2"; shift 2 ;;
        --bin-dir)   BIN_DIR="$2"; shift 2 ;;
        --uninstall) UNINSTALL=1; shift ;;
        -h|--help)
            cat <<'EOF'
Usage: install.sh [--version TAG] [--prefix DIR] [--bin-dir DIR] [--uninstall]

Installs the clean-room AMDA core runtime (`amda-core-linux-x86_64.tar.gz`),
verifies its SHA-256 checksum, and links `amda`, `amda-nvcc`, and `amda-run`.
EOF
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [[ "${OS_NAME}" != "Linux" || "${ARCH_NAME}" != "x86_64" ]]; then
    echo "ERROR: Prebuilt AMDA core binaries currently target Linux x86_64 (detected ${OS_NAME} ${ARCH_NAME})." >&2
    echo "For macOS or other targets, build from source: cargo build --release --workspace" >&2
    exit 1
fi

if [[ -z "${PREFIX}" ]]; then
    if [[ "$(id -u)" -eq 0 ]]; then
        PREFIX="/opt/amda"
        BIN_DIR="${BIN_DIR:-/usr/local/bin}"
    else
        PREFIX="${HOME}/.local/amda"
        BIN_DIR="${BIN_DIR:-${HOME}/.local/bin}"
    fi
else
    BIN_DIR="${BIN_DIR:-${PREFIX}/bin}"
fi

if [[ "${UNINSTALL}" -eq 1 ]]; then
    for cmd in amda amda-nvcc amda-run; do
        if [[ -L "${BIN_DIR}/${cmd}" ]]; then
            rm -f "${BIN_DIR}/${cmd}"
        fi
    done
    rm -rf "${PREFIX}"
    echo "Uninstalled AMDA from ${PREFIX} and cleaned symlinks in ${BIN_DIR}."
    exit 0
fi

if [[ -z "${VERSION}" ]]; then
    echo "==> Resolving latest AMDA release tag..."
    LATEST_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")"
    VERSION="${LATEST_URL##*/}"
    [[ -n "${VERSION}" && "${VERSION}" != "latest" ]] || {
        echo "ERROR: could not resolve latest release tag; pass --version <TAG>." >&2
        exit 1
    }
fi

BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
TAR_NAME="amda-core-linux-x86_64.tar.gz"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> Downloading AMDA ${VERSION} (${TAR_NAME})..."
curl -fsSL "${BASE_URL}/${TAR_NAME}" -o "${TMP_DIR}/${TAR_NAME}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"

echo "==> Verifying SHA-256 checksum..."
(
    cd "${TMP_DIR}"
    grep "  ${TAR_NAME}$" SHA256SUMS.txt | sha256sum -c -
)

mkdir -p "${PREFIX}" "${BIN_DIR}"
tar -C "${PREFIX}" --strip-components=1 -xzf "${TMP_DIR}/${TAR_NAME}"

for cmd in amda amda-nvcc amda-run; do
    if [[ "${BIN_DIR}" != "${PREFIX}/bin" ]]; then
        ln -sf "${PREFIX}/bin/${cmd}" "${BIN_DIR}/${cmd}"
    fi
done

echo ""
echo "AMDA ${VERSION} installed to ${PREFIX}"
echo "  Binaries : ${BIN_DIR}/{amda,amda-nvcc,amda-run}"
echo "  Check    : ${BIN_DIR}/amda doctor"
echo "  Run CUDA : ${BIN_DIR}/amda-run <cuda-binary> [args...]"
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
    echo "  Note     : add ${BIN_DIR} to your PATH (export PATH=\"${BIN_DIR}:\$PATH\")"
fi
