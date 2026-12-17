#!/usr/bin/env bash
# package_linux.sh — Build native Debian/Ubuntu `.deb` package from AMDA's core release tarball.
#
# Usage:
#   ./scripts/package_linux.sh [--from-tarball dist/amda-core-linux-x86_64.tar.gz] \
#                              [--version 261216.42] [--depends "libc6 (>= 2.35)"] \
#                              [--dist-dir dist]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

DIST_DIR="${REPO_ROOT}/dist"
TARBALL=""
VERSION=""
DEPENDS="libc6 (>= 2.35)"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --from-tarball) TARBALL="$2"; shift 2 ;;
        --version)      VERSION="$2"; shift 2 ;;
        --depends)      DEPENDS="$2"; shift 2 ;;
        --dist-dir)     DIST_DIR="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--from-tarball PATH] [--version CALVER.COUNT] [--depends DEPS] [--dist-dir DIR]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "${VERSION}" ]]; then
    DATE_VER="$(date -u +%y%m%d)"
    REV_COUNT="$(git rev-list --count HEAD 2>/dev/null || echo 1)"
    VERSION="${DATE_VER}.${REV_COUNT}"
fi

# Debian Version must start with a digit and contain only [A-Za-z0-9.+~-]
DEB_VERSION="$(echo "${VERSION}" | tr -cd 'A-Za-z0-9.+~-')"
[[ -n "${TARBALL}" ]] || TARBALL="${DIST_DIR}/amda-core-linux-x86_64.tar.gz"
[[ -f "${TARBALL}" ]] || { echo "ERROR: core tarball not found: ${TARBALL}" >&2; exit 1; }

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

ROOT_DIR="${WORK_DIR}/pkgroot"
CTRL_DIR="${ROOT_DIR}/DEBIAN"
mkdir -p "${ROOT_DIR}/opt" "${ROOT_DIR}/usr/bin" "${CTRL_DIR}"

tar -C "${WORK_DIR}" -xzf "${TARBALL}"
EXTRACTED="$(find "${WORK_DIR}" -mindepth 1 -maxdepth 1 -type d ! -name pkgroot | head -n 1)"
[[ -d "${EXTRACTED}" ]] || { echo "ERROR: unexpected tarball layout in ${TARBALL}" >&2; exit 1; }
mv "${EXTRACTED}" "${ROOT_DIR}/opt/amda"

ln -sf /opt/amda/bin/amda      "${ROOT_DIR}/usr/bin/amda"
ln -sf /opt/amda/bin/amda-nvcc "${ROOT_DIR}/usr/bin/amda-nvcc"
ln -sf /opt/amda/bin/amda-run  "${ROOT_DIR}/usr/bin/amda-run"

mkdir -p "${ROOT_DIR}/opt/amda/share/amda" "${ROOT_DIR}/usr/share/doc/amda"
printf '/opt/amda/lib\n' > "${ROOT_DIR}/opt/amda/share/amda/amda.ld.so.conf"

{
    cat <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: amda
Source: https://github.com/cleett/amda

Files: *
Copyright: 2026 AMDA Contributors
License: Apache-2.0
EOF
    if [[ -f "${REPO_ROOT}/NOTICE" ]]; then
        printf '\n'
        sed 's/^/ /; s/^ $/ ./' "${REPO_ROOT}/NOTICE"
    fi
    if [[ -f "${REPO_ROOT}/LICENSE" ]]; then
        printf '\n'
        sed 's/^/ /; s/^ $/ ./' "${REPO_ROOT}/LICENSE"
    fi
} > "${ROOT_DIR}/usr/share/doc/amda/copyright"
chmod 0644 "${ROOT_DIR}/usr/share/doc/amda/copyright"

INSTALLED_KB="$(du -sk "${ROOT_DIR}/opt" "${ROOT_DIR}/usr" | awk '{s += $1} END {print s}')"

cat > "${CTRL_DIR}/control" <<EOF
Package: amda
Version: ${DEB_VERSION}
Section: devel
Priority: optional
Architecture: amd64
Maintainer: AMDA Maintainers <maintainers@amda.dev>
Installed-Size: ${INSTALLED_KB}
Depends: ${DEPENDS}
Homepage: https://github.com/cleett/amda
Description: Zero-ROCm Rust CUDA runtime & compiler for AMD GPUs
 AMDA runs unmodified CUDA/cuBLAS/cuBLASLt/NCCL/NVML binaries directly over
 Linux /dev/kfd HSA AQL queues and xGMI/PCIe P2P with zero /opt/rocm
 userspace dependencies and an embedded multi-SKU AOT HSACO bundle.
EOF

cat > "${CTRL_DIR}/postinst" <<'EOF'
#!/bin/sh
set -e
echo "AMDA installed to /opt/amda (CLI symlinks in /usr/bin)."
echo "  Check GPUs : amda doctor"
echo "  Run CUDA   : amda-run <your-cuda-binary> [args...]"
EOF
chmod 0755 "${CTRL_DIR}/postinst"

# Generate DEBIAN/md5sums for dpkg --verify compatibility
(
    cd "${ROOT_DIR}"
    if command -v md5sum >/dev/null 2>&1; then
        find . -path ./DEBIAN -prune -o -type f -print | sed 's|^\./||' | LC_ALL=C sort | xargs -r md5sum > "${CTRL_DIR}/md5sums"
    elif command -v md5 >/dev/null 2>&1; then
        find . -path ./DEBIAN -prune -o -type f -print | sed 's|^\./||' | LC_ALL=C sort | while IFS= read -r f; do
            printf '%s  %s\n' "$(md5 -q "${f}")" "${f}"
        done > "${CTRL_DIR}/md5sums"
    fi
)
[[ ! -f "${CTRL_DIR}/md5sums" ]] || chmod 0644 "${CTRL_DIR}/md5sums"

mkdir -p "${DIST_DIR}"
DEB_OUT="${DIST_DIR}/amda_${DEB_VERSION}_amd64.deb"
rm -f "${DEB_OUT}"

if command -v dpkg-deb >/dev/null 2>&1; then
    dpkg-deb -Zxz --build --root-owner-group "${ROOT_DIR}" "${DEB_OUT}"
else
    # Portable ar + gzip fallback when building on macOS/non-Debian hosts
    AR_DIR="${WORK_DIR}/ar"
    mkdir -p "${AR_DIR}"
    printf '2.0\n' > "${AR_DIR}/debian-binary"
    (cd "${CTRL_DIR}" && COPYFILE_DISABLE=1 tar --numeric-owner -czf "${AR_DIR}/control.tar.gz" .)
    (cd "${ROOT_DIR}" && COPYFILE_DISABLE=1 tar --numeric-owner --exclude='./DEBIAN' -czf "${AR_DIR}/data.tar.gz" .)
    (cd "${AR_DIR}" && ar r "${DEB_OUT}" debian-binary control.tar.gz data.tar.gz) >/dev/null 2>&1
    # Convert absolute path if relative was passed
    [[ -f "${DEB_OUT}" ]] || cp "${AR_DIR}/$(basename "${DEB_OUT}")" "${DEB_OUT}"
fi

DEB_BYTES="$(wc -c < "${DEB_OUT}" | tr -d ' ')"
DEB_MIB="$(awk -v b="${DEB_BYTES}" 'BEGIN { printf "%.2f", b / (1024.0 * 1024.0) }')"
MAX_BYTES=$((20 * 1024 * 1024))

echo "==> Debian Package: ${DEB_OUT} (${DEB_BYTES} bytes, ${DEB_MIB} MiB)"
if [[ "${DEB_BYTES}" -ge "${MAX_BYTES}" ]]; then
    echo "ERROR: .deb (${DEB_BYTES} B) exceeds 20 MiB gate (${MAX_BYTES} B)!" >&2
    exit 1
fi
echo "    [<20 MiB .deb Gate : PASS]"
