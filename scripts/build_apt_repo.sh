#!/usr/bin/env bash
# build_apt_repo.sh — Build a signed Debian/Ubuntu APT repository from AMDA `.deb` packages.
#
# Usage:
#   ./scripts/build_apt_repo.sh --deb dist/amda_261216.42_amd64.deb \
#                               --out-dir dist/apt --gpg-key <KEY_ID_OR_FP>
#   ./scripts/build_apt_repo.sh --deb-dir dist/debs --existing-repo dist/apt \
#                               --keep-versions 10 --out-dir dist/site/apt \
#                               --gpg-key <KEY_ID_OR_FP>

set -euo pipefail

OUT_DIR="dist/apt"
DEB_FILES=()
DEB_DIRS=()
EXISTING_REPO=""
KEEP_VERSIONS=10
SUITE="stable"
COMPONENT="main"
ARCH="amd64"
ORIGIN="AMDA"
LABEL="AMDA"
GPG_KEY=""
ALLOW_UNSIGNED=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --deb)            DEB_FILES+=("$2"); shift 2 ;;
        --deb-dir)        DEB_DIRS+=("$2"); shift 2 ;;
        --existing-repo)  EXISTING_REPO="$2"; shift 2 ;;
        --keep-versions)  KEEP_VERSIONS="$2"; shift 2 ;;
        --out-dir)        OUT_DIR="$2"; shift 2 ;;
        --suite)          SUITE="$2"; shift 2 ;;
        --component)      COMPONENT="$2"; shift 2 ;;
        --arch)           ARCH="$2"; shift 2 ;;
        --origin)         ORIGIN="$2"; shift 2 ;;
        --label)          LABEL="$2"; shift 2 ;;
        --gpg-key)        GPG_KEY="$2"; shift 2 ;;
        --allow-unsigned) ALLOW_UNSIGNED=1; shift ;;
        -h|--help)
            cat <<'EOF'
Usage: build_apt_repo.sh [OPTIONS]

Options:
  --deb PATH            Add a `.deb` package (repeatable)
  --deb-dir DIR         Scan `*.deb` files inside DIR (repeatable)
  --existing-repo DIR   Include existing `.deb` packages from DIR/pool
  --keep-versions N     Keep newest N versions in pool (default: 10, 0 = all)
  --out-dir DIR         Output APT repository root (default: dist/apt)
  --suite NAME          APT suite / codename (default: stable)
  --component NAME      APT component (default: main)
  --arch NAME           Target architecture (default: amd64)
  --origin NAME         Release Origin field (default: AMDA)
  --label NAME          Release Label field (default: AMDA)
  --gpg-key KEY_ID      GPG key ID or fingerprint to sign Release / InRelease
  --allow-unsigned      Allow building an unsigned repo when --gpg-key is omitted
EOF
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "${GPG_KEY}" && "${ALLOW_UNSIGNED}" -ne 1 ]]; then
    echo "ERROR: --gpg-key <KEY_ID> is required (pass --allow-unsigned only for local testing)." >&2
    exit 1
fi

if ! [[ "${KEEP_VERSIONS}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --keep-versions must be a non-negative integer (got '${KEEP_VERSIONS}')." >&2
    exit 1
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT
STAGED_DEBS="${WORK_DIR}/debs"
mkdir -p "${STAGED_DEBS}"

stage_deb() {
    local src="$1"
    [[ -f "${src}" ]] || { echo "ERROR: .deb file not found: ${src}" >&2; exit 1; }
    cp -f "${src}" "${STAGED_DEBS}/$(basename "${src}")"
}

if [[ -n "${EXISTING_REPO}" && -d "${EXISTING_REPO}/pool" ]]; then
    while IFS= read -r -d '' existing_deb; do
        stage_deb "${existing_deb}"
    done < <(find "${EXISTING_REPO}/pool" -type f -name '*.deb' -print0)
fi

for dir in "${DEB_DIRS[@]}"; do
    [[ -d "${dir}" ]] || { echo "ERROR: --deb-dir not found: ${dir}" >&2; exit 1; }
    while IFS= read -r -d '' d; do
        stage_deb "${d}"
    done < <(find "${dir}" -maxdepth 1 -type f -name '*.deb' -print0)
done

for deb in "${DEB_FILES[@]}"; do
    stage_deb "${deb}"
done

ALL_DEBS=()
while IFS= read -r deb_path; do
    ALL_DEBS+=("${deb_path}")
done < <(find "${STAGED_DEBS}" -maxdepth 1 -type f -name '*.deb' | LC_ALL=C sort)

if [[ "${#ALL_DEBS[@]}" -eq 0 ]]; then
    echo "ERROR: no .deb files provided (use --deb or --deb-dir)." >&2
    exit 1
fi

extract_deb_version() {
    local deb="$1"
    if command -v dpkg-deb >/dev/null 2>&1; then
        dpkg-deb -f "${deb}" Version 2>/dev/null || basename "${deb}" .deb
    else
        local base
        base="$(basename "${deb}" .deb)"
        base="${base#amda_}"
        echo "${base%_*}"
    fi
}

ver_gt() {
    local a="$1"
    local b="$2"
    if command -v dpkg >/dev/null 2>&1; then
        dpkg --compare-versions "${a}" gt "${b}"
    else
        [[ "$(printf '%s\n%s\n' "${a}" "${b}" | sort -V | tail -n 1)" == "${a}" && "${a}" != "${b}" ]]
    fi
}

# Sort collected .deb files newest-first by Debian package version
SORTED_DEBS=()
for candidate in "${ALL_DEBS[@]}"; do
    cand_ver="$(extract_deb_version "${candidate}")"
    inserted=0
    next_sorted=()
    for existing in "${SORTED_DEBS[@]}"; do
        if [[ "${inserted}" -eq 0 ]]; then
            exist_ver="$(extract_deb_version "${existing}")"
            if ver_gt "${cand_ver}" "${exist_ver}"; then
                next_sorted+=("${candidate}")
                inserted=1
            fi
        fi
        next_sorted+=("${existing}")
    done
    if [[ "${inserted}" -eq 0 ]]; then
        next_sorted+=("${candidate}")
    fi
    SORTED_DEBS=("${next_sorted[@]}")
done

KEPT_DEBS=()
if [[ "${KEEP_VERSIONS}" -gt 0 && "${#SORTED_DEBS[@]}" -gt "${KEEP_VERSIONS}" ]]; then
    for ((i = 0; i < KEEP_VERSIONS; i++)); do
        KEPT_DEBS+=("${SORTED_DEBS[$i]}")
    done
else
    KEPT_DEBS=("${SORTED_DEBS[@]}")
fi

OUT_STAGE="${WORK_DIR}/repo"
POOL_SUBDIR="pool/${COMPONENT}/a/amda"
PKG_DIR="dists/${SUITE}/${COMPONENT}/binary-${ARCH}"
mkdir -p "${OUT_STAGE}/${POOL_SUBDIR}" "${OUT_STAGE}/${PKG_DIR}"

for deb in "${KEPT_DEBS[@]}"; do
    cp -f "${deb}" "${OUT_STAGE}/${POOL_SUBDIR}/$(basename "${deb}")"
done

echo "==> Staged ${#KEPT_DEBS[@]} package(s) in ${POOL_SUBDIR} (keep=${KEEP_VERSIONS})"

(
    cd "${OUT_STAGE}"
    if ! command -v dpkg-scanpackages >/dev/null 2>&1; then
        echo "ERROR: dpkg-scanpackages is required (install dpkg-dev)." >&2
        exit 1
    fi
    dpkg-scanpackages --multiversion "pool" /dev/null > "${PKG_DIR}/Packages"
    gzip -9nc "${PKG_DIR}/Packages" > "${PKG_DIR}/Packages.gz"
)

if command -v apt-ftparchive >/dev/null 2>&1; then
    apt-ftparchive \
        -o "APT::FTPArchive::Release::Origin=${ORIGIN}" \
        -o "APT::FTPArchive::Release::Label=${LABEL}" \
        -o "APT::FTPArchive::Release::Suite=${SUITE}" \
        -o "APT::FTPArchive::Release::Codename=${SUITE}" \
        -o "APT::FTPArchive::Release::Architectures=${ARCH}" \
        -o "APT::FTPArchive::Release::Components=${COMPONENT}" \
        -o "APT::FTPArchive::Release::Description=AMDA Zero-ROCm CUDA Runtime & Compiler for AMD GPUs" \
        release "${OUT_STAGE}/dists/${SUITE}" > "${WORK_DIR}/Release"
    mv "${WORK_DIR}/Release" "${OUT_STAGE}/dists/${SUITE}/Release"
else
    echo "ERROR: apt-ftparchive is required to generate Release metadata (install apt-utils)." >&2
    exit 1
fi

run_gpg() {
    if [[ -n "${APT_GPG_PASSPHRASE:-}" ]]; then
        printf '%s\n' "${APT_GPG_PASSPHRASE}" | gpg --batch --yes --pinentry-mode loopback --passphrase-fd 0 "$@"
    else
        gpg --batch --yes --pinentry-mode loopback "$@"
    fi
}

if [[ -n "${GPG_KEY}" ]]; then
    RELEASE_FILE="${OUT_STAGE}/dists/${SUITE}/Release"
    run_gpg --local-user "${GPG_KEY}" --digest-algo SHA256 --armor --detach-sign \
        -o "${OUT_STAGE}/dists/${SUITE}/Release.gpg" "${RELEASE_FILE}"
    run_gpg --local-user "${GPG_KEY}" --digest-algo SHA256 --clearsign \
        -o "${OUT_STAGE}/dists/${SUITE}/InRelease" "${RELEASE_FILE}"
    gpg --batch --yes --export "${GPG_KEY}" > "${OUT_STAGE}/amda.gpg"
    gpg --batch --yes --armor --export "${GPG_KEY}" > "${OUT_STAGE}/amda.asc"
    echo "==> Signed Release/InRelease and exported amda.gpg + amda.asc with key ${GPG_KEY}"
else
    echo "WARNING: --allow-unsigned set; Release is NOT GPG-signed." >&2
fi

cat > "${OUT_STAGE}/index.html" <<'EOF'
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>AMDA APT Repository</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 780px; margin: 3rem auto; padding: 0 1.25rem; line-height: 1.6; color: #1f2328; }
    pre { background: #f6f8fa; padding: 1rem; border-radius: 6px; overflow-x: auto; border: 1px solid #d0d7de; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9em; }
  </style>
</head>
<body>
  <h1>AMDA APT Repository</h1>
  <p>Signed Debian / Ubuntu packages (<code>amd64</code>) for <a href="https://github.com/cleett/amda">AMDA</a> — Zero-ROCm CUDA runtime &amp; compiler over Linux <code>/dev/kfd</code>.</p>
  <h2>Install on Debian 12+ / Ubuntu 22.04+</h2>
  <pre><code>curl -fsSL https://cleett.github.io/amda/apt/amda.gpg | sudo tee /usr/share/keyrings/amda-archive-keyring.gpg >/dev/null
cat &lt;&lt;'EOT' | sudo tee /etc/apt/sources.list.d/amda.sources >/dev/null
Types: deb
URIs: https://cleett.github.io/amda/apt
Suites: stable
Components: main
Architectures: amd64
Signed-By: /usr/share/keyrings/amda-archive-keyring.gpg
EOT
sudo apt-get update
sudo apt-get install -y amda</code></pre>
  <p>Then verify your GPUs with <code>amda doctor</code> and run unmodified CUDA binaries with <code>amda-run &lt;binary&gt;</code>.</p>
</body>
</html>
EOF

mkdir -p "$(dirname "${OUT_DIR}")"
rm -rf "${OUT_DIR}"
mv "${OUT_STAGE}" "${OUT_DIR}"
echo "==> APT repository written cleanly to ${OUT_DIR}"
