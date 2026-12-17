# AMDA APT Repository (`apt install amda`)

AMDA publishes signed `amd64` `.deb` packages for Debian and Ubuntu via GitHub Pages at **`https://cleett.github.io/amda/apt`**.

Supported targets: **Ubuntu 22.04 / 24.04 / 26.04+** and **Debian 12 / 13 / sid** (`x86_64` / `amd64`, baseline `libc6 >= 2.35`, `xz`-compressed `.deb`).

---

## Install via `apt` (End Users)

Add the signing key and DEB822 source file (`amda.sources`), then install `amda`:

```bash
sudo install -d -m 0755 /usr/share/keyrings
curl -fsSL https://cleett.github.io/amda/apt/amda.gpg \
  | sudo tee /usr/share/keyrings/amda-archive-keyring.gpg >/dev/null

cat <<'EOF' | sudo tee /etc/apt/sources.list.d/amda.sources >/dev/null
Types: deb
URIs: https://cleett.github.io/amda/apt
Suites: stable
Components: main
Architectures: amd64
Signed-By: /usr/share/keyrings/amda-archive-keyring.gpg
EOF

sudo apt-get update
sudo apt-get install -y amda
```

Verify installation:

```bash
dpkg --verify amda
amda doctor
amda-run <your-cuda-binary> [args...]
```

---

## Maintainer One-Time Setup

The [`.github/workflows/release-apt.yml`](../.github/workflows/release-apt.yml) workflow automatically rebuilds and publishes the signed APT repository whenever a GitHub Release is published (and supports manual `workflow_dispatch` runs).

Complete these three steps once before the first workflow run:

### 1. Generate a Dedicated APT Signing Key

Use a dedicated RSA-4096 (or Ed25519) signing key solely for the APT repository:

```bash
GNUPGHOME="$(mktemp -d)"
chmod 700 "${GNUPGHOME}"
export GNUPGHOME

gpg --batch --passphrase "" --quick-generate-key \
  "AMDA APT Repository <maintainers@amda.dev>" rsa4096 cert 3y
KEY_FP="$(gpg --list-secret-keys --with-colons | awk -F: '/^fpr:/ { print $10; exit }')"
gpg --batch --passphrase "" --quick-add-key "${KEY_FP}" rsa4096 sign 3y

# Export private key for GitHub Actions secret (back this up offline too)
gpg --armor --export-secret-keys "${KEY_FP}" > /tmp/amda-apt-private.asc
```

### 2. Add the Signing Key to GitHub Secrets

```bash
gh secret set APT_GPG_PRIVATE_KEY --repo cleett/amda < /tmp/amda-apt-private.asc
rm -f /tmp/amda-apt-private.asc
rm -rf "${GNUPGHOME}"
```

*(If you protect the private key with a passphrase, also set `APT_GPG_PASSPHRASE` via `gh secret set APT_GPG_PASSPHRASE --repo cleett/amda`.)*

### 3. Enable GitHub Pages (GitHub Actions Source)

1. Open **Repository Settings -> Pages** on `cleett/amda`.
2. Set **Source** to **GitHub Actions**.
3. Trigger the workflow once to backfill existing releases (such as `261216.42`):
   ```bash
   gh workflow run release-apt.yml --repo cleett/amda
   ```

Subsequent releases (`gh release create ...` or publishing a release in the GitHub UI) automatically:
- Ensure `amda_<version>_amd64.deb` is built (on `ubuntu-22.04`) and attached to the GitHub Release if missing,
- Rebuild `pool/main/a/amda/` and `dists/stable/` (keeping the newest 10 releases by default),
- Sign `Release` -> `Release.gpg` + `InRelease` and export `amda.gpg` / `amda.asc`,
- Smoke-test `apt-get update && apt-get install -y amda && dpkg --verify amda` against the staged repo, and
- Deploy to GitHub Pages (`https://cleett.github.io/amda/apt`).

---

## Building the `.deb` & APT Repo Locally

```bash
# 1. Build Layer 1 core tarball (< 20 MiB gate)
./scripts/package_release.sh --core-only

# 2. Build Debian package (.deb)
./scripts/package_linux.sh --from-tarball dist/amda-core-linux-x86_64.tar.gz

# 3. Build signed APT repo (requires dpkg-dev, apt-utils, gnupg)
./scripts/build_apt_repo.sh \
  --deb dist/amda_*.deb \
  --out-dir dist/apt \
  --gpg-key "<YOUR_GPG_KEY_ID>"
```

---

## Path to Official Debian / Ubuntu Archive (`apt install amda` Without Adding Sources)

Self-hosting on GitHub Pages gives any Debian/Ubuntu user `apt install amda` once they add `amda.sources` + `amda-archive-keyring.gpg`. Getting `amda` directly into official Ubuntu Universe / Debian `main` without a custom source requires:

1. Creating an upstream Debian source package (`debian/control`, `debian/rules`, `debian/copyright`, `debian/changelog`).
2. Replacing any prebuilt/vendored binary blobs (currently the embedded LLVM-compiled `.amda-aot` kernels in `crates/amda-compiler`) with pure from-source builds using Debian-packaged tools so the package meets DFSG rules, plus vendored Rust crates via `dh-cargo`.
3. Filing an Intent to Package (ITP) bug with Debian and finding a Debian Developer (DD) sponsor to upload to `ftp-master`.
