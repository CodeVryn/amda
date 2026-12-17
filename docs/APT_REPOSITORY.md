# AMDA APT repository (`apt install amda`)

AMDA publishes signed `amd64` `.deb` packages for Debian and Ubuntu on GitHub Pages at `https://cleett.github.io/amda/apt`.

Supported distros: Ubuntu 22.04 / 24.04 / 26.04+ and Debian 12 / 13 / sid (`x86_64` / `amd64`, `libc6 >= 2.35`, `xz`-compressed `.deb`).

## Install with `apt`

Add the repository signing key and DEB822 source file (`amda.sources`), then install `amda`:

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

Check the install:

```bash
dpkg --verify amda
amda doctor
amda-run <your-cuda-binary> [args...]
```

## One-time maintainer setup

[`.github/workflows/release-apt.yml`](../.github/workflows/release-apt.yml) rebuilds and publishes the signed APT repository whenever a GitHub Release goes out (and can also be triggered manually via `workflow_dispatch`).

Run these three steps once before the first workflow run:

### 1. Generate an APT signing key

Create a dedicated RSA-4096 (or Ed25519) key used only for signing the APT repository:

```bash
GNUPGHOME="$(mktemp -d)"
chmod 700 "${GNUPGHOME}"
export GNUPGHOME

gpg --batch --passphrase "" --quick-generate-key \
  "AMDA APT Repository <maintainers@amda.dev>" rsa4096 cert 3y
KEY_FP="$(gpg --list-secret-keys --with-colons | awk -F: '/^fpr:/ { print $10; exit }')"
gpg --batch --passphrase "" --quick-add-key "${KEY_FP}" rsa4096 sign 3y

# Export private key for GitHub Actions secret (keep an offline backup too)
gpg --armor --export-secret-keys "${KEY_FP}" > /tmp/amda-apt-private.asc
```

### 2. Add the signing key to GitHub Secrets

```bash
gh secret set APT_GPG_PRIVATE_KEY --repo cleett/amda < /tmp/amda-apt-private.asc
rm -f /tmp/amda-apt-private.asc
rm -rf "${GNUPGHOME}"
```

If you put a passphrase on the private key, set `APT_GPG_PASSPHRASE` as well (`gh secret set APT_GPG_PASSPHRASE --repo cleett/amda`).

### 3. Enable GitHub Pages (GitHub Actions source)

1. Open Repository Settings -> Pages on `cleett/amda`.
2. Set Source to GitHub Actions.
3. Run the workflow once to backfill existing releases (such as `261216.42`):
   ```bash
   gh workflow run release-apt.yml --repo cleett/amda
   ```

From then on, creating a release (`gh release create ...` or publishing through the GitHub UI) will:
- Build `amda_<version>_amd64.deb` on `ubuntu-22.04` and attach it to the GitHub Release if one is not already attached,
- Rebuild `pool/main/a/amda/` and `dists/stable/` (retaining the newest 10 releases by default),
- Sign `Release` into `Release.gpg` and `InRelease` and export `amda.gpg` / `amda.asc`,
- Smoke-test `apt-get update && apt-get install -y amda && dpkg --verify amda` against the staged repo, and
- Publish to GitHub Pages (`https://cleett.github.io/amda/apt`).

## Building the `.deb` and APT repository locally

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

## What official Debian / Ubuntu archive inclusion would take

Hosting on GitHub Pages gives Debian and Ubuntu users `apt install amda` right after adding `amda.sources` and `amda-archive-keyring.gpg`. Getting `amda` into official Debian `main` and Ubuntu Universe (so no extra source file is needed) would require three things:

1. An upstream Debian source package (`debian/control`, `debian/rules`, `debian/copyright`, `debian/changelog`).
2. Building the embedded `.amda-aot` kernels in `crates/amda-compiler` from source during the Debian build using Debian-packaged LLVM tools rather than checking in a prebuilt `.amda-aot` blob (required by DFSG), alongside `dh-cargo` packaging.
3. Filing an Intent to Package (ITP) bug with Debian and finding a Debian Developer (DD) sponsor to upload to `ftp-master`.
