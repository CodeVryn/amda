#!/bin/bash
# Rebuild the gfx1201 prefill modules offline. See docs/GGML_PREFILL_AOT.md.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cd "$src/../../.."
base=crates/amda-compiler/assets/core_builtin.amda-aot
mode=${1:---check}
out=${2:-$base}
case "$mode" in
    --check) ;;
    --update|--full)
        [[ -n ${2:-} && ! -e $out ]] || { echo "Specify a new output file" >&2; exit 2; } ;;
    *) echo "Usage: $0 [--check [bundle] | --update output | --full output]" >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/stage"
for source in "$src"/*.c; do
    name=$(basename "$source" .c)
    clang -target amdgcn-amd-amdhsa -mcpu=gfx1201 -mcode-object-version=5 -nogpulib \
        -O3 -Wall -Werror -ffp-contract=fast -c "$source" -o "$tmp/kernel.o"
    ld.lld -shared --build-id=none "$tmp/kernel.o" -o "$tmp/$name.hsaco"
done
packer=(cargo run -q --locked --release -p amda-compiler --example ggml_prefill_aot -- "$tmp" "$tmp/stage")
if [[ $mode != --check ]]; then
    "${packer[@]}"
    opts=(--merge-aot "$base" --targets gfx1201)
    if [[ $mode == --full ]]; then opts=(--builtin); fi
    cargo run -q --locked --release -p amda-cli -- bundle "${opts[@]}" --from-cache "$tmp/stage" -o "$tmp/candidate"
    "${packer[@]}" "$tmp/candidate"
    cp "$tmp/candidate" "$out"
else
    "${packer[@]}" "$out"
fi
