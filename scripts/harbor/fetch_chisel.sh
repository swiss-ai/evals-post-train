#!/bin/bash
# Fetch chisel (github.com/jpillora/chisel, MIT) for --model-tunnel (scripts/harbor/model_tunnel.py)
# into CHISEL_DIR, checked against the release's sha256 (pinned here). Run on a login node (needs
# internet); idempotent. Both architectures, since the client runs on the node: arm64 for the GH200
# nodes, amd64 for x86 ones. The server in the sandbox is not fetched: the OpenSandbox server mounts
# it (same version) at /opt/rl-tools/chisel/<version>/chisel.
#   CHISEL_DIR=$SCRATCH/chisel bash scripts/harbor/fetch_chisel.sh
# Leaves chisel_<version>_linux_{amd64,arm64} in CHISEL_DIR, the layout --model-tunnel expects.
# The prebuilt eval image (containers/Dockerfile.eval) runs this at build time into /opt/chisel (CHISEL_DIR).
# Taken from swiss-ai/rl-infra backends/nemo-rl/apertus2/fetch-chisel.sh.
set -euo pipefail
CHISEL_VERSION="1.12.0"  # keep in sync with CHISEL_VERSION in model_tunnel.py
CHISEL_DIR="${CHISEL_DIR:?set CHISEL_DIR}"
declare -A SHA256=(  # chisel_1.12.0_checksums.txt
    [amd64]=f3f180f1d93aa72cce4e6386f98cc06569a0146fbd65eb4423cf83e6434bcfe6
    [arm64]=2ec6152cd2c74fe0146d4d79e4e7aa174521368c56e433d55e023a92ea404ec3
)
mkdir -p "${CHISEL_DIR}"
for arch in amd64 arm64; do
    f="${CHISEL_DIR}/chisel_${CHISEL_VERSION}_linux_${arch}"
    [[ -x "${f}" ]] && continue
    curl -fsSL -o "${f}.gz" \
        "https://github.com/jpillora/chisel/releases/download/v${CHISEL_VERSION}/chisel_${CHISEL_VERSION}_linux_${arch}.gz"
    echo "${SHA256[${arch}]}  ${f}.gz" | sha256sum -c --quiet - || { echo "ERROR: chisel ${arch} checksum mismatch" >&2; rm -f "${f}.gz"; exit 1; }
    gunzip -f "${f}.gz"
    chmod +x "${f}"
done
echo "== chisel ${CHISEL_VERSION} in ${CHISEL_DIR}"
