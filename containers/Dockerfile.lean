# Lean 4.36.0 and Mathlib for Inspect sandboxes.
# Based on github.com/princeton-pli/Goedel-Prover-V3, apptainer/lean-agent.def (Apache-2.0).
FROM --platform=linux/amd64 python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ca-certificates curl git procps ripgrep util-linux zstd \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    curl -fsSL -o /tmp/lean.tar.zst https://github.com/leanprover/lean4/releases/download/v4.36.0/lean-4.36.0-linux.tar.zst; \
    echo "2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb  /tmp/lean.tar.zst" | sha256sum -c -; \
    mkdir /opt/lean; tar --zstd -xf /tmp/lean.tar.zst --strip-components=1 -C /opt/lean; \
    rm /tmp/lean.tar.zst; ln -s /opt/lean/bin/* /usr/local/bin/

# Link Mathlib and its dependencies into Lean's default search path.
RUN set -eu; \
    git clone -q --depth 1 --branch v4.36.0 https://github.com/leanprover-community/mathlib4 /opt/mathlib; \
    cd /opt/mathlib; \
    test "$(git rev-parse HEAD)" = fc4f59e577feb1a4956671bc04ac18aaaf8cd842; \
    MATHLIB_CACHE_DIR=/tmp/cache lake exe cache get; \
    rm -rf /tmp/cache; \
    chmod -R a+rX /opt/mathlib; \
    ln -s /opt/mathlib/.lake/build/lib/lean/* /opt/mathlib/.lake/packages/*/.lake/build/lib/lean/* /opt/lean/lib/lean/
ENV LEAN_NUM_THREADS=1

RUN useradd --create-home agent && install -d -o agent -g agent /workspace
USER agent
WORKDIR /workspace
RUN printf 'import Mathlib\nexample : (2 : ℝ) + 2 = 4 := by norm_num\n' > Main.lean && bash --login -c 'lean Main.lean' && rm Main.lean
USER root
