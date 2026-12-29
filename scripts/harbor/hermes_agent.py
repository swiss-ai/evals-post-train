"""Harbor's Hermes agent, adapted for Hermes v1.x releases.

Harbor 0.25.0's built-in Hermes installer runs `hermes version` (removed in Hermes v1.0+, which uses
`hermes --version`), installs browser and computer-use drivers unused in CLI tasks (cua-driver fails
on headless task images without libXi.so.6), and leaves HERMES_HOME unset during install.sh so the
first run against HERMES_HOME=/tmp/hermes re-prepares the Python runtime.

At high trial concurrency (e.g. 500 OpenSandbox microVMs), launching `install.sh` simultaneously in
every sandbox sends hundreds of concurrent clones of NousResearch/hermes-agent (~120 MB each) from
one egress IP, tripping GitHub rate limits (`fatal: could not read Username for 'https://github.com'`)
and setup timeouts. For pinned versions (e.g. `v1.0.4`), we download the release tarball once on the
runner host, package it into a self-contained git bundle alongside `install.sh` in a local cache
(`HERMES_CACHE_DIR`, defaulting to `$XDG_CACHE_HOME/hermes-agent`, `$HF_HOME/hermes-agent-cache`, or
`~/.cache/hermes-agent`), and upload both into each sandbox so `install.sh` clones locally via
`HERMES_REPO_URL` without hitting GitHub. We also cap concurrent installs per process (default 64
with the cached bundle, 16 when cloning from GitHub; overridable via `HERMES_INSTALL_CONCURRENCY`),
retry transient failures with backoff after releasing the install slot, and raise the setup timeout.
"""

import asyncio
import atexit
import hashlib
import http.client
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref
from contextlib import asynccontextmanager
from pathlib import Path

from harbor.agents.installed.hermes import Hermes
from harbor.environments.base import BaseEnvironment

DEFAULT_INSTALL_CONCURRENCY = 64
DEFAULT_UNCACHED_INSTALL_CONCURRENCY = 16
INSTALL_CONCURRENCY_ENV = "HERMES_INSTALL_CONCURRENCY"
CACHE_DIR_ENV = "HERMES_CACHE_DIR"
BUNDLE_CACHE_ENV = "HERMES_BUNDLE_CACHE"
INSTALL_ATTEMPTS = 3
INSTALL_RETRY_BACKOFF_SEC = 15.0
INSTALL_ATTEMPT_TIMEOUT_SEC = 600
DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_RETRY_BACKOFF_SEC = 5.0
DOWNLOAD_TIMEOUT_SEC = 120
CACHE_FAILURE_COOLDOWN_SEC = 300.0

HERMES_REPO_SLUG = "NousResearch/hermes-agent"
HERMES_INSTALL_SH_URL = (
    f"https://raw.githubusercontent.com/{HERMES_REPO_SLUG}/main/scripts/install.sh"
)
SANDBOX_BUNDLE_PATH = "/tmp/.hermes-repo.bundle"
SANDBOX_INSTALLER_PATH = "/tmp/.hermes-install.sh"

_IMMUTABLE_REF_RE = re.compile(
    r"^(?:v?\d+\.\d+(?:\.\d+)?(?:[-+][A-Za-z0-9._-]+)?|[0-9a-fA-F]{40})$"
)
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_GIT_ENV_SCRUB = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
)

_INSTALL_SEMAPHORES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()
_CACHE_LOCKS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, asyncio.Lock]
] = weakref.WeakKeyDictionary()
_CACHE_FAILURES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, tuple[float, Exception]]
] = weakref.WeakKeyDictionary()
_PROCESS_CACHE_DIR: Path | None = None


def _bundle_cache_enabled() -> bool:
    raw = os.environ.get(BUNDLE_CACHE_ENV, "").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _is_immutable_ref(ref: str) -> bool:
    return bool(_IMMUTABLE_REF_RE.match(ref))


def _cache_key(ref: str) -> str:
    safe = _SAFE_NAME_RE.sub("_", ref).strip("._") or "ref"
    if safe != ref or len(safe) > 64:
        digest = hashlib.sha256(ref.encode()).hexdigest()[:12]
        return f"{safe[:48]}-{digest}"
    return safe


def _persistent_cache_dir() -> Path:
    explicit = os.environ.get(CACHE_DIR_ENV, "").strip()
    if explicit:
        path = Path(explicit).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path
    candidates: list[Path] = []
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        candidates.append(Path(xdg) / "hermes-agent")
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home) / "hermes-agent-cache")
    try:
        candidates.append(Path.home() / ".cache" / "hermes-agent")
    except RuntimeError:
        pass
    uid_suffix = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
    candidates.append(Path(tempfile.gettempdir()) / f"hermes-agent-cache{uid_suffix}")
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
            resolved.mkdir(parents=True, exist_ok=True)
            if os.access(resolved, os.W_OK):
                return resolved
        except OSError:
            continue
    return _process_cache_dir()


def _process_cache_dir() -> Path:
    global _PROCESS_CACHE_DIR
    if _PROCESS_CACHE_DIR is None or not _PROCESS_CACHE_DIR.is_dir():
        _PROCESS_CACHE_DIR = Path(tempfile.mkdtemp(prefix="hermes-agent-cache-")).resolve()
        atexit.register(shutil.rmtree, _PROCESS_CACHE_DIR, True)
    return _PROCESS_CACHE_DIR


def _cache_dir_for(ref: str) -> Path:
    if _is_immutable_ref(ref):
        return _persistent_cache_dir()
    return _process_cache_dir()


def _is_valid_bundle(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as f:
            header = f.readline(64)
        return header.startswith((b"# v2 git bundle", b"# v3 git bundle"))
    except OSError:
        return False


def _is_valid_installer(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as f:
            head = f.read(2)
        return head == b"#!"
    except OSError:
        return False


def _download_file(url: str, dest: Path) -> None:
    last_exc: Exception | None = None
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "evals-post-train/hermes-cache"})
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_SEC) as resp, dest.open("wb") as out:
                shutil.copyfileobj(resp, out)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last_exc = exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_exc = exc
        if attempt < DOWNLOAD_ATTEMPTS:
            time.sleep(DOWNLOAD_RETRY_BACKOFF_SEC * attempt)
    assert last_exc is not None
    raise last_exc


def _download_ref_tarball(ref: str, dest: Path) -> str:
    """Download GitHub's source archive for `ref` into `dest`; return 'tag', 'branch', or 'commit'."""
    candidates: list[tuple[str, str]]
    if _SHA_RE.match(ref):
        candidates = [("commit", f"https://github.com/{HERMES_REPO_SLUG}/archive/{ref}.tar.gz")]
    else:
        if any(part in ("", ".", "..") for part in ref.split("/")):
            raise ValueError(f"invalid Hermes git ref for archive download: {ref!r}")
        encoded = urllib.parse.quote(ref, safe="/")
        candidates = [
            ("tag", f"https://github.com/{HERMES_REPO_SLUG}/archive/refs/tags/{encoded}.tar.gz"),
            ("branch", f"https://github.com/{HERMES_REPO_SLUG}/archive/refs/heads/{encoded}.tar.gz"),
        ]
    last_exc: Exception | None = None
    for kind, url in candidates:
        try:
            _download_file(url, dest)
            return kind
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                last_exc = exc
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _clean_git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_SCRUB}
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _build_bundle_from_tarball(tarball_path: Path, ref: str, ref_kind: str, bundle_out: Path, installer_out: Path) -> None:
    """Extract `tarball_path`, create a single-root-commit git bundle for `ref`, and stage `install.sh`."""
    bundle_out = bundle_out.resolve()
    installer_out = installer_out.resolve()
    with tempfile.TemporaryDirectory(prefix="hermes-bundle-build-", ignore_cleanup_errors=True) as tmp:
        extract_root = Path(tmp) / "extract"
        extract_root.mkdir()
        with tarfile.open(tarball_path, "r:gz") as tf:
            if hasattr(tarfile, "tar_filter"):
                tf.extractall(extract_root, filter="tar")
            else:
                tf.extractall(extract_root)
        entries = [p for p in extract_root.iterdir() if p.is_dir()]
        if len(entries) != 1:
            raise RuntimeError(f"expected one top-level directory in Hermes tarball, found {len(entries)}")
        repo_dir = entries[0]

        bundled_installer = repo_dir / "scripts" / "install.sh"
        if bundled_installer.is_file():
            shutil.copyfile(bundled_installer, installer_out)
        else:
            _download_file(HERMES_INSTALL_SH_URL, installer_out)

        git_env = _clean_git_env()

        def run_git(*args: str) -> None:
            subprocess.run(
                ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", *args],
                cwd=repo_dir,
                env=git_env,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )

        run_git("init", "-q", "--template=")
        run_git("add", "-f", "-A")
        run_git(
            "-c",
            "user.name=hermes-cache",
            "-c",
            "user.email=hermes-cache@local",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.autocrlf=false",
            "commit",
            "-qm",
            f"hermes-agent {ref}",
        )
        if ref_kind == "tag":
            run_git("-c", "tag.gpgsign=false", "tag", "-f", ref)
            bundle_refs = ["HEAD", f"refs/tags/{ref}"]
        else:
            run_git("checkout", "-B", ref)
            bundle_refs = ["HEAD", f"refs/heads/{ref}"]
        run_git("bundle", "create", str(bundle_out), *bundle_refs)


def _prepare_cached_bundle_sync(ref: str) -> tuple[Path, Path]:
    """Return `(bundle_path, installer_path)` for `ref`, populating the cache atomically if missing."""
    cache_dir = _cache_dir_for(ref)
    key = _cache_key(ref)
    bundle_path = cache_dir / f"hermes-agent-{key}.bundle"
    installer_path = cache_dir / f"hermes-install-{key}.sh"
    if _is_valid_bundle(bundle_path) and _is_valid_installer(installer_path):
        return bundle_path, installer_path

    nonce = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_tar = cache_dir / f".hermes-agent-{key}.{nonce}.tar.gz"
    tmp_bundle = cache_dir / f".hermes-agent-{key}.{nonce}.bundle"
    tmp_installer = cache_dir / f".hermes-install-{key}.{nonce}.sh"
    try:
        ref_kind = _download_ref_tarball(ref, tmp_tar)
        _build_bundle_from_tarball(tmp_tar, ref, ref_kind, tmp_bundle, tmp_installer)
        if not _is_valid_bundle(tmp_bundle) or not _is_valid_installer(tmp_installer):
            raise RuntimeError(f"built Hermes cache artifacts for {ref!r} failed validation")
        os.chmod(tmp_installer, 0o644)
        os.chmod(tmp_bundle, 0o644)
        os.replace(tmp_installer, installer_path)
        os.replace(tmp_bundle, bundle_path)
        return bundle_path, installer_path
    finally:
        for p in (tmp_tar, tmp_bundle, tmp_installer):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


async def _ensure_cached_bundle(ref: str | None) -> tuple[Path, Path] | None:
    """Return cached `(bundle_path, installer_path)` for a pinned `ref`, or None when caching is skipped."""
    if not ref or not _bundle_cache_enabled():
        return None
    if os.environ.get("HERMES_REPO_URL", "").strip():
        return None
    loop = asyncio.get_running_loop()
    locks = _CACHE_LOCKS.setdefault(loop, {})
    lock = locks.setdefault(ref, asyncio.Lock())
    async with lock:
        failures = _CACHE_FAILURES.setdefault(loop, {})
        failed = failures.get(ref)
        if failed is not None and (time.monotonic() - failed[0]) < CACHE_FAILURE_COOLDOWN_SEC:
            raise failed[1]
        try:
            result = await asyncio.to_thread(_prepare_cached_bundle_sync, ref)
        except Exception as exc:
            failures[ref] = (time.monotonic(), exc)
            raise
        failures.pop(ref, None)
        return result


def _install_concurrency(default: int = DEFAULT_INSTALL_CONCURRENCY) -> int:
    raw = os.environ.get(INSTALL_CONCURRENCY_ENV, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(0, value)


@asynccontextmanager
async def _install_slot(default: int = DEFAULT_INSTALL_CONCURRENCY):
    limit = _install_concurrency(default)
    if limit <= 0:
        yield
        return
    loop = asyncio.get_running_loop()
    semaphores = _INSTALL_SEMAPHORES.setdefault(loop, {})
    sem = semaphores.get(limit)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        semaphores[limit] = sem
    async with sem:
        yield


class HermesAgent(Hermes):
    DEFAULT_SETUP_TIMEOUT_SEC = 3600.0

    def get_version_command(self) -> str | None:
        return 'export PATH="$HOME/.local/bin:$PATH"; HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" hermes --version'

    async def install(self, environment: BaseEnvironment) -> None:
        await self.ensure_system_dependencies(
            environment, ("curl", "git", "ripgrep", "xz")
        )
        branch_flag = f" --branch {shlex.quote(self._version)}" if self._version else ""
        host_repo_url = os.environ.get("HERMES_REPO_URL", "").strip()
        cached: tuple[Path, Path] | None = None
        if self._version and _bundle_cache_enabled() and not host_repo_url:
            try:
                cached = await _ensure_cached_bundle(self._version)
            except Exception as exc:
                self.logger.warning(
                    "Could not prepare cached Hermes bundle for %s (%s); falling back to GitHub clone",
                    self._version,
                    exc,
                )

        default_concurrency = (
            DEFAULT_INSTALL_CONCURRENCY if cached is not None else DEFAULT_UNCACHED_INSTALL_CONCURRENCY
        )
        for attempt in range(1, INSTALL_ATTEMPTS + 1):
            # On retry, clear any partial/tag-pinned repo checkout so install.sh takes its fresh
            # `git clone --branch <tag>` path (its update path runs `git fetch origin +refs/heads/<tag>`
            # which fails for release tags like v1.0.4). Keep $HERMES_HOME/tools cached.
            cleanup = (
                'rm -rf "$HERMES_HOME/hermes-agent" "$HERMES_HOME"/.hermes-clone-*; '
                if attempt > 1
                else ""
            )
            try:
                async with _install_slot(default_concurrency):
                    if cached is not None:
                        bundle_path, installer_path = cached
                        await environment.upload_file(bundle_path, SANDBOX_BUNDLE_PATH)
                        await environment.upload_file(installer_path, SANDBOX_INSTALLER_PATH)
                        command = (
                            "set -euo pipefail; "
                            'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" GIT_TERMINAL_PROMPT=0; '
                            f'if [ -z "${{HERMES_REPO_URL:-}}" ]; then export HERMES_REPO_URL={shlex.quote(SANDBOX_BUNDLE_PATH)}; fi; '
                            f"{cleanup}"
                            f'bash {shlex.quote(SANDBOX_INSTALLER_PATH)} --skip-setup --skip-browser --skip-computer-use --hermes-home "$HERMES_HOME"{branch_flag} && '
                            f"(rm -f {shlex.quote(SANDBOX_BUNDLE_PATH)} {shlex.quote(SANDBOX_INSTALLER_PATH)} 2>/dev/null || true) && "
                            'export PATH="$HOME/.local/bin:$PATH" && '
                            'mkdir -p "$HERMES_HOME" "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories" && '
                            "hermes --version"
                        )
                    else:
                        repo_url_export = (
                            f'if [ -z "${{HERMES_REPO_URL:-}}" ]; then export HERMES_REPO_URL={shlex.quote(host_repo_url)}; fi; '
                            if host_repo_url
                            else ""
                        )
                        command = (
                            "set -euo pipefail; "
                            'export HERMES_HOME="${HERMES_HOME:-/tmp/hermes}" GIT_TERMINAL_PROMPT=0; '
                            f"{repo_url_export}"
                            f"{cleanup}"
                            'installer="$(mktemp)"; trap \'rm -f "$installer"\' EXIT; '
                            "curl -fsSL --connect-timeout 20 --max-time 60 --retry 5 --retry-delay 5 "
                            f"{HERMES_INSTALL_SH_URL} "
                            '-o "$installer" && '
                            f'bash "$installer" --skip-setup --skip-browser --skip-computer-use --hermes-home "$HERMES_HOME"{branch_flag} && '
                            'export PATH="$HOME/.local/bin:$PATH" && '
                            'mkdir -p "$HERMES_HOME" "$HERMES_HOME/sessions" "$HERMES_HOME/skills" "$HERMES_HOME/memories" && '
                            "hermes --version"
                        )
                    await self.exec_as_agent(
                        environment,
                        command=command,
                        timeout_sec=INSTALL_ATTEMPT_TIMEOUT_SEC,
                    )
                return
            except Exception as exc:
                if attempt >= INSTALL_ATTEMPTS:
                    raise
                delay = INSTALL_RETRY_BACKOFF_SEC * attempt
                self.logger.warning(
                    "Hermes install attempt %d/%d failed (%s); retrying in %.0fs",
                    attempt,
                    INSTALL_ATTEMPTS,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
