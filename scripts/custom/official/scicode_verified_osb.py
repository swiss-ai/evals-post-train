"""SciCode-Verified grading on OpenSandbox (scicode_verified.py --sandbox opensandbox): the adapter's own grading image
(its Dockerfile and build context, built for linux/amd64 by .github/workflows/scicode-verified-image.yml and pinned by
digest in requirements/scicode-verified_image.ref) runs as Kata microVMs on Breithorn's OpenSandbox server, instead
of the two locked venvs in bubblewrap. Each graded step is the adapter's own OR-wrapper script, unchanged.

- A pool of pods (--pods, created on demand and reused), each grading one step at a time: the wrapper script is
  uploaded to /tmp and run in /workspace with the image's environment (PATH, PYTHONPATH=/workspace), as user nobody
  under `timeout -s KILL`, then everything that user left running and every file it wrote in /tmp is removed (not the exec daemon's own
  /tmp files), so the next step starts clean. The image's /opt/env2024 and /opt/env2025 are its Docker build's own.
- No network: every pod gets a deny-all egress policy (the Kata endpoint enforces it; the gVisor one cannot).
- A pod failure is not a step failure: no done marker, a lost stream or an API error -> the pod is deleted and the
  step runs again on a new one (3 attempts); after that the run stops rather than score the step wrong.
- Every pod carries this run's label (and created-by); all are deleted at exit, leftovers by label
  (scripts/common/opensandbox_sandbox.delete_run_sandboxes) and in any case after their 24 h timeout.
Needs OPENSANDBOX_API_KEY (scripts/secrets.env); OPENSANDBOX_DOMAIN defaults to the Kata endpoint. A private image
on ghcr.io also needs GHCR_USERNAME and GHCR_TOKEN (a classic token with only read:packages).
"""

from __future__ import annotations

import ast
import asyncio
import atexit
import json
import os
import re
import threading
import uuid
from datetime import timedelta
from pathlib import Path

from scripts.common.opensandbox_sandbox import (
    SANDBOX_TIMEOUT_SEC, connection_config, delete_run_sandboxes, joined_lines, sandbox_metadata,
)

IMAGE_REF = Path(__file__).resolve().parents[3] / "requirements" / "scicode-verified_image.ref"
NOBODY = "setpriv --reuid=65534 --regid=65534 --clear-groups"
# the image's Docker ENV (python:3.12-slim + the adapter's ENV PYTHONPATH=/workspace)
IMAGE_ENV = "PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONPATH=/workspace HOME=/tmp LANG=C.UTF-8"
ATTEMPTS = 3


class GradingAborted(BaseException):
    """A step could not be graded (its pods failed ATTEMPTS times, or the pool was closed: --phase handoff). A
    BaseException on purpose: the adapter's _verify_subproblem turns any Exception into a failed step (0.0), and
    EvalScope's work pool tolerates Exceptions. This one passes both, so the problem's grading stops with nothing
    saved for it, and a later grade phase grades it again from the start."""


class _PoolClosed(RuntimeError):
    pass


_ENV_LINE = re.compile(r"^SCV_ENV (\S+) (PASS|FAIL) ([0-9.]+)s$", re.M)
_WRAPPER_ENVS = re.compile(r"for _label, _py in (\[.*?\]):")


def wrapper_verdict_ok(code: str, rc: int, output: str) -> bool:
    """Whether the adapter's OR wrapper really reached a verdict. It tries its environments in order, prints
    `SCV_ENV <label> PASS|FAIL <s>s` for each, and exits 0 at the first PASS, else 1 after every environment FAILed
    (a per-environment timeout is such a FAIL). Anything else (no lines, a missing environment, another exit status
    such as 137 when the wrapper itself was killed) means the step was not graded, whatever the shell printed after
    it: the caller must not score it. Code that is not the wrapper (the self-test probe) is not checked."""
    m = _WRAPPER_ENVS.search(code)
    if not m:
        return True
    expected = [label for label, _ in ast.literal_eval(m.group(1))]
    got = _ENV_LINE.findall(output)
    labels, verdicts = [g[0] for g in got], [g[1] for g in got]
    if rc == 0:
        return bool(got) and verdicts[-1] == "PASS" and all(v == "FAIL" for v in verdicts[:-1]) \
            and labels == expected[:len(got)]
    return rc == 1 and labels == expected and all(v == "FAIL" for v in verdicts)
CREATE_TIMEOUT_SEC = 1800
# every process of nobody (the step's and whatever it left running): kill(-1) signals all a user may, except the caller;
# the slim image has no kill binary
CLEANUP = "import os, signal; os.kill(-1, signal.SIGKILL)"
H5_MD5 = "2b41a7df40ddc23ce651ec05b8ecb6f8"   # test_data_cleaned.h5 at the pinned dataset revision


def pinned_image() -> str:
    """OFFICIAL_SCV_IMAGE, else the digest in requirements/scicode-verified_image.ref."""
    ref = os.environ.get("OFFICIAL_SCV_IMAGE") or (
        "".join(l for l in IMAGE_REF.read_text().splitlines() if l and not l.startswith("#")).strip()
        if IMAGE_REF.exists() else "")
    if "@sha256:" not in ref:
        raise SystemExit("--sandbox opensandbox needs the grading image pinned by digest (requirements/"
                         "scicode-verified_image.ref or OFFICIAL_SCV_IMAGE=<image>@sha256:...)")
    return ref


class PodPool:
    """Pods of one image on a background event loop; grade() is called from EvalScope's worker threads."""

    def __init__(self, image: str, size: int, cpu: str = "2", memory: str = "8Gi"):
        self.image, self.size, self.cpu, self.memory = image, size, cpu, memory
        self.label = os.environ.get("OPENSANDBOX_RUN_LABEL") or f"scv-{uuid.uuid4().hex[:10]}"
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="scv-osb").start()
        self.idle: asyncio.Queue | None = None
        self.created = 0
        self.pods: dict = {}
        self.creating: set = set()   # create requests in flight: cancelled when the pool closes
        self._closing: asyncio.Event | None = None   # set by _close: wakes every caller waiting for a free pod
        self.closed = False
        self._close_lock, self._close_done, self._close_started = threading.Lock(), threading.Event(), False
        atexit.register(self.close)

    def call(self, coro, timeout=None):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def _image(self):
        """The image, with registry credentials when GHCR_USERNAME / GHCR_TOKEN are set (a private ghcr.io package;
        a read:packages token). They go to the OpenSandbox server with the create request, never into the pod."""
        user, token = os.environ.get("GHCR_USERNAME"), os.environ.get("GHCR_TOKEN")
        if not (user and token and self.image.startswith("ghcr.io/")):
            return self.image
        from opensandbox.models.sandboxes import SandboxImageAuth, SandboxImageSpec
        return SandboxImageSpec(self.image, auth=SandboxImageAuth(username=user, password=token))

    async def _new_pod(self):
        from opensandbox import Sandbox
        from opensandbox.models.sandboxes import NetworkPolicy, PlatformSpec

        pod = await Sandbox.create(
            self._image(), timeout=timedelta(seconds=SANDBOX_TIMEOUT_SEC), ready_timeout=timedelta(minutes=30),
            metadata={**sandbox_metadata(self.label), "purpose": "scicode-verified-grading"},
            resource={"cpu": self.cpu, "memory": self.memory}, platform=PlatformSpec(os="linux", arch="amd64"),
            network_policy=NetworkPolicy(defaultAction="deny", egress=[]), secure_access=True,
            # the create request lasts until the pod is scheduled: a node pulling the 1+ GB image takes minutes
            connection_config=connection_config(request_timeout_sec=CREATE_TIMEOUT_SEC), health_check_polling_interval=timedelta(seconds=2))
        if self.closed:   # created after close(): it must never run a step, nor outlive the run
            try:
                await pod.kill()
            finally:
                raise _PoolClosed("the pod pool was closed while this pod was being created")
        self.pods[pod.id] = pod
        return pod

    async def _acquire(self):
        if self.idle is None:
            self.idle = asyncio.Queue()
        if self.idle.empty() and self.created < self.size:
            self.created += 1
            task = asyncio.ensure_future(self._new_pod())
            self.creating.add(task)
            try:
                return await task
            except asyncio.CancelledError:
                self.created -= 1
                raise _PoolClosed("the pod pool was closed while a pod was being created") from None
            except BaseException:
                self.created -= 1
                raise
            finally:
                self.creating.discard(task)
        # wait for a free pod, or for the pool to close: a waiter must not outlive close() (--serial-steps, or more
        # callers than pods), else the run hangs with no pod left to free
        if self._closing is None:
            self._closing = asyncio.Event()
        getter, closing = asyncio.ensure_future(self.idle.get()), asyncio.ensure_future(self._closing.wait())
        try:
            await asyncio.wait({getter, closing}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            closing.cancel()
        if getter.done() and not getter.cancelled():
            pod = getter.result()
            if not self.closed:
                return pod
            await pod.kill()
        else:
            getter.cancel()
        raise _PoolClosed("the pod pool was closed")

    async def _drop(self, pod):
        self.pods.pop(pod.id, None)
        self.created -= 1
        try:
            await pod.kill()
        except Exception:
            pass

    async def _run(self, pod, command: str, seconds: float) -> tuple[str, str]:
        from opensandbox.models.execd import RunCommandOpts

        ex = await pod.commands.run(command, opts=RunCommandOpts(working_directory="/",
                                                                  timeout=timedelta(seconds=seconds + 120)))
        return joined_lines(ex.logs.stdout), joined_lines(ex.logs.stderr)

    async def _grade(self, code: str, timeout: float) -> dict:
        from opensandbox.models.filesystem import WriteEntry

        last = None
        for _ in range(ATTEMPTS):
            if self.closed:
                raise _PoolClosed("the pod pool was closed")
            try:   # a pod that cannot be created is the cluster's fault too: the next attempt asks for another
                pod = await self._acquire()
            except Exception as exc:
                last = exc
                continue
            mark, path = f"__scv_done_{uuid.uuid4().hex}__", f"/tmp/scv-{uuid.uuid4().hex[:12]}.py"
            try:
                await pod.files.write_files([WriteEntry(path=path, data=code.encode(), mode=644)])
                out, err = await self._run(pod, (
                    f"cd /workspace && timeout -s KILL {int(timeout) + 30} {NOBODY} env -i {IMAGE_ENV} python3 {path}; "
                    f"echo \"__scv_rc=$?\"; echo {mark}"), timeout)
                if mark not in out:
                    raise RuntimeError("no done marker: the stream ended before the command")
                body, tail = out.rsplit("__scv_rc=", 1)
                rc = int(tail.split()[0])
                if not wrapper_verdict_ok(code, rc, body):   # e.g. the wrapper killed (137): not a verdict
                    raise RuntimeError(f"no complete verdict from the grading wrapper (exit {rc}): {body[-300:]!r}")
                # leave nothing behind for the next step: every process of nobody, every file it wrote in /tmp
                await self._run(pod, f"{NOBODY} python3 -c {CLEANUP!r}; rm -f {path}; "
                                     "find /tmp -mindepth 1 -user 65534 -delete; echo ok", 60)
                self.idle.put_nowait(pod)
                return {"status": "success" if rc == 0 else "error", "output": body, "error": err}
            except Exception as exc:   # the pod's fault, not the step's: a new pod, the same step
                if self.closed:
                    raise _PoolClosed("the pod pool was closed during the step") from exc
                last = exc
                await self._drop(pod)
        raise RuntimeError(f"SciCode-Verified grading: a step failed on {ATTEMPTS} pods in a row ({last!r}); "
                           "stopping instead of scoring it wrong")

    def grade(self, code: str, timeout: float) -> dict:
        try:
            return self.call(self._grade(code, timeout))
        except _PoolClosed as exc:
            raise GradingAborted(str(exc)) from None
        except RuntimeError as exc:
            if "stopping instead of scoring it wrong" in str(exc):
                raise GradingAborted(str(exc)) from None
            raise

    def selftest(self) -> dict:
        """In one pod of the pool: each environment's Python/numpy/scipy, the test data's md5, setpriv, no network."""
        probe = ("import hashlib, json, socket, subprocess, urllib.request\n"
                 "out = {}\n"
                 "for label in ('2024', '2025'):\n"
                 "    out[label] = subprocess.run([f'/opt/env{label}/bin/python', '-c', 'import platform, numpy, scipy, "
                 "h5py, sympy, matplotlib; v = platform.python_version_tuple(); print(v[0] + \".\" + v[1], "
                 "numpy.__version__, scipy.__version__)'], capture_output=True, text=True).stdout.strip()\n"
                 "h = hashlib.md5()\n"
                 "with open('/workspace/test_data.h5', 'rb') as f:\n"
                 "    for chunk in iter(lambda: f.read(1 << 22), b''): h.update(chunk)\n"
                 "out['h5_md5'] = h.hexdigest()\n"
                 "def reach(f):\n"
                 "    try: f(); return True\n"
                 "    except Exception: return False\n"
                 "out['dns'] = reach(lambda: socket.getaddrinfo('pypi.org', 443))\n"
                 "out['http_ip'] = reach(lambda: urllib.request.urlopen('http://1.1.1.1/', timeout=8))\n"
                 "print('SCV_PROBE ' + json.dumps(out))\n")
        out = self.grade(probe, 300)["output"]
        line = next((l for l in out.splitlines() if l.startswith("SCV_PROBE ")), None)
        if line is None:
            raise SystemExit(f"SciCode-Verified OpenSandbox self-test printed nothing: {out[-1000:]}")
        got = json.loads(line[len("SCV_PROBE "):])
        want = {"2024": "3.11 1.26.4 1.13.1", "2025": "3.12 2.4.2 1.17.1", "h5_md5": H5_MD5, "dns": False, "http_ip": False}
        if got != want:
            raise SystemExit(f"SciCode-Verified OpenSandbox self-test failed: {got} (want {want})")
        return got

    async def _close(self) -> int:
        if self._closing is None:
            self._closing = asyncio.Event()
        self._closing.set()   # 0. every caller waiting for a free pod gives up (GradingAborted)
        # 1. no new pods: cancel the create requests in flight (a pod the server makes anyway carries the run's label)
        for task in list(self.creating):
            task.cancel()
        await asyncio.gather(*list(self.creating), return_exceptions=True)
        # 2. the pods of the pool, then 3. everything still alive with the run's label, pending ones included
        await asyncio.gather(*(p.kill() for p in list(self.pods.values())), return_exceptions=True)
        self.pods.clear()
        return await delete_run_sandboxes(self.label)

    def close(self):
        """Deletes every pod of this run. Call it when grading ends: at interpreter exit (atexit, a last resort) the
        client can no longer send requests. A failure is reported, never silent: the pods would otherwise hold the
        shared cluster until their 24 h timeout."""
        with self._close_lock:   # one clean-up; every other caller (hand-off thread, main, atexit) waits for it
            first, self._close_started = not self._close_started, True
        if not first:
            self._close_done.wait(660)
            return
        self.closed = True
        try:
            left = self.call(self._close(), 600)
            print(f"OpenSandbox: deleted this run's pods (label {self.label}; {left} found by label)", flush=True)
        except Exception as exc:
            print(f"WARNING: OpenSandbox pods of run label {self.label} may be left (delete them with "
                  f"scripts.common.opensandbox_sandbox.delete_run_sandboxes): {exc!r}", flush=True)
        finally:
            self._close_done.set()


def install_opensandbox_backend(pods: int) -> PodPool:
    """EvalScope's code execution (the adapter's python_executor calls) goes to the pod pool."""
    from evalscope.api.mixin import code_execution_sandbox_mixin as mixin

    pool = PodPool(pinned_image(), pods)

    class OpenSandboxBackend(mixin.CodeExecutionBackend):
        def __init__(self, adapter):
            self.adapter = adapter

        def start(self):
            pass

        def is_ready(self):
            return True

        def stop(self):
            pass

        def execute(self, code, timeout, language):
            if language.lower() != "python" or not isinstance(code, str):
                return {"status": "error", "error": f"OpenSandbox backend: only python code, got {language}"}
            return pool.grade(code, float(timeout))

    def _get_backend(self):
        if not getattr(self, "_osb_backend", None):
            self._osb_backend = OpenSandboxBackend(self)
        return self._osb_backend

    mixin.CodeExecutionSandboxMixin._get_backend = _get_backend
    mixin.CodeExecutionSandboxMixin.ensure_sandbox_ready = lambda self: True
    try:
        got = pool.selftest()
    except BaseException:
        pool.close()   # a pod may exist even when its create request failed: deleted by the run's label
        raise
    print(f"OpenSandbox self-test ({pool.image}, run label {pool.label}): env2024 python/numpy/scipy {got['2024']}, "
          f"env2025 {got['2025']}, test data md5 ok, no DNS, no HTTP to a bare IP", flush=True)
    return pool
