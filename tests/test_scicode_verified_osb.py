"""scicode_verified --sandbox opensandbox, offline: the pod pool against a stand-in for the OpenSandbox SDK. A step's
output is returned with its exit status; a pod whose stream loses the done marker is replaced and the step rerun;
after three such pods the run stops instead of scoring the step; each step is cleaned up after; the pin is required."""

import atexit
import os
import sys
import types
import unittest
from unittest import mock

try:
    import opensandbox  # noqa: F401
    from scripts.custom.official import scicode_verified_osb as osb
except ImportError:
    osb = None


def fake_sdk(plan, failing_creates=0, create_gate=None):
    """Sandbox.create returns pods whose `python3` command answers from `plan` (one entry per step run, in order)."""
    created, killed, commands = [], [], []

    class Pod:
        def __init__(self, i):
            self.id = f"pod{i}"
            self.files = types.SimpleNamespace(write_files=self._write)
            self.commands = types.SimpleNamespace(run=self._run)

        async def _write(self, entries):
            pass

        async def _run(self, command, opts=None):
            commands.append((self.id, command))
            if "python3 /tmp/" in command:
                kind = plan.pop(0)
                mark = command.rsplit("echo ", 1)[1]
                text = {"pass": f"SCV_ENV 2024 PASS 1.0s\n__scv_rc=0\n{mark}\n",
                        "fail": f"SCV_ENV 2024 FAIL 1.0s\nSCV_ENV 2025 FAIL 1.0s\n__scv_rc=1\n{mark}\n",
                        "lost": "SCV_ENV 2024 PASS 1.0s\n",
                        # the wrapper killed (137) and the shell printing its marker after it: no verdict at all
                        "killed": f"__scv_rc=137\n{mark}\n"}[kind]
            else:
                text = "ok\n"
            msg = types.SimpleNamespace(text=text)
            return types.SimpleNamespace(logs=types.SimpleNamespace(stdout=[msg], stderr=[]), exit_code=0)

        async def kill(self):
            killed.append(self.id)

    failures = [failing_creates]

    async def create(image, **kwargs):
        if create_gate is not None:   # a slow create: returns only when the test opens the gate
            await create_gate.wait()
        if failures[0]:
            failures[0] -= 1
            raise TimeoutError("create request timed out")
        pod = Pod(len(created))
        created.append((image, kwargs))
        return pod

    modules = {"opensandbox": types.SimpleNamespace(Sandbox=types.SimpleNamespace(create=create)),
               "opensandbox.models.sandboxes": types.SimpleNamespace(NetworkPolicy=lambda **k: ("policy", k),
                                                                     PlatformSpec=lambda **k: ("platform", k)),
               "opensandbox.models.execd": types.SimpleNamespace(RunCommandOpts=lambda **k: k),
               "opensandbox.models.filesystem": types.SimpleNamespace(WriteEntry=lambda **k: k)}
    return modules, created, killed, commands


@unittest.skipIf(osb is None, "needs the opensandbox client (requirements/scicode-verified-official.lock)")
class PodPoolTests(unittest.TestCase):
    def pool(self, plan, size=2, failing_creates=0, create_gate=None):
        modules, created, killed, commands = fake_sdk(plan, failing_creates, create_gate)
        patch = mock.patch.dict(sys.modules, modules)
        patch.start()
        self.addCleanup(patch.stop)
        env = mock.patch.dict(os.environ, {"OPENSANDBOX_API_KEY": "k"})
        env.start()
        self.addCleanup(env.stop)
        pool = osb.PodPool("img@sha256:x", size)
        atexit.unregister(pool.close)   # no real pods: nothing to delete at exit
        return pool, created, killed, commands

    def test_pass_and_fail_keep_the_wrappers_output_and_status(self):
        pool, created, killed, commands = self.pool(["pass", "fail"])
        ok, bad = pool.grade("code", 10), pool.grade("code", 10)
        self.assertEqual((ok["status"], bad["status"]), ("success", "error"))
        self.assertIn("SCV_ENV 2024 PASS", ok["output"])
        self.assertEqual(len(created), 1)   # one pod, reused
        image, kwargs = created[0]
        self.assertEqual(image, "img@sha256:x")
        self.assertEqual(kwargs["network_policy"], ("policy", {"defaultAction": "deny", "egress": []}))
        self.assertEqual(kwargs["platform"], ("platform", {"os": "linux", "arch": "amd64"}))
        steps = [c for _, c in commands if "python3 /tmp/" in c]
        self.assertTrue(all("setpriv --reuid=65534" in c and "env -i" in c and "PYTHONPATH=/workspace" in c for c in steps))
        self.assertEqual(sum("os.kill(-1" in c and "-user 65534 -delete" in c for _, c in commands), 2)   # cleaned after each

    def test_a_lost_stream_is_the_pods_fault_and_the_step_reruns_on_a_new_pod(self):
        pool, created, killed, _ = self.pool(["lost", "pass"])
        self.assertEqual(pool.grade("code", 10)["status"], "success")
        self.assertEqual(killed, ["pod0"])
        self.assertEqual(len(created), 2)

    def test_a_pod_that_cannot_be_created_is_retried_like_a_lost_one(self):
        pool, created, killed, _ = self.pool(["pass"], failing_creates=2)
        self.assertEqual(pool.grade("code", 10)["status"], "success")
        self.assertEqual(len(created), 1)
        self.assertEqual(pool.created, 1)   # the failed creates are not counted as pool members

    def test_a_closed_pool_aborts_the_step_past_the_adapters_except_exception(self):
        pool, created, killed, _ = self.pool(["pass"])
        pool.closed = True   # --phase handoff closed it
        with self.assertRaises(osb.GradingAborted):
            pool.grade("code", 10)
        self.assertFalse(issubclass(osb.GradingAborted, Exception))   # the adapter would score an Exception 0.0

    def test_a_pod_created_after_close_never_runs_a_step_and_is_deleted(self):
        import asyncio
        import threading
        gate = asyncio.Event()
        pool, created, killed, commands = self.pool(["pass"], create_gate=gate)
        pool.closed_label_cleanup = []
        osb.delete_run_sandboxes = self._fake_delete(pool)
        outcome = {}

        def step():
            try:
                outcome["result"] = pool.grade("code", 10)
            except osb.GradingAborted as exc:
                outcome["aborted"] = str(exc)
        worker = threading.Thread(target=step)
        worker.start()
        while not pool.creating:   # the create request is in flight
            pass
        pool.close()   # cancels it
        pool.loop.call_soon_threadsafe(gate.set)
        worker.join(10)
        self.assertIn("aborted", outcome)
        self.assertFalse([c for _, c in commands if "python3 /tmp/" in c])   # no step ran
        self.assertEqual(pool.pods, {})
        self.assertEqual(pool.closed_label_cleanup, [pool.label])   # leftovers deleted by the run's label

    def test_a_pod_whose_create_returns_after_close_is_killed_at_once(self):
        pool, created, killed, commands = self.pool(["pass"])
        osb.delete_run_sandboxes = self._fake_delete(pool)
        pool.closed = True   # closed between the request and its answer

        async def late():
            return await pool._new_pod()
        with self.assertRaises(osb._PoolClosed):
            pool.call(late())
        self.assertEqual(killed, ["pod0"])
        self.assertEqual(pool.pods, {})

    def _fake_delete(self, pool):
        original = osb.delete_run_sandboxes
        self.addCleanup(setattr, osb, "delete_run_sandboxes", original)

        async def delete(label):
            pool.closed_label_cleanup = getattr(pool, "closed_label_cleanup", []) + [label]
            return 0
        return delete

    WRAPPER = "for _label, _py in [('2024', '/opt/env2024/bin/python'), ('2025', '/opt/env2025/bin/python')]:\n"

    def test_a_killed_wrapper_is_not_a_verdict_the_step_reruns_on_a_new_pod(self):
        pool, created, killed, _ = self.pool(["killed", "fail"])
        result = pool.grade(self.WRAPPER, 10)
        self.assertEqual(result["status"], "error")   # the genuine verdict of the second pod: both environments FAIL
        self.assertIn("SCV_ENV 2025 FAIL", result["output"])
        self.assertEqual(killed, ["pod0"])

    def test_three_killed_wrappers_abort_instead_of_scoring_the_step_wrong(self):
        pool, created, killed, _ = self.pool(["killed", "killed", "killed"])
        with self.assertRaises(osb.GradingAborted):
            pool.grade(self.WRAPPER, 10)

    def test_callers_waiting_for_a_free_pod_are_woken_when_the_pool_closes(self):
        import asyncio
        import threading
        import time
        gate = asyncio.Event()
        pool, created, killed, commands = self.pool(["pass", "pass"], size=1)
        original = osb.delete_run_sandboxes
        self.addCleanup(setattr, osb, "delete_run_sandboxes", original)

        async def delete(label):
            return 0
        osb.delete_run_sandboxes = delete
        holder_run = pool._run

        async def slow_run(pod, command, seconds):   # the one pod is busy until the gate opens
            if "python3 /tmp/" in command:
                await gate.wait()
            return await holder_run(pod, command, seconds)
        pool._run = slow_run
        outcome = []

        def step():
            try:
                pool.grade("code", 10)
                outcome.append("graded")
            except osb.GradingAborted:
                outcome.append("aborted")
        threads = [threading.Thread(target=step) for _ in range(2)]
        for t in threads:
            t.start()
        time.sleep(0.3)   # one holds the pod, the other waits for it
        pool.close()
        pool.loop.call_soon_threadsafe(gate.set)
        for t in threads:
            t.join(5)
        self.assertFalse(any(t.is_alive() for t in threads))   # nobody left waiting
        # the waiter is woken and aborted; the step already on the pod ends with its own complete verdict (the stand-in
        # pod is not interrupted by the kill; a real one would end the stream, which aborts it too)
        self.assertEqual(len(outcome), 2)
        self.assertIn("aborted", outcome)

    def test_every_close_waits_for_the_one_cleanup(self):
        import asyncio
        import threading
        import time
        pool, created, killed, _ = self.pool(["pass"])
        original = osb.delete_run_sandboxes
        self.addCleanup(setattr, osb, "delete_run_sandboxes", original)
        state = {"done": False}

        async def slow_delete(label):
            await asyncio.sleep(0.5)
            state["done"] = True
            return 0
        osb.delete_run_sandboxes = slow_delete
        first = threading.Thread(target=pool.close)   # the hand-off thread
        first.start()
        time.sleep(0.1)
        pool.close()   # the main thread's own close: must not return before the clean-up has finished
        self.assertTrue(state["done"])
        first.join(5)

    def test_three_lost_pods_stop_the_run_instead_of_scoring_the_step(self):
        pool, created, killed, _ = self.pool(["lost", "lost", "lost"])
        with self.assertRaisesRegex(osb.GradingAborted, "stopping instead of scoring it wrong"):
            pool.grade("code", 10)
        self.assertEqual(len(killed), 3)

    def test_the_image_must_be_pinned_by_digest(self):
        with mock.patch.dict(os.environ, {"OFFICIAL_SCV_IMAGE": "ghcr.io/x/y:latest"}):
            with self.assertRaises(SystemExit):
                osb.pinned_image()
        with mock.patch.dict(os.environ, {"OFFICIAL_SCV_IMAGE": "ghcr.io/x/y@sha256:abc"}):
            self.assertEqual(osb.pinned_image(), "ghcr.io/x/y@sha256:abc")


if __name__ == "__main__":
    unittest.main()
