"""Small integration tests using real sockets and exec, without Torch unless FFS_TEST_METAL=1."""

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastfuncstuff import daemon

_TOOL = """
import os, sys, time, warnings

def main():
    print(os.getpid(), os.getcwd(), os.getenv("TOKEN"), sys.argv[1], flush=True)
    print(sys.stdin.readline().strip(), file=sys.stderr)
    assert os.getenv("FFS_DAEMON") == "0"
    assert "poison" not in os.environ
    assert warnings.filters[0][0] != "error" or warnings.filters[0][2] != UserWarning
    os.environ["poison"] = "yes"
    warnings.simplefilter("error", UserWarning)
    os.chdir("/")
    if sys.argv[1] == "metal":
        import torch, uuid
        name = "probe_" + uuid.uuid4().hex
        shader = torch.mps.compile_shader(
            "kernel void " + name + "(device float* out, uint i [[thread_position_in_grid]])"
            "{out[i] = float(i + 7);}"
        )
        out = torch.empty(8, device="mps")
        getattr(shader, name)(out)
        assert out.cpu().tolist() == list(range(7, 15))
    if sys.argv[1] == "short":
        time.sleep(0.2)
    if sys.argv[1] in ("wait", "consume-wait"):
        time.sleep(10)
    if sys.argv[1] == "crash":
        os._exit(17)
    if sys.argv[1] == "error":
        raise SystemExit(3)
"""
_SERVER = """
from fastfuncstuff import daemon, _daemon_pool, _daemon_policy
_daemon_policy.REUSABLE |= {"tinycli"}
_daemon_pool._SPARE_SECONDS = 0.3
daemon.serve(preload=("json",), idle_timeout=10)
"""
_CLIENT = """
import sys
from fastfuncstuff import daemon
module = "singlecli" if sys.argv[1].startswith("consume") else "tinycli"
rc = daemon.dispatch_to_daemon(module, "tiny", sys.argv[1:], sock_path=daemon.resolve_socket_path())
sys.exit(99 if rc is None else rc)
"""


@unittest.skipUnless(sys.platform == "darwin", "macOS pool")
class PoolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "tinycli.py").write_text(_TOOL)
        (self.root / "singlecli.py").write_text(_TOOL)
        env = patch.dict(
            os.environ,
            XDG_RUNTIME_DIR=tmp.name,
            PYTHONPATH=os.pathsep.join((str(Path(daemon.__file__).resolve().parents[1]), tmp.name)),
        )
        env.start()
        self.addCleanup(env.stop)
        for key in ("FFS_DAEMON", "FFS_DAEMON_SOCK", "FFS_AUDIT"):
            os.environ.pop(key, None)
        self.assertEqual(daemon.resolve_socket_path(), daemon.default_socket_path())
        self.server = subprocess.Popen([sys.executable, "-c", _SERVER], cwd=self.root)
        self.addCleanup(self.shutdown)
        self.until(lambda st: st["idle"] == 1)

    def shutdown(self):
        if self.server.poll() is None:
            daemon.stop_daemon()
        try:
            self.server.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.server.kill()
            self.server.wait()
            self.fail("coordinator did not stop")

    def until(self, condition, attempts=100):
        for _ in range(attempts):
            if self.server.poll() is not None:
                self.fail(f"server exited {self.server.returncode}")
            st = daemon.query_daemon("status")
            if st and condition(st):
                return st
            time.sleep(0.03)
        self.fail(str(st))

    def call(self, cmd, rc=0, **env):
        res = subprocess.run(
            [sys.executable, "-c", _CLIENT, cmd],
            cwd=self.root,
            env=dict(os.environ, **env),
            text=True,
            capture_output=True,
            input=cmd + "\n",
            timeout=30 if cmd == "metal" else 4,
        )
        self.assertEqual(res.returncode, rc, res)
        if rc != 99:
            self.assertEqual(
                res.stdout.split()[1:], [str(self.root.resolve()), str(env.get("TOKEN")), cmd]
            )
            if cmd != "crash":
                self.assertEqual(res.stderr.strip(), cmd)
            return res.stdout.split()[0]

    def test_reuse_and_fallback(self):
        first = self.call("a", TOKEN="one")
        self.assertEqual(first, self.call("b", TOKEN="two"))
        self.call("cpu,2", 99)
        self.call("mismatch", 99, PYTORCH_ENABLE_MPS_FALLBACK="different")
        self.assertEqual(first, self.call("error", 3))
        self.assertNotEqual(first, self.call("after"))
        with patch.dict(os.environ, FFS_DAEMON="0"):
            self.assertIsNone(daemon.resolve_socket_path())

    def test_crash_and_cancel(self):
        self.assertNotEqual(self.call("crash", 17), self.call("after"))
        with subprocess.Popen(
            [sys.executable, "-c", _CLIENT, "wait"],
            cwd=self.root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as client:
            self.until(lambda st: st["active_children"] == 1)
            other = self.call("concurrent")
            client.send_signal(signal.SIGINT)
            self.assertEqual(client.wait(timeout=3), 130)
            self.assertEqual(other, self.call("next"))
        self.until(lambda st: st["workers"] == 1 and st["idle"] == 1)

    def test_auto_discovery_cli_and_restart(self):
        cmd = [sys.executable, "-m", "fastfuncstuff.cli.info", "-help"]
        cold = subprocess.check_output(
            cmd, cwd=self.root, env=dict(os.environ, FFS_DAEMON="0"), timeout=3
        )
        self.assertEqual(daemon.query_daemon("status")["requests"], 0)
        self.assertEqual(cold, subprocess.check_output(cmd, cwd=self.root, timeout=3))
        self.assertEqual(daemon.query_daemon("status")["requests"], 1)
        old = self.call("first")
        self.shutdown()
        self.assertFalse(Path(daemon.default_socket_path()).exists())
        self.server = subprocess.Popen([sys.executable, "-c", _SERVER], cwd=self.root)
        self.until(lambda st: st["idle"] == 1)
        self.assertNotEqual(old, self.call("second"))

    def test_spare_shrinks(self):
        with subprocess.Popen(
            [sys.executable, "-c", _CLIENT, "short"],
            cwd=self.root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as client:
            self.until(lambda st: st["active_children"] == 1)
            self.call("parallel")
            self.assertEqual(client.wait(timeout=3), 0)
        self.until(lambda st: st["workers"] == 1 and st["recycled"] == 1)

    @unittest.skipUnless(os.environ.get("FFS_TEST_METAL") == "1", "opt-in live Metal compiler test")
    def test_uncached_metal(self):
        self.shutdown()
        self.server = subprocess.Popen(
            [sys.executable, "-c", _SERVER.replace('preload=("json",), ', "")], cwd=self.root
        )
        self.until(lambda st: st["idle"] == 1, attempts=1000)
        # Force two distinct compilations in the same preloaded interpreter.
        self.assertEqual(self.call("metal"), self.call("metal"))

    def test_idle_timeout(self):
        self.shutdown()
        server = _SERVER.replace("idle_timeout=10", "idle_timeout=0.15")
        self.server = subprocess.Popen([sys.executable, "-c", server], cwd=self.root)
        self.until(lambda st: st["idle"] == 1)
        self.assertEqual(self.server.wait(timeout=3), 0)
        self.assertFalse(Path(daemon.default_socket_path()).exists())

    def test_consumed_worker_is_replaced_after_success(self):
        first = self.call("a")
        self.assertEqual(self.call("consume"), first)
        self.assertNotEqual(self.call("next"), first)
        status = daemon.query_daemon("status")
        self.assertEqual(status["single_use"], 1)
        self.assertEqual(status["recycled"], 1)

    def test_single_use_replacement_loads_while_the_job_runs(self):
        with subprocess.Popen(
            [sys.executable, "-c", _CLIENT, "consume-wait"],
            cwd=self.root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as client:
            self.until(lambda st: st["active_children"] == 1 and st["idle"] == 1)
            # Unused, the spare goes after _SPARE_SECONDS (0.3 here), and a long job must
            # not bring it back again and again.
            self.until(lambda st: st["workers"] == 1 and st["recycled"] == 1)
            time.sleep(0.8)
            status = daemon.query_daemon("status")
            self.assertEqual((status["workers"], status["recycled"]), (1, 1))
            client.send_signal(signal.SIGINT)
            self.assertEqual(client.wait(timeout=3), 130)
        self.until(lambda st: st["workers"] == 1 and st["idle"] == 1)


class PolicyTests(unittest.TestCase):
    def test_inventory_matches_policy(self):
        from fastfuncstuff import _daemon_policy as policy

        document = Path(__file__).resolve().parents[1] / "docs" / "daemon-macos.md"
        sections = document.read_text().split("## ")[1:4]
        scripts = daemon.SCRIPT_TO_MODULE
        one_shot = set(scripts.values()) - policy.COLD - policy.REUSABLE
        for section, modules in zip(
            sections, (policy.REUSABLE, one_shot, policy.COLD), strict=True
        ):
            listed = re.findall(r"`(ffs_\w+)`", section.split("Also bypass")[0])
            self.assertCountEqual(listed, [s for s, m in scripts.items() if m in modules])

    def test_mac_routes(self):
        from fastfuncstuff import _daemon_policy as policy

        scripts = daemon.SCRIPT_TO_MODULE
        self.assertTrue(policy.REUSABLE.isdisjoint(policy.COLD))
        self.assertIn(scripts["ffs_util_blur"], policy.REUSABLE)
        self.assertNotIn(scripts["ffs_ica"], policy.REUSABLE)
        self.assertNotIn(scripts["ffs_util_reface"], policy.REUSABLE)
        self.assertTrue(policy.needs_cold(scripts["ffs_profile"], []))
        for tool, flag in (
            ("ffs_qwarp", "-deterministic"),
            ("ffs_formwarp", "-determ"),
            ("ffs_hrfopt", "-selection-spec=a"),
            ("ffs_denoise", "-selection_spec"),
        ):
            self.assertTrue(policy.needs_cold(scripts[tool], [flag]))
            self.assertFalse(policy.needs_cold(scripts[tool], ["-device", "mps"]))
