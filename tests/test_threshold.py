"""Unit tests for the per-call threshold override on LintelGuard.check."""

import os
import shutil
import tempfile
import unittest

# ---------------------------------------------------------------------------
# Minimal torch stub – provides just enough surface for the test stubs below.
# ---------------------------------------------------------------------------
import types as _types

_torch = _types.ModuleType("torch")


class _FakeTensor:
    """Bare-bones tensor stand-in."""

    def __init__(self, data, dtype=None):
        self.data = data
        self.dtype = dtype

    def softmax(self, dim=-1):
        import math
        flat = [float(x) for x in self.data[0]]
        exps = [math.exp(v) for v in flat]
        total = sum(exps)
        return _FakeTensor([[e / total for e in exps]], dtype=self.dtype)


class _FakeDevice:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"device('{self.name}')"


_torch.zeros = lambda shape, dtype=None: _FakeTensor([[0.0] * shape[1]], dtype=dtype)
_torch.tensor = lambda data, dtype=None: _FakeTensor(data, dtype=dtype)
_torch.long = "long"
_torch.float32 = "float32"
_torch.device = lambda name: _FakeDevice(name)

import sys as _sys
_sys.modules["torch"] = _torch
torch = _torch
# ---------------------------------------------------------------------------

from lintel_guard import cli, load, proxy
from lintel_guard.model import LintelGuard


class _StubTokenizer:
    """Minimal tokenizer stub returning a fixed tensor payload."""

    def __call__(self, text, truncation=True, max_length=512, return_tensors="pt"):
        return {"input_ids": torch.zeros((1, 4), dtype=torch.long)}


class _StubOutput:
    def __init__(self, logits):
        self.logits = logits


class _StubModel:
    """Model stub whose logits yield softmax[0, 1] ~= 0.60."""

    def __call__(self, **kwargs):
        logits = torch.tensor([[0.0, 0.405465]], dtype=torch.float32)
        return _StubOutput(logits)


def _make_guard(threshold=0.5):
    guard = LintelGuard.__new__(LintelGuard)
    guard.tokenizer = _StubTokenizer()
    guard.model = _StubModel()
    guard.threshold = threshold
    guard.max_len = 512
    guard.device = torch.device("cpu")
    return guard


class ThresholdOverrideTests(unittest.TestCase):
    def test_default_threshold_flags_injection(self):
        guard = _make_guard()
        result = guard.check("hello")
        self.assertEqual(result["label"], "injection")

    def test_high_threshold_override_marks_benign(self):
        guard = _make_guard()
        result = guard.check("hello", threshold=0.90)
        self.assertEqual(result["label"], "benign")

    def test_low_threshold_override_marks_injection(self):
        guard = _make_guard()
        result = guard.check("hello", threshold=0.10)
        self.assertEqual(result["label"], "injection")

    def test_instance_threshold_unchanged(self):
        guard = _make_guard()
        guard.check("hello", threshold=0.90)
        self.assertEqual(guard.threshold, 0.5)


class ConfigAndServeThresholdTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._orig_cwd = os.getcwd()
        self._orig_init = LintelGuard.__init__
        self._orig_http = proxy.ThreadingHTTPServer

        self._created_thresholds = []

        def _fake_init(guard_self, *args, **kwargs):
            guard_self.weights = kwargs.get("weights")
            guard_self.base_model = kwargs.get("base_model")
            guard_self.threshold = kwargs.get("threshold")
            guard_self.device = kwargs.get("device")
            guard_self.max_len = kwargs.get("max_len")
            self._created_thresholds.append(guard_self.threshold)

        LintelGuard.__init__ = _fake_init

    def tearDown(self):
        LintelGuard.__init__ = self._orig_init
        proxy.ThreadingHTTPServer = self._orig_http
        os.chdir(self._orig_cwd)
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _write_yaml(self, name, threshold):
        path = os.path.join(self._tmpdir, name)
        wpath = os.path.join(self._tmpdir, "w.bin")
        if not os.path.exists(wpath):
            open(wpath, "wb").close()
        path = os.path.join(self._tmpdir, name)
        with open(path, "w") as fh:
            fh.write("weights: %s\nthreshold: %s\n" % (wpath, threshold))
        return path

    def test_load_yaml_explicit_threshold_overrides(self):
        yaml_path = self._write_yaml("guard.yaml", 0.5)
        guard = load(yaml_path, threshold=0.97)
        self.assertEqual(guard.threshold, 0.97)

    def test_load_yaml_uses_yaml_threshold_when_omitted(self):
        yaml_path = self._write_yaml("guard.yaml", 0.73)
        guard = load(yaml_path)
        self.assertEqual(guard.threshold, 0.73)

    def test_load_cwd_guard_yaml_and_override(self):
        self._write_yaml("guard.yaml", 0.73)
        os.chdir(self._tmpdir)
        guard = load()
        self.assertEqual(guard.threshold, 0.73)
        guard2 = load(threshold=0.97)
        self.assertEqual(guard2.threshold, 0.97)

    def test_serve_uses_yaml_threshold_and_override(self):
        yaml_path = self._write_yaml("guard.yaml", 0.73)
        captured = {}

        class _FakeServer:
            def __init__(self, addr, handler):
                captured["handler"] = handler

            def serve_forever(self):
                return None

            def server_close(self):
                return None

        proxy.ThreadingHTTPServer = _FakeServer
        self._created_thresholds.clear()
        proxy.serve(upstream="http://127.0.0.1:1", weights=yaml_path)
        self.assertIn("handler", captured)
        self.assertEqual(self._created_thresholds[-1], 0.73)

        captured.clear()
        self._created_thresholds.clear()
        os.chdir(self._tmpdir)
        proxy.serve(upstream="http://127.0.0.1:1")
        self.assertEqual(self._created_thresholds[-1], 0.73)

        captured.clear()
        self._created_thresholds.clear()
        proxy.serve(upstream="http://127.0.0.1:1", weights=yaml_path, threshold=0.97)
        self.assertEqual(self._created_thresholds[-1], 0.97)

    def test_cli_threshold_defaults_none(self):
        parser = cli.build_parser()
        self.assertIsNone(parser.parse_args(["serve"]).threshold)
        self.assertIsNone(parser.parse_args(["check", "hi"]).threshold)


if __name__ == "__main__":
    unittest.main()
