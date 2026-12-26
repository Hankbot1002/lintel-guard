"""Unit tests for the per-call threshold override on LintelGuard.check."""

import os
import sys
import shutil
import tempfile
import types as _types
import unittest
from contextlib import contextmanager

# ---------------------------------------------------------------------------
# Ensure the repo root (parent of tests/) is on sys.path.
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# ---------------------------------------------------------------------------
# Minimal torch stub – only installed when real torch is NOT available.
# ---------------------------------------------------------------------------


def _install_torch_stub():
    """Register a minimal torch stub in sys.modules if real torch is missing."""
    try:
        import torch  # noqa: F401
        return  # real torch is available – nothing to do
    except ImportError:
        pass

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

        def to(self, device):
            return self

        def float(self):
            return self

        def __getitem__(self, key):
            if isinstance(key, tuple):
                row, col = key
                return _ScalarTensor(self.data[row][col])
            return self.data[key]

        def tolist(self):
            return self.data

        def item(self):
            if hasattr(self, "_scalar_value"):
                return self._scalar_value
            return self.data

    class _ScalarTensor:
        """A scalar tensor returned by __getitem__ on a 2-D tensor."""

        def __init__(self, value):
            self._value = float(value)

        def item(self):
            return self._value

        def float(self):
            return self

        def to(self, device):
            return self

    class _FakeDevice:
        def __init__(self, name):
            self.name = name

        def __repr__(self):
            return f"device('{self.name}')"

    @contextmanager
    def _no_grad():
        yield

    _torch = _types.ModuleType("torch")
    _torch.__path__ = []  # make it a package so "import torch.nn" works

    # torch.nn sub-package
    _nn = _types.ModuleType("torch.nn")
    _nn.__path__ = []

    class _Module:
        def __init__(self):
            pass

        def __call__(self, *args, **kwargs):
            return self

    class _Linear:
        def __init__(self, *args, **kwargs):
            pass

    class _Parameter:
        def __init__(self, data=None, requires_grad=True):
            self.data = data
            self.requires_grad = requires_grad

    def _init(module):
        pass

    _nn.Module = _Module
    _nn.Linear = _Linear
    _nn.Parameter = _Parameter
    _nn.init = _init

    _torch.nn = _nn
    _torch.Tensor = _FakeTensor
    _torch.no_grad = _no_grad

    def _softmax(t, dim=-1):
        if isinstance(t, _FakeTensor):
            return t.softmax(dim=dim)
        return t

    _torch.softmax = _softmax
    _torch.zeros = lambda shape, dtype=None: _FakeTensor(
        [[0.0] * shape[1]] if len(shape) > 1 else [0.0] * shape[0], dtype=dtype
    )
    _torch.tensor = lambda data, dtype=None: _FakeTensor(data, dtype=dtype)
    _torch.long = "long"
    _torch.float32 = "float32"
    _torch.device = lambda name: _FakeDevice(name)

    sys.modules["torch"] = _torch
    sys.modules["torch.nn"] = _nn


def _install_transformers_stub():
    """Register a minimal transformers stub if real transformers is missing."""
    try:
        import transformers  # noqa: F401
        return  # real transformers is available
    except ImportError:
        pass

    _transformers = _types.ModuleType("transformers")
    _transformers.__path__ = []

    class _AutoModelForSequenceClassification:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class _AutoTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def __call__(self, *args, **kwargs):
            return {}

    _transformers.AutoModelForSequenceClassification = _AutoModelForSequenceClassification
    _transformers.AutoTokenizer = _AutoTokenizer

    sys.modules["transformers"] = _transformers


_install_torch_stub()
_install_transformers_stub()

# Now import torch (real or stub) for use in test helpers below.
import torch  # noqa: E402

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from lintel_guard import cli, load, proxy  # noqa: E402
from lintel_guard.model import LintelGuard  # noqa: E402


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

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

        # Reset module-level guard cache to prevent cross-test leaks.
        import lintel_guard.model as _model
        self._orig_default_guard = getattr(_model, "_DEFAULT_GUARD", None)
        _model._DEFAULT_GUARD = None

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

        # Restore module-level guard cache.
        import lintel_guard.model as _model
        _model._DEFAULT_GUARD = self._orig_default_guard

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
