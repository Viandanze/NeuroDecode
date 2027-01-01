"""Regression tests for the strict-protocol model factory in benchmark_lr.py.

The strict-protocol EEGNet used to be built without BatchNorm, which is not the
canonical EEGNet (Lawhern et al., 2018) and cost ~6 accuracy points in this
protocol.  ``build_deep_model("eegnet", ...)`` must therefore return a model
whose backbone normalises after every conv block.
"""

import importlib.util
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "scripts" / "benchmark_lr.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("benchmark_lr_under_test", BENCH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_lr_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_eegnet_factory_enables_batchnorm():
    bench = _load_bench()
    model = bench.build_deep_model("eegnet", n_channels=8, n_times=128, n_classes=2)
    assert model.backbone.use_batchnorm is True
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())


def test_eegnet_factory_forward_shape():
    bench = _load_bench()
    model = bench.build_deep_model("eegnet", n_channels=8, n_times=128, n_classes=2)
    model.eval()
    out = model(torch.randn(2, 1, 8, 128))
    assert tuple(out.shape) == (2, 2)


def test_eegnet_separable_block_normalises_once():
    """The separable conv must use its BatchNorm exactly once per forward pass.

    The old forward_features applied the same ``bn3`` after the depthwise conv
    *and* again after the pointwise conv, with an ELU in between.  That is not
    canonical EEGNet and cost ~16 accuracy points on the strict protocol.
    """
    bench = _load_bench()
    model = bench.build_deep_model("eegnet", n_channels=8, n_times=128, n_classes=2)
    model.eval()
    bn3 = model.backbone.bn3
    calls = []
    handle = bn3.register_forward_hook(lambda *_: calls.append(1))
    try:
        model(torch.randn(2, 1, 8, 128))
    finally:
        handle.remove()
    assert len(calls) == 1



def test_tcn_factory_forward_shape():
    """TCN is the fourth deep decoder of the benchmark table."""
    bench = _load_bench()
    model = bench.build_deep_model("tcn", n_channels=8, n_times=128, n_classes=2)
    model.eval()
    out = model(torch.randn(2, 1, 8, 128))
    assert tuple(out.shape) == (2, 2)


def test_ensemble_members_are_supported_decoders():
    """Soft voting averages the decoders that are above chance on their own."""
    bench = _load_bench()
    members = set(bench.ENSEMBLE_MEMBERS)
    assert {"csp", "riemann"} <= members
    for name in members - {"csp", "riemann"}:
        model = bench.build_deep_model(name, n_channels=8, n_times=128, n_classes=2)
        assert isinstance(model, torch.nn.Module)
