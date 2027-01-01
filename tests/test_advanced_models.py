"""Regression tests for the advanced EEG models (TCN / ShallowConvNet / EEGConformer).

TCN.forward used to crash with

    RuntimeError: Tensors must have same number of dimensions: got 2 and 3

because the spatial-attention branch kept the flattened (C*T) time axis and was
concatenated with the 2-D pooled temporal features. These tests pin the tensor
shapes down so the bug cannot come back.
"""

import pytest
import torch

from src.models.advanced import EEGConformer, ShallowConvNet, TCN


N_CHANNELS = 8
N_TIMES = 128
N_CLASSES = 2
BATCH = 3


@pytest.fixture
def x():
    return torch.randn(BATCH, 1, N_CHANNELS, N_TIMES)


def test_tcn_forward_shape(x):
    model = TCN(n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=N_CLASSES)
    logits = model(x)
    assert logits.shape == (BATCH, N_CLASSES)


def test_tcn_return_features(x):
    model = TCN(n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=N_CLASSES)
    logits, features = model(x, return_features=True)
    assert logits.shape == (BATCH, N_CLASSES)
    assert features.shape == (BATCH, model.n_filters + N_CHANNELS)


def test_tcn_backward(x):
    model = TCN(n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=N_CLASSES)
    logits = model(x)
    logits.sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_tcn_attention_is_time_averaged(x):
    """The channel branch must collapse the time axis, not keep it."""
    model = TCN(n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=N_CLASSES)
    model.eval()
    with torch.no_grad():
        _, features = model(x, return_features=True)
    assert features.dim() == 2
    assert features.shape[1] == model.n_filters + N_CHANNELS


def test_shallow_convnet_forward(x):
    model = ShallowConvNet(n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=N_CLASSES)
    assert model(x).shape == (BATCH, N_CLASSES)


def test_eeg_conformer_forward(x):
    model = EEGConformer(n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=N_CLASSES)
    assert model(x).shape == (BATCH, N_CLASSES)
