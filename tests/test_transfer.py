"""Gradient reversal layer regression tests (DANN).

The old implementation put ``backward`` on an ``nn.Module``, so autograd never
called it and the layer silently acted as an identity. These tests pin the
reversal behaviour down.
"""

import torch

from src.training.transfer import GradientReversalLayer


def test_forward_is_identity():
    x = torch.randn(4, 6)
    out = GradientReversalLayer(0.5)(x)
    assert torch.equal(out, x)


def test_backward_reverses_and_scales_gradient():
    x = torch.ones(2, 3, requires_grad=True)
    y = GradientReversalLayer(0.5)(x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full((2, 3), -0.5))


def test_lambda_one_keeps_magnitude():
    x = torch.ones(2, 3, requires_grad=True)
    y = GradientReversalLayer(1.0)(x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full((2, 3), -1.0))


def test_zero_lambda_blocks_gradient():
    x = torch.ones(2, 3, requires_grad=True)
    y = GradientReversalLayer(0.0)(x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.zeros(2, 3))


def test_gradients_reach_upstream_layers():
    """A real module upstream must receive the reversed gradient."""
    lin = torch.nn.Linear(4, 2, bias=False)
    x = torch.ones(1, 4)
    h = lin(x)
    y = GradientReversalLayer(1.0)(h)
    y.sum().backward()
    # dL/dh = -1 -> dL/dW = -1 outer x
    assert torch.allclose(lin.weight.grad, -torch.ones(2, 4))
