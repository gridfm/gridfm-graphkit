# Copyright 2026 GridFM Contributors
"""Tests that the bus -> gen layers need no query and key parameters."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import yaml
from torch_geometric.nn import TransformerConv

import gridfm_graphkit.models.gnn_heterogeneous_gns as gns
from gridfm_graphkit.io.param_handler import NestedNamespace
from gridfm_graphkit.models.utils import UniformTransformerConv

_BUS_TO_GEN = ("bus", "connected_to", "gen")
_UNUSED = ("lin_key.weight", "lin_key.bias", "lin_query.weight", "lin_query.bias")
_USED = {
    "lin_value.weight",
    "lin_value.bias",
    "lin_skip.weight",
    "lin_skip.bias",
    "lin_beta.weight",
}
_IN, _OUT, _HEADS = 24, 24, 8


def _conv_pair(dtype=torch.float32, dropout=0.0):
    """Return both layers with the same weights."""
    kwargs = {"heads": _HEADS, "dropout": dropout, "beta": True}
    reference = TransformerConv(_IN, _OUT, **kwargs).to(dtype)
    conv = UniformTransformerConv(_IN, _OUT, **kwargs).to(dtype)
    conv.load_state_dict(reference.state_dict())
    return reference, conv


def _run(conv, x_bus, x_gen, edge_index):
    """Return the output and every gradient of one forward and backward pass."""
    x_bus = x_bus.clone().requires_grad_()
    x_gen = x_gen.clone().requires_grad_()
    torch.manual_seed(1)  # same dropout mask for both layers
    out = conv((x_bus, x_gen), edge_index)
    out.square().sum().backward()
    grads = {name: p.grad for name, p in conv.named_parameters()}
    return out.detach(), {"x_bus": x_bus.grad, "x_gen": x_gen.grad, **grads}


@pytest.mark.parametrize("dropout", [0.0, 0.3])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
def test_matches_transformer_conv_for_single_edges(dtype, tol, dropout):
    """Output and gradients are the same when no generator has two edges."""
    torch.manual_seed(0)
    reference, conv = _conv_pair(dtype, dropout)
    x_bus = torch.randn(10, _IN, dtype=dtype)
    x_gen = torch.randn(7, _IN, dtype=dtype)
    # Buses 3 and 5 have two generators each. Generator 6 has no bus.
    edge_index = torch.tensor([[3, 3, 5, 0, 9, 5], [0, 1, 2, 3, 4, 5]])

    expected, expected_grads = _run(reference, x_bus, x_gen, edge_index)
    out, grads = _run(conv, x_bus, x_gen, edge_index)

    torch.testing.assert_close(out, expected, rtol=0, atol=tol)
    assert set(grads) == {"x_bus", "x_gen"} | _USED
    for name, grad in grads.items():
        assert grad.abs().max() > 0, name
        torch.testing.assert_close(grad, expected_grads[name], rtol=tol, atol=tol)
    # The layers that were removed never had a gradient.
    for name in _UNUSED:
        assert torch.count_nonzero(expected_grads[name]) == 0, name


def test_several_edges_are_averaged():
    """A target node with several edges gets the mean of their messages."""
    torch.manual_seed(0)
    _, conv = _conv_pair(torch.float64)
    x_bus = torch.randn(3, _IN, dtype=torch.float64)
    x_gen = torch.randn(1, _IN, dtype=torch.float64)

    out = conv((x_bus, x_gen), torch.tensor([[0, 1, 2], [0, 0, 0]]))
    expected = conv((x_bus.mean(0, keepdim=True), x_gen), torch.tensor([[0], [0]]))

    torch.testing.assert_close(out, expected)


def _model(task="PowerFlow", bus_to_gen_conv=UniformTransformerConv, num_layers=3):
    with open("tests/config/datamodule_test_base_config.yaml") as f:
        config = yaml.safe_load(f)
    config["task"]["task_name"] = task
    config["model"].update(hidden_size=24, attention_head=8, num_layers=num_layers)
    torch.manual_seed(0)
    with mock.patch.object(gns, "UniformTransformerConv", bus_to_gen_conv):
        return gns.GNS_heterogeneous(NestedNamespace(**config))


def _batch(n_bus=6, n_gen=4):
    """Return a ring of buses; bus 0 has two generators."""
    torch.manual_seed(0)
    ring = torch.arange(n_bus)
    edge_index = torch.stack([ring, ring.roll(-1)])
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    gen_to_bus = torch.tensor([[0, 1, 2, 3], [0, 0, 2, 4]])
    bus_type = torch.tensor([2, 0, 1, 0, 1, 0])
    return SimpleNamespace(
        x_dict={"bus": torch.rand(n_bus, 15), "gen": torch.rand(n_gen, 6)},
        edge_index_dict={
            ("bus", "connects", "bus"): edge_index,
            ("gen", "connected_to", "bus"): gen_to_bus,
            _BUS_TO_GEN: gen_to_bus.flip(0),
        },
        edge_attr_dict={("bus", "connects", "bus"): torch.rand(2 * n_bus, 10)},
        mask_dict={
            "bus": torch.ones(n_bus, 15, dtype=torch.bool),
            "gen": torch.ones(n_gen, 6, dtype=torch.bool),
            "PQ": bus_type == 0,
            "PV": bus_type == 1,
            "REF": bus_type == 2,
        },
    )


def test_model_parameter_savings():
    """A 12-layer model with hidden size 24 and 8 heads drops 824,832 parameters."""

    def count(model):
        return [sum(p.numel() for p in layer.parameters()) for layer in model.layers]

    before = count(_model(bus_to_gen_conv=TransformerConv, num_layers=12))
    after = count(_model(num_layers=12))

    # The input of the first layer is smaller: hidden_size, not hidden_size * heads.
    assert [b - a for b, a in zip(before, after)] == [9_600] + [74_112] * 11
    assert sum(before) - sum(after) == 824_832


def test_model_loads_older_checkpoints():
    """Older checkpoints load with ``strict=True`` and give the same predictions."""
    reference = _model(bus_to_gen_conv=TransformerConv)
    checkpoint = reference.state_dict()
    model = _model()
    assert len(checkpoint) - len(model.state_dict()) == 4 * model.num_layers

    # A given seed gives the same initial weights as before.
    for name, value in model.state_dict().items():
        assert torch.equal(value, checkpoint[name]), name

    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    model.load_state_dict(checkpoint, strict=True)

    expected, out = reference(_batch()), model(_batch())
    for node_type in ("bus", "gen"):
        torch.testing.assert_close(out[node_type], expected[node_type])


@pytest.mark.parametrize("task", ["PowerFlow", "OptimalPowerFlow", "StateEstimation"])
def test_every_trainable_parameter_gets_a_gradient(task):
    """No trainable parameter of the model is left without a gradient."""
    model = _model(task)
    out = model(_batch())
    loss = out["bus"].square().sum() + sum(model.layer_residuals.values())
    if task != "StateEstimation":
        loss = loss + out["gen"].square().sum()
    loss.backward()

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert parameter.grad.abs().max() > 0, name
