"""PhysicsDecoderPF's PQ-bus convention (#144): a PQ bus has no generation, so fixed
generation there must be folded into its load before the graph is built."""

import torch

from gridfm_graphkit.datasets.globals import BS, GS, PD_H, PG_OUT, QD_H, QG_OUT, VM_OUT
from gridfm_graphkit.models.utils import PhysicsDecoderPF

# bus 0: REF, bus 1: PV, bus 2: PQ
MASKS = {
    "REF": torch.tensor([True, False, False]),
    "PV": torch.tensor([False, True, False]),
    "PQ": torch.tensor([False, False, True]),
}


def _decode(P_in, Q_in, Pd, Qd):
    bus_data_orig = torch.zeros(3, max(GS, BS, PD_H, QD_H) + 1)
    bus_data_orig[:, PD_H] = Pd
    bus_data_orig[:, QD_H] = Qd
    bus_data_pred = torch.zeros(3, 2)
    bus_data_pred[:, VM_OUT] = 1.0
    agg_bus = torch.tensor([0.0, 0.7, 0.0])  # the PV bus's predicted Pg
    return PhysicsDecoderPF()(P_in, Q_in, bus_data_pred, bus_data_orig, agg_bus, MASKS)


def test_a_pq_bus_has_no_generation_whatever_its_injection():
    out = _decode(
        P_in=torch.tensor(
            [0.5, 0.2, 0.3],
        ),  # the PQ bus injects power, as if it generated
        Q_in=torch.tensor([0.1, 0.4, 0.2]),
        Pd=torch.tensor([0.0, 0.5, 0.1]),
        Qd=torch.tensor([0.0, 0.1, 0.05]),
    )
    Pg, Qg = out[:, PG_OUT], out[:, QG_OUT]
    assert Pg[2] == 0 and Qg[2] == 0
    assert torch.isclose(Pg[0], torch.tensor(0.5))  # REF: P_in + Pd
    assert torch.isclose(Pg[1], torch.tensor(0.7))  # PV: the prediction
    assert torch.isclose(Qg[1], torch.tensor(0.5))  # PV: Q_in + Qd
