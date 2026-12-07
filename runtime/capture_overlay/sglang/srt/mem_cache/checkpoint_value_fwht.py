"""FP32 normalized Sylvester FWHT along the checkpoint Value dimension."""
from __future__ import annotations

import torch


def value_fwht(state: torch.Tensor) -> torch.Tensor:
    if state.shape[-2] != 128:
        raise ValueError("Value FWHT requires exactly 128 rows")
    values = state.float().contiguous()
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pairs = values.reshape(*values.shape[:-2], 128 // (2 * stride), 2,
                               stride, values.shape[-1])
        a, b = pairs.unbind(dim=-3)
        values = torch.stack((a + b, a - b), dim=-3).reshape_as(values)
    return values * (128 ** -0.5)
