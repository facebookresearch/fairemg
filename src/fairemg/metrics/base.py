# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
from typing import Any

import torch


class Metric:
    def __init__(self):
        self.tensors_to_track: dict[str, Any] = {}  # type: ignore[annotation-unchecked]
        # error: note: By default the bodies of untyped functions are not checked, consider using --check-untyped-defs
        self.reset()

    def reset(self):
        self.tensors_to_track = self._init_tensors_to_track()

    def _init_tensors_to_track(self) -> dict[str, Any]:
        raise NotImplementedError()

    def map_values_to_tensor(self) -> torch.Tensor:
        return torch.cat([v.view(-1) for v in self.tensors_to_track.values()])

    def set_values_from_tensor(self, tensor: torch.Tensor):
        start = 0
        for key, value in self.tensors_to_track.items():
            length = value.numel()
            self.tensors_to_track[key] = tensor[start : start + length]
            start += length

    def compute(self):
        raise NotImplementedError()

    def __repr__(self) -> str:
        return json.dumps(
            {key: value.tolist() for key, value in self.tensors_to_track.items()},
            indent=4,
        )

    def update(self, *args, **kwargs):
        NotImplementedError()
