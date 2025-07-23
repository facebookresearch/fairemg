# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass

from omegaconf import MISSING

from fairemg.config.model.base import ModelConfig


@dataclass
class CTCModelConfig(ModelConfig):
    name: str = "ctc"
    num_classes: int = MISSING
    tokenizer: str = MISSING
    blank_token_id: int = MISSING
    loss_reduction: str = "mean"
    zero_infinity: bool = True
    num_tokens_to_emit: int = MISSING

    def validate(self) -> None:
        assert self.tokenizer in ("char", "sentencepiece")
