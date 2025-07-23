# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from fairemg.config.base import BaseConfig


# Note: AdamW is default optimizer used by HF
@dataclass
class OptimizerConfig(BaseConfig):
    learning_rate: float = field(
        default=3e-4,
        metadata={
            "help": """The initial learning rate for the optimizer.

            For more details, refer the training_args.py in `transformers`
            package."""
        },
    )
    weight_decay: float = field(
        default=0.05,
        metadata={
            "help": """Weight decay for AdamW optimizer.

            For more details, refer the training_args.py in `transformers`
            package."""
        },
    )

    learning_rate_scheduler: str = field(
        default="cosine",
        metadata={
            "help": """The learning rate scheduler type.

            For more details, refer the training_args.py in `transformers`
            package."""
        },
    )
    warmup_ratio: float = field(
        default=0.05,
        metadata={
            "help": """Warmup ratio in terms of total training steps/epochs.

            For more details, refer the training_args.py in `transformers`
            package."""
        },
    )
    warmup_steps: int = field(
        default=0,
        metadata={
            "help": """Number of steps used for a linear warmup from 0 to
            learning_rate. Overrides `warmup_ratio`.

            For more details, refer the training_args.py in `transformers`
            package."""
        },
    )

    max_grad_norm: float = field(
        default=0.1,
        metadata={
            "help": """Max gradient norm for gradient clipping.

            For more details, refer the training_args.py in `transformers`
            package."""
        },
    )
