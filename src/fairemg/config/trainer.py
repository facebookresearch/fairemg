# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import II

from fairemg.config.base import BaseConfig
from fairemg.config.utils import list_field


@dataclass
class TrainerConfig(BaseConfig):
    """
    All these fields are taken from TrainingArguments in the `transformers` library
    unless otherwise noted.
    """

    gradient_accumulation_steps: int = field(
        default=1,
        metadata={
            "help": """Number of updates steps to accumulate the gradients
            for, before performing a backward/update pass. When using
            gradient accumulation, one step is counted as one step with
            backward pass. Therefore, logging, evaluation, save will be
            conducted every gradient_accumulation_steps * xxx_step training
            examples."""
        },
    )

    num_train_epochs: float = field(
        default=-1.0,
        metadata={"help": "Number of epochs to train for (supports partial epochs)."},
    )
    max_steps: int = field(
        default=-1,
        metadata={
            "help": """If set to a positive number, the total number of
            training steps to perform. Overrides `num_train_epochs`."""
        },
    )

    evaluation_strategy: str = field(
        default="steps",
        metadata={
            "help": """One of
            - `no`: no evaluation
            - `steps`: evaluation every `eval_steps` steps
            - `epoch`: evaluation at the end of each epoch
            """
        },
    )
    eval_steps: int | float = field(
        default=10_000,
        metadata={
            "help": """Number of update steps between two evaluations.
            Should be an integer or a float in range [0,1). If smaller
            than 1, will be interpreted as ratio of total training steps."""
        },
    )

    save_strategy: str = field(
        default="steps",
        metadata={
            "help": """One of
            - `no`: no saving
            - `steps`: save every `save_steps` steps
            - `epoch`: save at the end of each epoch
            """
        },
    )
    save_steps: int | float = field(
        default=-1,
        metadata={
            "help": """Number of updates steps before two checkpoint saves.
            Should be an integer or a float in range [0,1). If smaller
            than 1, will be interpreted as ratio of total training steps."""
        },
    )
    save_total_limit: int | None = field(
        default=None,
        metadata={
            "help": "Number of checkpoints to save (older checkpoints will be deleted)."
        },
    )

    load_best_model_at_end: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether or not to load the best model found during training at the end of training. When this option"
                " is enabled, the best checkpoint will always be saved. See `save_total_limit` for more."
            )
        },
    )
    metric_for_best_model: str | None = field(
        default="user_different_loss",
        metadata={"help": "The metric to use to compare two different models."},
    )
    greater_is_better: bool = field(
        default=False,
        metadata={
            "help": "Whether the `metric_for_best_model` should be maximized or not."
        },
    )

    should_use_bf16: bool = field(
        default=II("should_use_bf16:"),
        metadata={
            "help": """Whether to use bf16 16-bit (mixed) precision training.
            We use bf16 wherever the device supports it.

            Renamed from `bf16` field in TrainingArguments."""
        },
    )
    should_use_tf32: bool = field(
        default=II("should_use_tf32:"),
        metadata={
            "help": """Whether to use tf32 for training.
            We use tf32 wherever the device supports it.

            Renamed from `tf32` field in TrainingArguments."""
        },
    )

    should_use_fsdp: bool = field(
        default=False,
        metadata={
            "help": """Whether to use fsdp for training.

            For now, we have hardcoded the FSDP config in src/fairemg/hf/config/training_args.py"""
        },
    )
    ddp_find_unused_parameters: bool = field(
        default=False,
        metadata={
            "help": "Whether or not to use find unused parameters when using DDP."
        },
    )

    label_names: list[str] = list_field(
        default=[],
        metadata={
            "help": """Label names (e.g. `tokens` for qwerty).

            Needed to help the HF trainer identify labels that don't have 'label' in the field name."""
        },
    )

    dump_eval_pred_batches: int = field(
        default=1,
        metadata={
            "help": """Number of decoded prediction/label example batches to dump per worker during evaluation

            This is a parameter we introduce -- it is not part of the transformers package."""
        },
    )

    metrics_null_prob_thresholds: list[float] = list_field(
        default=[],
        metadata={
            "help": """Threshold values for null probability calculation in our EMG2MD metrics."""
        },
    )

    def validate(self) -> None:
        assert (
            self.num_train_epochs > 0 or self.max_steps > 0
        ), "num_train_epochs or max_steps must be specified"
