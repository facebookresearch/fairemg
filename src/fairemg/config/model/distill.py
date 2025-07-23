# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass, field

from omegaconf import II, MISSING

from fairemg.config.model.base import ModelConfig, TrainableConfig


@dataclass
class DistillConfig(TrainableConfig):
    name: str = "distillation"

    student_model: ModelConfig = MISSING
    teacher_model: ModelConfig = MISSING

    distill_penalty: str = field(
        default="l2",
        metadata={
            "help": "The loss function to use for feature distillation (l1 or l2)."
        },
    )
    distill_penalty_temperature: float | None = field(
        default=None,
        metadata={
            "help": "Temperature for distillation loss, used for cross-entropy distillation, None otherwise."
        },
    )

    should_distill_features: bool = field(
        default=False,
        metadata={
            "help": "Whether to do feature-level distillation, in which case `teacher_feature_distill_layers` and `student_feature_distill_layers` representations will be pushed together with the `distill_penalty` distance."
        },
    )
    teacher_feature_distill_layers: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "Teacher layers to use for distillation."},
    )

    student_feature_distill_layers: list[str] = field(
        default_factory=lambda: [],
        metadata={"help": "Student layers to use for distillation"},
    )

    omit_regressors: bool = field(
        default=False,
        metadata={
            "help": "By default regressors are used to match the feature dimension of the teacher and the student model. If this is set to true, the regressors are not used, this implies that the teacher and the student need to have the same representation size."
        },
    )

    feature_distill_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for distillation loss term."},
    )

    should_distill_logits: bool = field(
        default=True,
        metadata={"help": "Whether to do logit-level distillation, in which case"},
    )
    logit_distill_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for distillation loss term."},
    )

    inference_min_past_context: int = field(
        default=II("inference_min_past_context:${eval_datasets}"),
        metadata={
            "help": "Minimum number of frames of past context to make model predictions for eval. "
            "Predictions for timestamps with less than this amount of past context will be suppressed."
        },
    )

    decoder_type: str = "greedy"

    def validate(self):
        super().validate()

        assert self.distill_penalty in ["l1", "l2", "cross-entropy"]

        teacher_model_dim = self.teacher_model.encoder.feat_projection_dim
        student_model_dim = self.student_model.encoder.feat_projection_dim
        if self.omit_regressors:
            assert (
                teacher_model_dim == student_model_dim
            ), "When omitting regressors, teacher and student model dimensions must match."
