# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from functools import partial
from typing import Any, Callable

import torch
import torch.nn as nn

from fairemg.config.model.distill import DistillConfig
from fairemg.hf.model.base import Trainable
from fairemg.hf.model.utils import ModelOutput


def cross_entropy_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    reduction: str = "sum",
) -> torch.Tensor:
    """Computes cross-entropy loss between student and teacher logits with temperature scaling."""
    if temperature <= 0:
        raise ValueError("Temperature must be greater than 0 for cross-entropy loss.")

    # Apply temperature scaling
    student_logits_scaled = student_logits / temperature
    teacher_logits_scaled = teacher_logits / temperature

    # Compute softmax probabilities
    student_probs = nn.functional.softmax(student_logits_scaled, dim=-1)
    teacher_probs = nn.functional.softmax(teacher_logits_scaled, dim=-1)

    # Compute the loss
    pt_wise_loss = nn.functional.kl_div(
        input=student_probs.log(), target=teacher_probs, reduction="none"
    ) * (temperature**2)

    # Aggregate the loss across the batch and time dimensions
    assert (
        pt_wise_loss.ndim == 4
    )  # Ensure the loss is computed over the correct dimensions
    loss = pt_wise_loss.mean(dim=[1, 2])

    # Reduction parameter handles the aggregation of the loss over the stacked dimension
    if reduction == "sum":
        return loss.sum()
    elif reduction == "mean":
        return loss.mean()
    elif reduction == "none":
        return loss
    else:
        raise ValueError(
            f"Invalid reduction mode: {reduction}. Choose from 'sum', 'mean', or 'none'."
        )


class DistillLoss(torch.nn.Module):
    """Feature level distillation loss (L2 or L1 penalties)

    Attributes:
        penalty (str): norm to use for loss computation (either 'l1' or 'l2'). Defaults to 'l2'.
    """

    def __init__(
        self,
        penalty: str = "l2",
        temperature: float | None = None,  # Used for cross-entropy loss
    ):

        super().__init__()

        if penalty == "l2":  # Initilize loss
            self._loss = nn.functional.mse_loss
        elif penalty == "l1":
            self._loss = nn.functional.l1_loss
        elif penalty == "cross-entropy":
            assert (
                temperature is not None
            ), "Temperature must be set for cross-entropy loss"
            self.T = temperature
            self._loss = partial(cross_entropy_loss, temperature=temperature)
        else:
            raise ValueError(f'invalid penality {penalty} (should be "l1" or "l2")')

    def forward(
        self,
        teacher_hidden_outputs: list[torch.Tensor],
        student_hidden_outputs: list[torch.Tensor],
    ) -> torch.Tensor:
        """Computes loss over multiple distillation layers

        Args:
            teacher_hidden_outputs (list[torch.Tensor]): list of hidden outputs from teacher layers
            student_hidden_outputs (list[torch.Tensor]): list of hidden outputs from student layers.
                Should correspond with teacher outputs (e.g. teacher_hidden_outputs[0] is the target for student_hidden_outputs[0])
        """
        return self._loss(
            torch.stack(teacher_hidden_outputs, dim=0),
            torch.stack(student_hidden_outputs, dim=0),
            reduction="sum",
        )


class ModelDistiller(Trainable):
    """Main distillation class. Abstracts distillation to look like a single model to trainer."""

    def __init__(self, config: DistillConfig):
        super().__init__(config=config)

        assert isinstance(self.fairemg_config, DistillConfig)
        self.fairemg_config: DistillConfig
        self.inference_min_past_context = self.fairemg_config.inference_min_past_context

        # Build student and teacher models
        self.teacher, self.student = self.build_models()

        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False

        self.teacher_feature_distill_layers = (
            self.fairemg_config.teacher_feature_distill_layers
        )
        self.student_feature_distill_layers = (
            self.fairemg_config.student_feature_distill_layers
        )

        if self.fairemg_config.should_distill_features:
            self.feature_distill_weight = (
                self.fairemg_config.feature_distill_loss_weight
            )
            self._register_hidden_layer_hooks()
            self._build_regressor()

            # Build loss function
            self.feature_distill_objective = DistillLoss(
                self.fairemg_config.distill_penalty,
                temperature=self.fairemg_config.distill_penalty_temperature,
            )

        if self.fairemg_config.should_distill_logits:
            self.logit_distill_weight = self.fairemg_config.logit_distill_loss_weight
            # Build loss function
            self.logit_distill_objective = DistillLoss(
                self.fairemg_config.distill_penalty,
                temperature=self.fairemg_config.distill_penalty_temperature,
            )

    @classmethod
    def build(cls, config: DistillConfig) -> "ModelDistiller":
        model = cls(config=config)
        return model

    def _build_regressor(self):
        """Constructs linear regressors to match embedding dimension between teacher and student if needed"""

        _regressors = []
        for _ in range(len(self.teacher_feature_distill_layers)):
            if self.fairemg_config.omit_regressors:
                _regressors.append(nn.Identity())
            else:
                _regressors.append(
                    nn.Linear(
                        self.fairemg_config.student_model.encoder.feat_projection_dim,
                        self.fairemg_config.teacher_model.encoder.feat_projection_dim,
                        bias=False,
                    )
                )

        self.regressors = nn.ModuleList(_regressors)  # Wrap in ModuleList class

    def _register_hidden_layer_hooks(self):
        """Assigns hooks to desired layes to extract hidden outputs from teacher and student models.
        Outputs are stored in dicts that must be reset prior to each forward call"""

        # Initlize dicts to hold outputs
        self.student_hidden_outputs = {}
        self.teacher_hidden_outputs = {}

        def get_hook(name: str, output_dict: dict) -> Callable[[Any, Any, Any], None]:
            def _hook(module, input, output):
                assert len(output) == 1  # Output should be singleton tuple
                output_dict[name] = output[0]

            return _hook

        # Register hook for teacher models
        for name, layer in self.teacher.named_modules():
            if name in self.teacher_feature_distill_layers:
                layer.register_forward_hook(get_hook(name, self.teacher_hidden_outputs))

        # Register hook for student models
        for name, layer in self.student.named_modules():
            if name in self.student_feature_distill_layers:
                layer.register_forward_hook(get_hook(name, self.student_hidden_outputs))

    def forward_student(
        self,
        **kwargs,  # This is a task agnostic forward function -- kwargs are passed to student and teacher models
    ) -> ModelOutput:

        # Reset dicts for holding hidden layer outputs
        if self.fairemg_config.should_distill_features:
            self.student_hidden_outputs.clear()

        student_outputs = self.student(**kwargs)

        return student_outputs

    def forward(
        self,
        **kwargs,  # This is a task agnostic forward function -- kwargs are passed to student and teacher models
    ) -> ModelOutput:

        # Reset dicts for holding hidden layer outputs
        if self.fairemg_config.should_distill_features:
            self.student_hidden_outputs.clear()
            self.teacher_hidden_outputs.clear()

        if not self.training:  # Eval only, don't need teacher
            return self.forward_student(**kwargs)

        # Call teacher to get hidden states
        with torch.inference_mode():
            self.teacher.eval()  # always use eval mode for teacher - no dropout, no masking
            teacher_output = self.teacher(**kwargs)

        # Call student to get hidden states + prediction loss
        student_output = self.student(**kwargs)

        # Compute distillation loss
        losses = student_output.loss
        if self.fairemg_config.should_distill_features:

            # Apply regressors to student outputs
            student_hidden_outputs_proj = [
                reg(self.student_hidden_outputs[layer_name])
                for layer_name, reg in zip(
                    self.student_feature_distill_layers, self.regressors
                )
            ]

            # Reformat teacher outputs to list
            teacher_hidden_outputs = [
                self.teacher_hidden_outputs[name]
                for name in self.teacher_feature_distill_layers
            ]
            feature_distill_loss = self.feature_distill_objective(
                teacher_hidden_outputs, student_hidden_outputs_proj
            )
            losses["feature_distillation"] = (
                self.feature_distill_weight * feature_distill_loss
            )
        if self.fairemg_config.should_distill_logits:
            logit_distill_loss = self.logit_distill_objective(
                [student_output.logits], [teacher_output.logits]
            )
            losses["logit_distillation"] = (
                self.logit_distill_weight * logit_distill_loss
            )

        return ModelOutput(
            loss=losses,
            logits=student_output.logits,
        )

    def build_models(self):
        # Avoid circular imports
        from fairemg.hf.model.constants import MODEL_MAP

        teacher_class = MODEL_MAP[type(self.fairemg_config.teacher_model)]
        student_class = MODEL_MAP[type(self.fairemg_config.student_model)]
        return teacher_class.build(
            self.fairemg_config.teacher_model
        ), student_class.build(self.fairemg_config.student_model)

    def decode_logits_greedy(
        self,
        logits: torch.Tensor,  # (batch_size, T_hidden, num_classes)
    ):
        return self.student.decode_logits_greedy(logits)
