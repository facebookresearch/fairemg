# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from fairemg.config.model.base import ModelConfig
from fairemg.config.model.ctc import CTCModelConfig
from fairemg.config.model.distill import DistillConfig
from fairemg.hf.model.base import Model
from fairemg.hf.model.ctc import CTCModel
from fairemg.hf.model.distiller import ModelDistiller

MODEL_MAP: dict[type[ModelConfig], type[Model]] = {
    CTCModelConfig: CTCModel,
}

DISTILLATION_MODEL_MAP: dict[type[DistillConfig], type[ModelDistiller]] = {
    DistillConfig: ModelDistiller,
}
