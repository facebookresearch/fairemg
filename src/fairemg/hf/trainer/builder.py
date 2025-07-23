# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from typing import Callable

from torch import nn
from transformers.modeling_utils import PreTrainedModel
from transformers.trainer_utils import EvalPrediction
from transformers.training_args import TrainingArguments

from fairemg.config.compiler import CompilerConfig
from fairemg.config.profiler import ProfilerConfig
from fairemg.config.seed import SeedConfig
from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset
from fairemg.hf.callback.logger import FileLoggerCallback
from fairemg.hf.trainer.base_hf_trainer import Trainer  # type: ignore
from fairemg.hf.trainer.profiler_trainer import ProfilerTrainer  # type: ignore


def build_trainer(
    model: PreTrainedModel | nn.Module,
    args: TrainingArguments,
    train_dataset: ShardedMappedDataset,
    eval_dataset: ShardedMappedDataset | dict[str, ShardedMappedDataset] | None,
    compute_metrics: Callable[[EvalPrediction], dict],
    seed_config: SeedConfig,
    profiler_config: ProfilerConfig,
    compiler_config: CompilerConfig,
    log_file: str,
) -> Trainer:
    if profiler_config.should_use:
        trainer_cls = ProfilerTrainer
    else:
        trainer_cls = Trainer  # type: ignore[assignment]

    return trainer_cls(
        seed_config=seed_config,
        model=model,
        args=args,
        train_dataset=train_dataset,  # type: ignore [arg-type]
        # Somehow, this complex type is not compatible with HF's more generic typing so ignoring:
        # Argument "eval_dataset" to "Trainer" has incompatible type "ShardedMappedDataset | dict[str, ShardedMappedDataset] | None";
        # expected "Dataset[Any] | dict[str, Dataset[Any]] | None"
        eval_dataset=eval_dataset,  # type: ignore [arg-type]
        compute_metrics=compute_metrics,
        callbacks=[FileLoggerCallback(log_file=log_file)],
        profiler_config=profiler_config,
        compiler_config=compiler_config,
    )
