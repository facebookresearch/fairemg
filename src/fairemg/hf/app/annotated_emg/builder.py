# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fairemg.config.dataset.qwerty import QwertyDatasetConfig
from fairemg.config.model.base import ModelConfig
from fairemg.config.model.distill import DistillConfig
from fairemg.data.qwerty.dataset import default_charset as qwerty_charset
from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset
from fairemg.experiment_utils.experiment import Experiment
from fairemg.hf.app.annotated_emg.config import (
    prepare_configs_using_checkpointed_config,
)
from fairemg.hf.config.main import HFConfig
from fairemg.hf.data.builder import build_dataset
from fairemg.hf.model.constants import DISTILLATION_MODEL_MAP, MODEL_MAP
from fairemg.metrics.computer import QwertyEvalMetricComputer

logger = logging.getLogger(__name__)


def build_components(
    config: HFConfig,
) -> tuple[
    torch.nn.Module,
    dict[str, ShardedMappedDataset | dict[str, ShardedMappedDataset]],
    list[str],
    Any,
]:

    # Build model
    model = build_model(config=config)

    # Make dataset components
    dataset_cfg = config.train_dataset
    if isinstance(dataset_cfg, QwertyDatasetConfig):
        (
            dataset,
            eval_metrics,
            eval_metric_computer,
        ) = build_qwerty_components(config)
    else:
        raise ValueError(f"Dataset config not found: {type(dataset_cfg)}")

    return model, dataset, eval_metrics, eval_metric_computer


def build_model(
    config: HFConfig,
) -> torch.nn.Module:
    model_cfg = config.model
    if isinstance(model_cfg, ModelConfig):
        model_class = MODEL_MAP[type(model_cfg)]
    elif isinstance(model_cfg, DistillConfig):
        model_class = DISTILLATION_MODEL_MAP[type(model_cfg)]
    model = model_class.build(model_cfg)
    return model


def build_qwerty_components(
    config: HFConfig,
) -> tuple[
    dict[str, ShardedMappedDataset | dict[str, ShardedMappedDataset]],
    list[str],
    Any,
]:
    dataset = build_dataset(config=config, tokenizer=None)
    assert isinstance(config.train_dataset, QwertyDatasetConfig)
    tokenizer = qwerty_charset()

    eval_metrics = ["loss", "cer"]

    eval_metric_computer = QwertyEvalMetricComputer.build(
        tokenizer=tokenizer,
        torch_device=(
            torch.device("cpu")
            if config.training.no_cuda or not torch.cuda.is_available()
            else torch.device(config.training.local_rank)
        ),
        output_dir=Path(config.logger.output_dir),
        dump_eval_pred_batches=config.trainer.dump_eval_pred_batches,
    )

    return dataset, eval_metrics, eval_metric_computer


def load_components_using_checkpointed_config(
    checkpointed_config,
    log_dir: Path,
    checkpoint_index: int | None,
) -> tuple[
    torch.nn.Module,
    dict[str, ShardedMappedDataset | dict[str, ShardedMappedDataset]],
    list[str],
    Any,
]:
    _input_config, config = prepare_configs_using_checkpointed_config(
        checkpointed_config=checkpointed_config
    )

    (
        model,
        dataset,
        eval_metrics,
        eval_metric_computer,
    ) = build_components(config=config)

    log_dir = (
        log_dir
        or Path(Experiment.get_log_file_from_cfg(cfg=checkpointed_config)).parent
    )

    model = _load_weights_into_model(
        log_dir=log_dir, model=model, checkpoint_index=checkpoint_index
    )
    return model, dataset, eval_metrics, eval_metric_computer


def load_components_using_log_dir(
    log_dir: Path,
    checkpoint_index: int | None,
) -> tuple[
    torch.nn.Module,
    dict[str, ShardedMappedDataset | dict[str, ShardedMappedDataset]],
    list[str],
    Any,
]:
    exp = Experiment.from_log_dir(log_dir=log_dir)
    assert exp is not None

    # exp.cfg.trainer.should_use_tf32 = False

    return load_components_using_checkpointed_config(
        checkpointed_config=exp.cfg, log_dir=log_dir, checkpoint_index=checkpoint_index
    )


def _get_weights_path(log_dir: Path, checkpoint_index: int | None) -> Path:
    if checkpoint_index:
        weights_path = log_dir / f"checkpoint-{checkpoint_index}" / "pytorch_model.bin"
    else:
        weights_path = log_dir / "pytorch_model.bin"

    return weights_path


def _load_weights_into_model(
    log_dir: Path, model: torch.nn.Module, checkpoint_index: int | None
) -> nn.Module:
    weights_path = _get_weights_path(log_dir=log_dir, checkpoint_index=checkpoint_index)

    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)

    return model
