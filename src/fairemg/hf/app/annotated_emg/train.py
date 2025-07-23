# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
import random
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset
from fairemg.hf.app.annotated_emg.builder import build_components
from fairemg.hf.app.annotated_emg.common import (
    log_train_and_eval_metrics,
    run_eval_loop,
    run_train_loop,
)
from fairemg.hf.app.annotated_emg.config import (
    prepare_configs_using_hydra_config,
    register_components_to_config,
)
from fairemg.hf.app.utils import setup_env_vars, setup_logging
from fairemg.hf.config.main import Config, HFConfig
from fairemg.hf.config.training_args import HFTrainingArguments
from fairemg.hf.trainer.base_hf_trainer import Trainer
from fairemg.hf.trainer.builder import build_trainer
from fairemg.oc_extras.resolvers import register_new_resolvers

setup_env_vars()

logger = logging.getLogger(__name__)
register_new_resolvers()
register_components_to_config()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@hydra.main(version_base=None, config_name="config")
def main(_input_config: DictConfig) -> None:
    # 1. get configs

    input_config: Config
    config: HFConfig
    input_config, config = prepare_configs_using_hydra_config(
        hydra_config=_input_config
    )

    output_dir = Path(input_config.logger.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    input_config.save()

    # 2. setup logger
    training_args = config.training
    setup_logging(training_args=training_args, debug=input_config.debug)

    # 3. set seed
    set_seed(config.seed.common)

    # 4. create artifacts
    (
        model,
        dataset,
        eval_metrics,
        eval_metric_computer,
    ) = build_components(config=config)

    assert isinstance(dataset["train"], ShardedMappedDataset)
    assert isinstance(dataset["eval"], dict)

    # 6. build trainer
    trainer = build_trainer(
        seed_config=config.seed,
        model=model,
        args=training_args,
        compute_metrics=lambda x: {},
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"] if training_args.do_eval else None,
        profiler_config=input_config.profiler,
        log_file=f"{training_args.output_dir}/log.jsonl",
        compiler_config=input_config.compiler,
    )
    trainer.eval_metric_computer = eval_metric_computer  # type: ignore [attr-defined]

    # 7. train and evaluate
    run_train_eval_loop(
        training_args, trainer, dataset["train"], dataset["eval"], eval_metrics
    )


def run_train_eval_loop(
    training_args: HFTrainingArguments,
    trainer: Trainer,
    train_dataset: ShardedMappedDataset,
    eval_datasets: dict[str, ShardedMappedDataset],
    eval_metrics: list[str],
) -> None:
    # Training
    run_train_loop(
        training_args=training_args, trainer=trainer, train_dataset=train_dataset
    )

    # Evaluation
    run_eval_loop(
        training_args=training_args,
        trainer=trainer,
        train_dataset=train_dataset,
        eval_datasets=eval_datasets,
    )

    log_train_and_eval_metrics(
        trainer=trainer,
        eval_modes=list(eval_datasets.keys()),
        eval_metrics=eval_metrics,
    )


if __name__ == "__main__":
    main()
