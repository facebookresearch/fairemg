# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
from typing import Dict

from transformers.trainer_utils import get_last_checkpoint

from fairemg.data.sharded_dataset.sharded_dataset import ShardedMappedDataset
from fairemg.hf.config.training_args import HFTrainingArguments
from fairemg.hf.trainer.base_hf_trainer import Trainer

logger = logging.getLogger(__name__)


def run_train_loop(
    training_args: HFTrainingArguments,
    trainer: Trainer,
    train_dataset: ShardedMappedDataset,
) -> None:
    # Training
    if training_args.do_train:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        train_result = trainer.train(
            resume_from_checkpoint=last_checkpoint if last_checkpoint else False
        )
        trainer.save_model()

        metrics = train_result.metrics
        metrics["train_samples"] = len(train_dataset)

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()


def run_eval_loop(
    training_args: HFTrainingArguments,
    trainer: Trainer,
    train_dataset: ShardedMappedDataset,
    eval_datasets: Dict[str, ShardedMappedDataset],
) -> None:
    # Evaluation
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        for mode, dataset_to_use in eval_datasets.items():
            split = f"eval_{mode}"
            logger.info(f"*** Evaluate for {split} ***")
            dataset_to_use = eval_datasets[mode]
            metrics = trainer.evaluate(
                eval_dataset=dataset_to_use,  # type: ignore [arg-type]
                metric_key_prefix=split,
            )
            trainer.log_metrics(split, metrics)
            trainer.save_metrics("split", metrics)
        logger.info("*** Evaluate for train ***")
        split = "train"
        metrics = trainer.evaluate(
            eval_dataset=train_dataset,  # type: ignore [arg-type]
            metric_key_prefix=split,
        )

        trainer.log_metrics(split, metrics)
        trainer.save_metrics("split", metrics)


def log_train_and_eval_metrics(
    trainer: Trainer,
    eval_modes: list[str],
    eval_metrics: list[str],
) -> None:
    keys_to_track = ["train_loss"]
    for mode in eval_modes:
        for metric in eval_metrics:
            keys_to_track.append(f"eval_{mode}_{metric}")
    for key in keys_to_track:
        print(
            f"{key} max: {max(x[key] for x in trainer.state.log_history if key in x)}"
        )
        print(
            f"{key} min: {min(x[key] for x in trainer.state.log_history if key in x)}"
        )
