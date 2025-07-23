# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
from dataclasses import dataclass, field

from omegaconf import II, MISSING, OmegaConf

from fairemg.config.base import BaseConfig
from fairemg.config.compiler import CompilerConfig
from fairemg.config.dataloader import DataloaderConfig
from fairemg.config.dataset.base import DatasetConfig
from fairemg.config.logger import LoggerConfig
from fairemg.config.model.base import ModelConfig
from fairemg.config.optimizer import OptimizerConfig
from fairemg.config.profiler import ProfilerConfig
from fairemg.config.seed import SeedConfig
from fairemg.config.setup import SetupConfig
from fairemg.config.torchrun import TorchrunConfig
from fairemg.config.trainer import TrainerConfig
from fairemg.hf.config.training_args import HFTrainingArguments
from fairemg.hf.config.training_args import build as build_HFTrainingArguments
from fairemg.utils.dist import is_main_process


@dataclass
class HFConfig:
    """
    Training config containing Hugging Face artifacts.
    In our training pipelines, Config will be converted
    to a HFConfig which will be consumed by the pipeline
    that interacts with Hugging Face.
    """

    model: ModelConfig
    train_dataset: DatasetConfig
    eval_datasets: dict[str, DatasetConfig]
    dataloader: DataloaderConfig
    logger: LoggerConfig
    profiler: ProfilerConfig
    optimizer: OptimizerConfig
    trainer: TrainerConfig
    setup: SetupConfig
    seed: SeedConfig
    training: HFTrainingArguments
    compiler: CompilerConfig

    @classmethod
    def build(
        cls,
        model: ModelConfig,
        train_dataset: DatasetConfig,
        eval_datasets: dict[str, DatasetConfig],
        dataloader: DataloaderConfig,
        logger: LoggerConfig,
        profiler: ProfilerConfig,
        optimizer: OptimizerConfig,
        trainer: TrainerConfig,
        setup: SetupConfig,
        seed: SeedConfig,
        compiler: CompilerConfig,
    ) -> "HFConfig":
        training: HFTrainingArguments | None
        training = build_HFTrainingArguments(
            logger=logger,
            dataloader=dataloader,
            trainer=trainer,
            optimizer=optimizer,
        )
        return cls(
            model=model,
            train_dataset=train_dataset,
            eval_datasets=eval_datasets,
            dataloader=dataloader,
            logger=logger,
            profiler=profiler,
            optimizer=optimizer,
            trainer=trainer,
            setup=setup,
            seed=seed,
            training=training,  # type: ignore[arg-type]
            compiler=compiler,
        )


@dataclass
class Config(BaseConfig):
    id: str = field(
        default=II("generate_id: "),
        metadata={"help": "Id to use for an experiment.", "exclude_from_hash": True},
    )
    model: ModelConfig = MISSING
    train_dataset: DatasetConfig = MISSING
    eval_datasets: dict[str, DatasetConfig] = field(default_factory=lambda: {})
    dataloader: DataloaderConfig = field(default_factory=DataloaderConfig)
    logger: LoggerConfig = field(default_factory=LoggerConfig)
    profiler: ProfilerConfig = field(default_factory=ProfilerConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    setup: SetupConfig = field(default_factory=SetupConfig)
    seed: SeedConfig = field(default_factory=SeedConfig)
    torchrun: TorchrunConfig = field(default_factory=TorchrunConfig)
    compiler: CompilerConfig = field(default_factory=CompilerConfig)

    def to_HFConfig(self) -> HFConfig:
        return HFConfig.build(
            logger=self.logger,
            profiler=self.profiler,
            dataloader=self.dataloader,
            trainer=self.trainer,
            optimizer=self.optimizer,
            setup=self.setup,
            seed=self.seed,
            train_dataset=self.train_dataset,
            eval_datasets=self.eval_datasets,
            model=self.model,
            compiler=self.compiler,
        )

    def save(self) -> None:
        config_dict = OmegaConf.to_container(
            OmegaConf.structured(self),
            enum_to_str=True,
        )
        if is_main_process():
            with open(f"{self.logger.output_dir}/fairemg_config.json", "w") as file:
                json.dump(config_dict, file)
