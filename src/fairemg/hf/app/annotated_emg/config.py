# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, DictConfig, OmegaConf

from fairemg.config.dataset.base import DatasetConfig
from fairemg.config.dataset.qwerty import QwertyDatasetConfig
from fairemg.config.model.base import ModelConfig
from fairemg.config.model.ctc import CTCModelConfig
from fairemg.config.model.distill import DistillConfig
from fairemg.config.module.adapters.identity import IdentityAdapterConfig
from fairemg.config.module.adapters.mlp import MLPAdapterConfig
from fairemg.config.module.decoders.identity import IdentityDecoderConfig
from fairemg.config.module.decoders.linear import LinearDecoderConfig
from fairemg.config.module.decoders.pooled_mlp import PooledMLPDecoderConfig
from fairemg.config.module.encoders.cnn import CNNEncoderConfig
from fairemg.config.module.encoders.tds import TDSEncoderConfig
from fairemg.config.module.encoders.wav2vec2 import Wav2Vec2EncoderConfig
from fairemg.config.module.featurizers.conv import ConvFeaturizerConfig
from fairemg.config.module.featurizers.spectrogram import SpectrogramFeaturizerConfig
from fairemg.config.slurm import TorchrunSubmititConfig
from fairemg.experiment_utils.experiment import Experiment
from fairemg.hf.config.main import Config, HFConfig

logger = logging.getLogger(__name__)

# This is needed to allow Hydra to register/recognize different
# types DatasetConfig for eval_datasets
# (since this field in TrainConfig is a dict so can be variable sized)
SUPPORTED_EVAL_MODES = [
    "user_different",
    "session_different",
    "valid_user_different",
    "valid_user_stage_different",
    "test_user_different",
    "test_stage_different",
    "test_user_stage_different",
]
SUPPORTED_DEVICES = [
    "semgrd",
    "semgrd_two_hands",
]


@dataclass
class TrainConfig(Config):
    # Need to patch type from ModelConfig -> Any
    # otherwise Config will only retain ModelConfig fields
    # when parsed by OmegaConf (e.g. ClassificationModelConfig
    # will lose all fields added on top of ModelConfig).
    # Same for datasets.
    model: Any = MISSING
    train_dataset: Any = MISSING
    eval_datasets: dict[str, Any] = field(default_factory=lambda: {})


def register_components_to_config(slurm: bool = False):
    prefix = "training_script_args." if slurm else ""

    cs = ConfigStore.instance()

    cs.store(group=f"{prefix}model", name="distill", node=DistillConfig)
    for suffix in ["", ".student_model", ".teacher_model"]:
        cs.store(group=f"{prefix}model{suffix}", name="ctc", node=CTCModelConfig)
        for device in SUPPORTED_DEVICES:
            cs.store(
                group=f"{prefix}model{suffix}.featurizers.{device}",
                name="conv",
                node=ConvFeaturizerConfig,
            )
            cs.store(
                group=f"{prefix}model{suffix}.featurizers.{device}",
                name="spectrogram",
                node=SpectrogramFeaturizerConfig,
            )
        cs.store(
            group=f"{prefix}model{suffix}.encoder",
            name="wav2vec2",
            node=Wav2Vec2EncoderConfig,
        )
        cs.store(
            group=f"{prefix}model{suffix}.encoder",
            name="tds",
            node=TDSEncoderConfig,
        )
        cs.store(
            group=f"{prefix}model{suffix}.encoder", name="cnn", node=CNNEncoderConfig
        )
        cs.store(
            group=f"{prefix}model{suffix}.adapter",
            name="identity",
            node=IdentityAdapterConfig,
        )
        cs.store(
            group=f"{prefix}model{suffix}.adapter", name="mlp", node=MLPAdapterConfig
        )
        cs.store(
            group=f"{prefix}model{suffix}.decoder",
            name="identity",
            node=IdentityDecoderConfig,
        )
        cs.store(
            group=f"{prefix}model{suffix}.decoder",
            name="linear",
            node=LinearDecoderConfig,
        )
        cs.store(
            group=f"{prefix}model{suffix}.decoder",
            name="pooled_mlp",
            node=PooledMLPDecoderConfig,
        )
    cs.store(
        group=f"{prefix}train_dataset",
        name="qwerty",
        node=QwertyDatasetConfig,
    )

    for mode in SUPPORTED_EVAL_MODES:
        cs.store(
            group=f"{prefix}eval_datasets.{mode}",
            name="qwerty",
            node=QwertyDatasetConfig,
        )
    if slurm:
        cs.store(group="training_script_args", name="annotated_emg", node=TrainConfig)
        cs.store(name="config", node=TorchrunSubmititConfig)
    else:
        cs.store(name="config", node=TrainConfig)


def prepare_configs_using_hydra_config(
    hydra_config: DictConfig,
) -> tuple[Config, HFConfig]:
    input_config: Config = OmegaConf.to_object(hydra_config)  # type: ignore[assignment]
    assert isinstance(input_config, Config)
    if input_config.debug:
        input_config.configure_for_debug()
    input_config.validate()

    # We convert Config (used to specify inputs) to HFConfig to avoid
    # confusion as the pipeline will consume HF versions of artifacts
    # when applicable (e.g. training: HFTrainingArguments)
    config: HFConfig = input_config.to_HFConfig()

    return input_config, config


def prepare_configs_using_checkpointed_config(
    checkpointed_config: DictConfig,
) -> tuple[Config, HFConfig]:
    """This function is used for loading a checkpointed config. Currently,
    we use it for the offline computation of metrics.
    """

    schema = OmegaConf.structured(
        TrainConfig(model=ModelConfig(), train_dataset=DatasetConfig())
    )
    input_config: TrainConfig = OmegaConf.to_object(OmegaConf.merge(schema, checkpointed_config))  # type: ignore[assignment]

    # we do not need to check if debug mode is enabled here since this is
    # a checkpointed config. So if the debug mode was enabled, the checkpointed
    # config would have been created in debug mode. For the same reasons, we
    # also don't need to validate the config.
    config = input_config.to_HFConfig()
    return input_config, config


def load_checkpointed_config(log_dir: Path) -> DictConfig:
    """Loads the checkpointed config and returns it as a DictConfig.
    This function is used for loading a checkpointed config. Currently,
    we use it for the offline computation of metrics.
    """
    config = OmegaConf.create(Experiment.load_config_from_dir(log_dir=log_dir))
    assert config is not None
    return config
