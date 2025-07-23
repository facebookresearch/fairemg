# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
import os
import sys

import transformers
from transformers.trainer_utils import is_main_process
from transformers.utils import check_min_version
from transformers.utils.versions import require_version

from fairemg.hf.config.training_args import HFTrainingArguments

logger = logging.getLogger(__name__)


def setup_env_vars():
    # enable full trace for hydra and omegaconf
    for key in ["HYDRA_FULL_ERROR", "OC_CAUSE"]:
        os.environ[key] = "1"

    # enable unbuffered writes
    os.environ["PYTHONUNBUFFERED"] = "1"

    enable_offline_mode_for_hf()


def enable_offline_mode_for_hf():
    for key in ["HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"]:
        os.environ[key] = "1"


def validate_versions():
    # check version for HF Transformers
    check_min_version("4.31.0")

    # check version for datasets library
    require_version(
        "datasets>=1.18.0",
    )


def setup_logging(training_args: HFTrainingArguments, debug: bool = False):

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.setLevel(
        logging.INFO if is_main_process(training_args.local_rank) else logging.WARN
    )

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu} "
        f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
    )
    # Set the verbosity to info of the Transformers logger (on main process only):
    if is_main_process(training_args.local_rank):
        transformers.utils.logging.set_verbosity_info()
    logger.info("Training/evaluation parameters %s", training_args)
