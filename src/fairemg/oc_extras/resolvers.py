# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import omegaconf

from fairemg.oc_extras.utils import utils


def register_one_new_resolver(key, val) -> None:
    if not omegaconf.OmegaConf._get_resolver(key):
        omegaconf.OmegaConf.register_new_resolver(key, val)


def register_new_resolvers() -> None:
    register_one_new_resolver("git_commit_id", utils.get_current_commit_id)
    register_one_new_resolver(
        "git_has_uncommitted_changes", utils.has_uncommitted_changes
    )
    register_one_new_resolver("date", utils.get_current_time)

    register_one_new_resolver("slurm_id", utils.get_slurm_id)
    register_one_new_resolver("generate_id", utils.generate_id)
    register_one_new_resolver("get_torch_version", utils.get_torch_version)
    register_one_new_resolver(
        "get_transformers_version", utils.get_transformers_version
    )
    register_one_new_resolver("compute_max_int", utils.compute_max_int)
    register_one_new_resolver("should_use_bf16", utils.should_use_bf16)
    register_one_new_resolver("should_use_tf32", utils.should_use_tf32)
    register_one_new_resolver("build_compiler_config", utils.build_compiler_config)

    register_one_new_resolver("get_output_dir", utils.get_output_dir)
    register_one_new_resolver("get_last_element", utils.get_last_element)
    register_one_new_resolver(
        "inference_min_past_context", utils.inference_min_past_context
    )
