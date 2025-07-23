# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass

from fairemg.config.module.base import ModuleConfig


@dataclass
class IdentityAdapterConfig(ModuleConfig):
    name: str = "identity"
