# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch.distributed as dist


def get_rank() -> int:
    """
    Check if the default process group has been initialized.
    If yes, return the rank
    else, return 0
    """

    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def is_main_process():
    return get_rank() == 0
