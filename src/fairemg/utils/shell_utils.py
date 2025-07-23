# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
import subprocess

logger = logging.getLogger(__name__)


def run_command(
    command: str, check: bool = True, verbose: bool = False
) -> subprocess.CompletedProcess:
    if verbose:
        logger.info(f"Running command: `{command}`")

    return subprocess.run(
        command,
        shell=True,
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
