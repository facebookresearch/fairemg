# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from fairemg.io_handler.client.base import BaseClient
from fairemg.io_handler.client.filesystem import FileSystemClient


def build_io_client() -> BaseClient:
    return FileSystemClient()
