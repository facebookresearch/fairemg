# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import io
from abc import ABC, abstractmethod
from typing import Any

import torch

# from rali.core.recording import Recording


class BaseClient(ABC):

    @abstractmethod
    def start(self) -> None:
        """Start the client connection."""
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """Cleanup the client connection."""
        pass

    @abstractmethod
    def put(
        self,
        key: str,
        data: bytes,
    ) -> None:
        pass

    @abstractmethod
    def get(
        self,
        key: str,
    ) -> bytes:
        pass

    @abstractmethod
    def list_objects(self, path: str) -> Any:
        pass


def obj_to_bytes(obj: Any) -> bytes:
    """Convert a torch-saveable object to writeable bytes.

    The output of this method is a bytes object that can be written to any storage.
    """
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer.getvalue()
