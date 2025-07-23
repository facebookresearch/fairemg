# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from pathlib import Path
from typing import final

from attrs import frozen
from typing_extensions import override

from fairemg.io_handler.client.base import BaseClient


@frozen
class ShardListFromFileSystem:
    """
    Objects from a filesystem path
    """

    shards: list[str]
    directories: list[str]


class FileSystemClient(BaseClient):

    def __init__(self) -> None:
        pass

    @final
    @override
    def start(self) -> None:
        """Start the client connection."""
        pass

    @final
    @override
    def cleanup(self) -> None:
        """Cleanup the client connection."""
        pass

    @final
    @override
    def put(
        self,
        key: str,
        data: bytes,
    ) -> None:
        # Ensure the directory exists
        Path(key).parent.mkdir(parents=True, exist_ok=True)

        # Write the data to a file
        with open(f"{key}.bin", "wb") as f:
            f.write(data)

    @final
    @override
    def get(
        self,
        key: str,
    ) -> bytes:
        # Check if the file exists
        file_path = Path(f"{key}.bin")
        if not file_path.exists():
            raise ValueError(f"File {key}.bin does not exist.")

        # Read the data from the file
        with open(f"{key}.bin", "rb") as f:
            return f.read()

    def list_objects(self, _path: str) -> ShardListFromFileSystem:
        """
        List objects in a directory.
        :param path: The path to the directory.
        :return: ShardListFromFileSystem containing shards and directories.
        """
        path: Path = Path(_path)
        if not path.exists() or not path.is_dir():
            raise ValueError(f"Path {path} does not exist or is not a directory.")

        shards = []
        directories = []
        for item in path.iterdir():
            if item.is_file():
                shards.append(str(item))
            elif item.is_dir():
                directories.append(str(item))

        return ShardListFromFileSystem(shards=shards, directories=directories)
