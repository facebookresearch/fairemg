# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
from enum import Enum
from pathlib import Path
from typing import Any

from attrs import define

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ExperimentState(Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    UNKNOWN = "unknown"


@define
class Metadata:
    state: ExperimentState
    uploaded_filepaths: dict[Path, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "uploaded_filepaths": {
                str(k): v for k, v in self.uploaded_filepaths.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Metadata":
        return cls(
            state=ExperimentState(data["state"]),
            uploaded_filepaths={
                Path(k): v for k, v in data["uploaded_filepaths"].items()
            },
        )

    @classmethod
    def build(
        cls,
        state: ExperimentState = ExperimentState.UNKNOWN,
        uploaded_filepaths: dict[Path, float] | None = None,
    ) -> "Metadata":
        return cls(
            state=state,
            uploaded_filepaths=uploaded_filepaths or {},
        )
