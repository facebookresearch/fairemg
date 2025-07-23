# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json

from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.training_args import TrainingArguments

from fairemg.utils.dist import get_rank
from fairemg.utils.time import get_current_time_str


class FileLoggerCallback(TrainerCallback):
    def __init__(
        self,
        log_file: str,
    ):
        self.log_file = log_file
        self.num_logs_written_so_far: int = 0
        self.rank = get_rank()
        self.should_log_to_file = self._should_log_to_file()

    def _should_log_to_file(self) -> bool:
        # only the main process should write the logs to file.
        return self.rank == -1 or self.rank == 0

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """
        Event called at the end of an epoch.
        """
        if self.should_log_to_file:
            with open(self.log_file, "a") as f:
                for log_index in range(
                    self.num_logs_written_so_far, len(state.log_history)
                ):
                    state.log_history[log_index] = self._update_logs(
                        state.log_history[log_index]
                    )
                    log = state.log_history[log_index]
                    f.write(json.dumps(log))
                    f.write("\n")

                self.num_logs_written_so_far = len(state.log_history)

    def _update_logs(self, log):
        log["timestamp"] = get_current_time_str()
        log["rank"] = self.rank
        return log
