# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import logging
from pathlib import Path

from fairemg.data.qwerty.dataset import QwertyDataset, WindowedEMGDataset
from fairemg.data.sharded_dataset.write_sharded_dataset import create_sharded_dataset
from fairemg.utils.asset_manager import get_asset_manager

asset_manager = get_asset_manager()

logger = logging.getLogger(__name__)

DATA_PATH = f"{asset_manager.data_dir.path}/emg2qwerty/"
CORPUS_DEFINITION_PATH = f"{asset_manager.src_dir.path}/src/fairemg/corpus"

EMG_WINDOW_FRAMES = 10000  # 8000 frames + padding
EMG_STRIDE_FRAMES = 10000  # 8000 frames + padding
EMG_FREQUENCY = 2000


def main():
    for corpus_id, samples_per_shard in [
        ("qwerty_semgrd_two_hands_train", 192),
        ("qwerty_semgrd_two_hands_valid", 1),
        ("qwerty_semgrd_two_hands_test", 1),
        ("qwerty_semgrd_two_hands_user0_test", 1),
        ("qwerty_semgrd_two_hands_user0_train", 32),
        ("qwerty_semgrd_two_hands_user0_valid", 1),
        ("qwerty_semgrd_two_hands_user1_test", 1),
        ("qwerty_semgrd_two_hands_user1_train", 32),
        ("qwerty_semgrd_two_hands_user1_valid", 1),
        ("qwerty_semgrd_two_hands_user2_test", 1),
        ("qwerty_semgrd_two_hands_user2_train", 32),
        ("qwerty_semgrd_two_hands_user2_valid", 1),
        ("qwerty_semgrd_two_hands_user3_test", 1),
        ("qwerty_semgrd_two_hands_user3_train", 32),
        ("qwerty_semgrd_two_hands_user3_valid", 1),
        ("qwerty_semgrd_two_hands_user4_test", 1),
        ("qwerty_semgrd_two_hands_user4_train", 32),
        ("qwerty_semgrd_two_hands_user4_valid", 1),
        ("qwerty_semgrd_two_hands_user5_test", 1),
        ("qwerty_semgrd_two_hands_user5_train", 32),
        ("qwerty_semgrd_two_hands_user5_valid", 1),
        ("qwerty_semgrd_two_hands_user6_test", 1),
        ("qwerty_semgrd_two_hands_user6_train", 32),
        ("qwerty_semgrd_two_hands_user6_valid", 1),
        ("qwerty_semgrd_two_hands_user7_test", 1),
        ("qwerty_semgrd_two_hands_user7_train", 32),
        ("qwerty_semgrd_two_hands_user7_valid", 1),
    ]:
        # Load corpus definition
        with open(f"{Path(CORPUS_DEFINITION_PATH) / corpus_id}.json", "r") as f:
            corpus_info = json.loads(f.read())
        sessions = [
            session
            for user_sessions in corpus_info.values()
            for session in user_sessions
        ]

        # Creating the full dataset
        dataset = QwertyDataset(
            data_path=DATA_PATH,
            session_ids=sessions,
            window_length=8000,
            padding=(1800, 200),
            seed=23,
        )

        # Creating the sharded dataset
        create_sharded_dataset(
            dataset=dataset,
            corpus_ids=[corpus_id],
            samples_per_shard=samples_per_shard,
            emg_window_duration=EMG_WINDOW_FRAMES / EMG_FREQUENCY,
            emg_stride_duration=EMG_STRIDE_FRAMES / EMG_FREQUENCY,
            collate_fn=WindowedEMGDataset.collate,
            emg_frequency=EMG_FREQUENCY,
            emg_device="semgrd_two_hands",
        )


if __name__ == "__main__":
    main()
