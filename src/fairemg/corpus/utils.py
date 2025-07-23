# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import logging
from enum import Enum
from pathlib import Path
from typing import Dict, List

from attrs import frozen

from fairemg.utils.asset_manager import get_asset_manager

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
asset_manager = get_asset_manager()

DEFAULT_CORPUS_DIR = Path(asset_manager.src_dir.path) / "src/fairemg/corpus"


class Mode(Enum):
    # All modes, expect TRAIN, reference evaluation corpora.
    TRAIN = "train"
    USER_SAME__TASK_SAME__SESSION_DIFFERENT = "user_same__task_same__session_different"
    USER_DIFFERENT__TASK_SAME__SESSION_DIFFERENT = (
        "user_different__task_same__session_different"
    )
    FINE_TUNE_TRAIN = "fine_tune__train"
    FINE_TUNE_VALID = "fine_tune__valid"
    VALID = "valid"


@frozen
class CorpusParser:
    corpus_id: str
    corpus: dict[str, list[str]] | dict[str, dict[str, list[str]]]
    mode: Mode

    @classmethod
    def build(
        cls, corpus_id: str, base_path: Path = DEFAULT_CORPUS_DIR
    ) -> "CorpusParser":
        corpus: Dict[str, List[str]] = {}
        path = base_path.joinpath(f"{corpus_id}.json")
        with open(path) as f:
            corpus = json.load(f)
        return cls(
            corpus_id=corpus_id,
            corpus=corpus,
            mode=cls._get_mode_from_corpus_id(corpus_id=corpus_id),
        )

    def get_dataset_ids(self) -> List[str]:
        # the corpus is a dict. Each key is a user id and the value is a
        # list of dataset ids.
        datasets: List[str] = []
        for list_of_current_datasets in self.corpus.values():
            datasets.extend(list_of_current_datasets)
        return datasets

    def get_user_ids(self) -> List[str]:
        return list(self.corpus.keys())

    @classmethod
    def _get_mode_from_corpus_id(cls, corpus_id: str) -> Mode:
        for candidate_mode in list(Mode):
            if corpus_id.endswith(candidate_mode.value):
                return candidate_mode
        raise ValueError(f"{corpus_id} does not belong to any of these modes: {Mode}")


def get_session_ids_from_corpora(
    corpus_ids: list[str],
    base_path: Path = DEFAULT_CORPUS_DIR,
    unique: bool = False,
    as_dict: bool = False,
) -> list[str] | dict[str, list[str]]:
    """Build a list of session ids using one or more corpus_ids

    Args:
        corpus_ids: list of corpus ids to use
        base_path: base path to the corpus directory
        unique: whether to return unique session ids or not, will also sort if true
    """
    session_ids: list[str] | dict[str, list[str]] = []
    if as_dict:
        session_ids = {}

    for corpus_id in corpus_ids:
        session_ids_for_corpus = CorpusParser.build(
            base_path=base_path, corpus_id=corpus_id
        ).get_dataset_ids()
        if not as_dict:
            assert isinstance(session_ids, list)
            session_ids.extend(session_ids_for_corpus)
        else:
            if unique:
                session_ids_for_corpus = sorted(set(session_ids_for_corpus))
            assert isinstance(session_ids, dict)
            session_ids[corpus_id] = session_ids_for_corpus

    if unique:
        if not as_dict:
            session_ids = sorted(set(session_ids))

    return session_ids
