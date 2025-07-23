# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import logging
import os
import random
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset

from fairemg.data.qwerty.tokenizer import CharacterSet

logger = logging.getLogger(__name__)

_charset: CharacterSet | None = None  # Global instance of CharacterSet


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


def default_charset() -> CharacterSet:
    """Lazily load and return a global instance of ``CharacterSet``."""
    global _charset
    if _charset is None:
        _charset = CharacterSet(
            _key_to_unicode=OrderedDict(
                [
                    *CharacterSet.CHAR_TO_UNICODE,
                    *[
                        ("Key.backspace", 9003),  # ⌫
                        ("Key.enter", 9166),  # ⏎
                        ("Key.space", 32),
                        ("Key.shift", 8679),  # ⇧
                    ],
                ]
            )
        )
    return _charset


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class LabelData:
    """Canonical representation for text/label data together with optional
    character-level timestamps. Supports standarization from keylogger keystrokes,
    prompts, and pynput key representations.

    NOTE: Avoid calling ``LabelData`` constructor directly and instead
    use the provided factory classmethods as much as possible."""

    text: str
    timestamps: np.typing.NDArray | None = None
    _charset: CharacterSet = field(default_factory=default_charset)

    def __post_init__(self) -> None:
        if self.timestamps is not None:
            assert self.timestamps.ndim == 1
            assert len(self.timestamps) == len(self.text)
            assert (np.diff(self.timestamps) >= 0).all(), "Timestamps are not monotonic"

    @classmethod
    def from_keystrokes(
        cls,
        keystrokes: Sequence[Mapping[str, Any]],
        start_t: float = -np.inf,
        end_t: float = np.inf,
        _charset: CharacterSet | None = None,
    ) -> "LabelData":
        """Create a new instance of ``LabelData`` from a sequence of
        keystrokes between the provided start and end timestamps, after
        normalizing and cleaning up as per ``CharacterSet``. The returned
        object also includes the key-press timestamps corresponding to each
        character in ``self.text``.

        Args:
            keystrokes (list): Each keystroke entry in the list should be a
                dict in the format of ``EMGSessionData.keystrokes``.
            start_t (float): The start timestamp of the window in absolute
                unix time. (default: ``-np.inf``)
            end_t (float): The end timestamp of the window in absolute
                unix time. (default: ``np.inf``)
            _charset (CharacterSet): Optional ``CharacterSet`` override.
        """
        charset: CharacterSet = _charset or default_charset()

        label_data = cls(text="", timestamps=np.array([]), _charset=charset)
        for key in keystrokes:
            if key["start"] > end_t:
                break
            if key["start"] >= start_t:
                label_data += cls.from_key(key, _charset=charset)
        return label_data

    @classmethod
    def from_key(
        cls,
        key: str | Mapping[str, Any],
        timestamp: float | None = None,
        _charset: CharacterSet | None = None,
    ) -> "LabelData":
        """Create a new instance of ``LabelData`` from a single keystroke,
        after normalizing and cleaning up as per ``CharacterSet``.

        Args:
            key (str or dict): A single pynput.Key string or a keystroke
                dict in the format of ``EMGSessionData.keystrokes``.
            timestamp (float): Optional timestamp corresponding to the key.
                If not provided and if ``key`` is a dict, this will be set to the
                key-press time available in the dict. (default: ``None``)
            _charset (CharacterSet): Optional ``CharacterSet`` override.
        """
        charset: CharacterSet = _charset or default_charset()

        if isinstance(key, str):
            _key = key
        else:
            _key = key["key"]
            timestamp = key["start"] if timestamp is None else timestamp

        _key = charset._normalize_keys([_key])[0]
        if _key not in charset:  # Out of vocabulary
            return cls(text="", timestamps=np.array([]), _charset=charset)

        text = charset.keys_to_str([_key])
        timestamps = np.array([timestamp]) if timestamp is not None else None
        return cls(text, timestamps, _charset=charset)

    @classmethod
    def from_prompts(
        cls,
        prompts: Sequence[Mapping[str, Any]],
        enforce_newline: bool = True,
        start_t: float = -np.inf,
        end_t: float = np.inf,
        _charset: CharacterSet | None = None,
    ) -> "LabelData":
        """Create a new instance of ``LabelData`` from a sequence of prompts
        between the provided start and end timestamps, after normalizing and
        cleaning up as per ``CharacterSet``. The returned object does not
        include character-level timestamps.

        Assumes the input prompt sequence is sorted by time.

        Args:
            prompts (list): Each prompt entry in the list should be a dict in
                the format of ``EMGSessionData.prompts``.
            enforce_newline (bool): If set, end each prompt with a newline
                if not present already. (default: ``True``)
            start_t (float): The start timestamp of the window in absolute
                unix time. (default: ``-np.inf``)
            end_t (float): The end timestamp of the window in absolute
                unix time. (default: ``np.inf``)
            _charset (CharacterSet): Optional ``CharacterSet`` override.
        """
        charset: CharacterSet = _charset or default_charset()

        label_data = cls(text="", _charset=charset)
        for prompt in prompts:
            if prompt["start"] > end_t:
                break
            if prompt["start"] >= start_t:
                label_data += cls.from_prompt(
                    prompt,
                    enforce_newline=enforce_newline,
                    _charset=charset,
                )
        return label_data

    @classmethod
    def from_prompt(
        cls,
        prompt: str | Mapping[str, dict],
        enforce_newline: bool = True,
        _charset: CharacterSet | None = None,
    ) -> "LabelData":
        """Create a new instance of ``LabelData`` from a single prompt, after
        normalizing and cleaning up as per ``CharacterSet``. The returned
        object does not include character-level timestamps.

        Args:
            prompt (str or dict): A single prompt, either as raw text or a
                dict in the format of ``EMGSessionData.prompts``.
            enforce_newline (bool): If set, end the prompt with a newline
                if not present already. (default: ``True``)
            _charset (CharacterSet): Optional ``CharacterSet`` override.
        """
        charset: CharacterSet = _charset or default_charset()

        if isinstance(prompt, str):
            text = prompt
        else:
            payload = prompt["payload"]
            text = payload["text"] if payload is not None else None

        # Do not add terminal newline if there was no prompt payload
        if text is None:
            return cls(text="", _charset=charset)

        text = charset.clean_str(text)
        if enforce_newline and (len(text) == 0 or text[-1] != "⏎"):
            text += "⏎"
        return cls(text, _charset=charset)

    @classmethod
    def from_str(
        cls,
        text: str,
        timestamps: Sequence[float] | None = None,
        _charset: CharacterSet | None = None,
    ) -> "LabelData":
        """Create a new instance of ``LabelData`` from a raw string, after
        normalizing and cleaning up as per ``CharacterSet``.

        Args:
            text (str): Raw text string to normalize and wrap into ``LabelData``.
            timestamps (list): Optional list of character-level timestamps of the
                same length as ``text``.
            _charset (CharacterSet): Optional ``CharacterSet`` override.
        """
        charset: CharacterSet = _charset or default_charset()

        text = charset.clean_str(text)
        return cls(text, np.array(timestamps), _charset=charset)

    @classmethod
    def from_labels(
        cls,
        labels: Sequence[int],
        timestamps: Sequence[float] | None = None,
        _charset: CharacterSet | None = None,
    ) -> "LabelData":
        """Create a new instance of ``LabelData`` from integer labels
        and optionally together with its corresponding timestamps.

        Args:
            labels (list): Sequene of integer labels belonging to CharacterSet.
            timestamps (list): Optional list of timestamps of the
                same length as ``labels``.
            _charset (CharacterSet): Optional ``CharacterSet`` override.
        """
        charset: CharacterSet = _charset or default_charset()

        text = charset.labels_to_str(labels)
        return cls(text, np.array(timestamps), _charset=charset)

    @property
    def labels(self) -> np.ndarray:
        """Integer labels corresponding to the label string."""
        charset: CharacterSet = self._charset or default_charset()
        labels = charset.str_to_labels(self.text)
        return np.asarray(labels, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.text)

    def __eq__(self, other) -> bool:
        if not isinstance(other, LabelData):  # Making mypy happy
            raise NotImplementedError()

        return self.text == other.text

    def __add__(self, other) -> "LabelData":
        if not isinstance(other, LabelData):  # Making mypy happy
            raise NotImplementedError()

        text = self.text + other.text
        if self.timestamps is not None and other.timestamps is not None:
            timestamps = np.append(self.timestamps, other.timestamps)
        else:
            timestamps = None

        return LabelData(text, timestamps, _charset=self._charset)

    def __str__(self) -> str:
        """Human-readable string representation for display."""
        return self.text.replace("⏎", "\n")


@dataclass
class EMGSessionData:
    """A read-only interface to a single emg2qwerty session file stored in
    HDF5 format.

    A session here refers to a span of a few minutes during which two-handed
    EMG signals were recorded while a user typed out a series of prompted
    words/sentences. This class encapsulates the EMG timeseries, ground-truth,
    and additional metadata corresponding to a single session.

    ``self.timeseries`` is a `h5py.Dataset` instance with a compound datatype
    as in a numpy structured array containing three fields - EMG data from the
    left and right wrists, and their corresponding timestamps.
    The sampling rate of EMG is 2kHz, each EMG device has 16 electrode
    channels, and the signal has been high-pass filtered. Therefore, the fields
    corresponding to left and right EMG are 2D arrays of shape ``(T, 16)`` each
    and ``timestamps`` is a 1D array of length ``T``.

    ``self.metadata`` contains two kinds of ground-truth:
      1. A sequence of ``prompts`` displayed to the user (where each prompt
         is a handful of words) along with their start and end timestamps.
         This offers less accurate ground-truth as there is no guarantee that
         the user actually typed out the prompted words accurately without typos.
         It also lacks time alignment of each key-press within the prompt window.
      2. A sequence of ``keystrokes`` indicating the key-presses on a keyboard
         as recorded by a keylogger, along with the timestamps corresponding to
         individual key-presses and the key-releases. This offers high-quality
         and accurate ground-truth as well as temporal alignment of EMG window
         with each key character.

    NOTE: Only the metadata and ground-truth are loaded into memory while the
    EMG data is accesssed directly from disk. When wrapping this interface
    within a PyTorch Dataset, use multiple dataloading workers to mask the
    disk seek and read latencies."""

    HDF5_GROUP: ClassVar[str] = "emg2qwerty"
    TIMESERIES: ClassVar[str] = "timeseries"
    EMG_LEFT: ClassVar[str] = "emg_left"
    EMG_RIGHT: ClassVar[str] = "emg_right"
    TIMESTAMPS: ClassVar[str] = "time"
    SESSION_NAME: ClassVar[str] = "session_name"
    USER: ClassVar[str] = "user"
    CONDITION: ClassVar[str] = "condition"
    DURATION_MINS: ClassVar[str] = "duration_mins"
    KEYSTROKES: ClassVar[str] = "keystrokes"
    PROMPTS: ClassVar[str] = "prompts"

    hdf5_path: Path

    def __post_init__(self) -> None:
        self._file = h5py.File(self.hdf5_path, "r")
        emg2qwerty_group: h5py.Group = self._file[self.HDF5_GROUP]

        # ``timeseries`` is a compound HDF5 Dataset with aligned left and right EMG
        # along with corresponding timestamps. Avoid loading the entire timeseries
        # into memory here - users should instead rely on PyTorch DataLoader workers
        # to mask the disk seek/read latency.
        self.timeseries: h5py.Dataset = emg2qwerty_group[self.TIMESERIES]
        assert self.timeseries.dtype.fields is not None
        assert self.EMG_LEFT in self.timeseries.dtype.fields
        assert self.EMG_RIGHT in self.timeseries.dtype.fields
        assert self.TIMESTAMPS in self.timeseries.dtype.fields

        # Load the metadata entirely into memory as it's rather small.
        self.metadata: dict[str, Any] = {}
        for key, val in emg2qwerty_group.attrs.items():
            if key in {self.KEYSTROKES, self.PROMPTS}:
                self.metadata[key] = json.loads(val)
            else:
                self.metadata[key] = val

    def __enter__(self) -> "EMGSessionData":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._file.close()

    def __len__(self) -> int:
        return len(self.timeseries)

    def __getitem__(self, key: slice) -> np.ndarray:
        return self.timeseries[key]

    def slice(self, start_t: float = -np.inf, end_t: float = np.inf) -> np.ndarray:
        """Load and return a contiguous slice of the timeseries windowed by the
        provided start and end timestamps.

        Args:
            start_t (float): The start time of the window to grab
                (in absolute unix time). Defaults to selecting from the
                beginning of the session. (default: ``-np.inf``).
            end_t (float): The end time of the window to grab
                (in absolute unix time). Defaults to selecting until the
                end of the session. (default: ``np.inf``)
        """
        start_idx, end_idx = self.timestamps.searchsorted([start_t, end_t])
        return self[start_idx:end_idx]

    def ground_truth(
        self, start_t: float = -np.inf, end_t: float = np.inf
    ) -> LabelData:
        if self.condition == "on_keyboard":
            return LabelData.from_keystrokes(
                self.keystrokes, start_t=start_t, end_t=end_t
            )
        else:
            return LabelData.from_prompts(self.prompts, start_t=start_t, end_t=end_t)

    @property
    def fields(self) -> list[str]:
        """The names of the fields in the ``timeseries`` compound HDF5 Dataset."""
        return list(self.timeseries.dtype.fields.keys())

    @property
    def timestamps(self) -> np.ndarray:
        """EMG timestamps.

        NOTE: This reads the entire sequence of timesetamps from the underlying
        HDF5 file and therefore incurs disk latency. Avoid this in the critical
        path."""
        timestamps = self.timeseries[self.TIMESTAMPS]
        assert (np.diff(timestamps) >= 0).all(), "Timestamps are not monotonic"
        return timestamps

    @property
    def session_name(self) -> str:
        """Unique name of the session."""
        return self.metadata[self.SESSION_NAME]

    @property
    def user(self) -> str:
        """Unique ID of the user this session corresponds to."""
        return self.metadata[self.USER]

    @property
    def condition(self) -> str:
        return self.metadata[self.CONDITION]

    @property
    def duration_mins(self) -> float:
        """The duration of the EMG session in minutes."""
        return self.metadata[self.DURATION_MINS]

    @property
    def keystrokes(self) -> list[dict[str, Any]]:
        """Sequence of keys recorded by the keylogger during the
        data-collection session along with the press and release timestamps
        for each key."""
        return self.metadata[self.KEYSTROKES]

    @property
    def prompts(self) -> list[dict[str, Any]]:
        """Sequence of sentences prompted to the user during the
        data-collection session along with the start and end timestamps
        for each prompt."""
        return self.metadata[self.PROMPTS]

    def __str__(self) -> str:
        """Human-readable string representation for display."""
        return (
            f"{self.__class__.__name__} {self.session_name}: "
            f"({len(self)} EMG samples, "
            f"{len(self.keystrokes)} keystrokes, "
            f"{self.duration_mins:.2f} mins)"
        )


@dataclass
class WindowedEMGDataset(torch.utils.data.Dataset):
    """A `torch.utils.data.Dataset` corresponding to an instance of `EMGSessionData`
    that iterates over EMG windows of configurable length and stride.

    Args:
        hdf5_path (str): Path to the session file in hdf5 format.
        window_length (int): Size of each window. Specify None for no windowing
            in which case this will be a dataset of length 1 containing the
            entire session. (default: ``None``)
        stride (int): Stride between consecutive windows. Specify None to set
            this to window_length, in which case there will be no overlap
            between consecutive windows. (default: ``window_length``)
        padding (tuple[int, int]): Left and right contextual padding for
            windows in terms of number of raw EMG samples.
        jitter (bool): If True, randomly jitter the offset of each window.
            Use this for training time variability. (default: ``False``)
        transform (Callable): A composed sequence of transforms that takes
            a window/slice of `EMGSessionData` in the form of a numpy
            structured array and returns a `torch.Tensor` instance.
            (default: ``emg2qwerty.transforms.ToTensor()``)
    """

    hdf5_path: Path
    window_length: int = -1
    stride: int = -1
    padding: tuple[int, int] = (0, 0)
    jitter: bool = False
    transform: Transform[np.ndarray, torch.Tensor] = field(default_factory=ToTensor)

    def __post_init__(self) -> None:

        # if is_running_on_fair():
        # We bypass the upfront cost of loading all sessions at once by using our metadata for the lengths
        # with open(emg2qwerty_metadata_file, "r") as f:
        #     metadata = json.load(f)
        #     self.session_length = metadata[Path(self.hdf5_path).stem]
        with EMGSessionData(self.hdf5_path) as session:
            assert (
                session.condition == "on_keyboard"
            ), f"Unsupported condition {self.session.condition}"
            self.session_length = len(session)

        self.window_length = (
            self.window_length if self.window_length > 0 else self.session_length
        )
        self.stride = self.stride if self.stride > 0 else self.window_length
        assert self.window_length > 0 and self.stride > 0

        (self.left_padding, self.right_padding) = self.padding
        assert self.left_padding >= 0 and self.right_padding >= 0

        # else:
        #     self.session_length = 1000  # Dummy number

    def __len__(self) -> int:
        return max(self.session_length - self.window_length, 0) // self.stride + 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        # Lazy init `EMGSessionData` per dataloading worker
        # since `h5py.File` objects can't be picked.
        if not hasattr(self, "session"):
            try:
                self.session = EMGSessionData(self.hdf5_path)
            except OSError as e:
                logger.info(f"Failed to load {self.hdf5_path} with error: {e}...")
                logger.info("Sleeping 1 second and retrying ...")
                time.sleep(1)
                try:
                    self.session = EMGSessionData(self.hdf5_path)
                except OSError as e:
                    logger.info(
                        f"Failed to load {self.hdf5_path} a second time with error: {e}... Skipping"
                    )
                    return None

        offset = idx * self.stride

        # Randomly jitter the window offset.
        leftover = len(self.session) - (offset + self.window_length)
        if leftover < 0:
            raise IndexError(f"Index {idx} out of bounds")
        if leftover > 0 and self.jitter:
            offset += np.random.randint(0, min(self.stride, leftover))

        # Expand window to include contextual padding and fetch.
        window_start = max(offset - self.left_padding, 0)
        window_end = offset + self.window_length + self.right_padding
        window = self.session[window_start:window_end]

        # Extract EMG tensor corresponding to the window.
        emg = self.transform(window)
        assert torch.is_tensor(emg)

        # Extract labels corresponding to the original (un-padded) window.
        timestamps = window[EMGSessionData.TIMESTAMPS]
        start_t = timestamps[offset - window_start]
        end_t = timestamps[(offset + self.window_length - 1) - window_start]
        label_data = self.session.ground_truth(start_t, end_t)
        labels = torch.as_tensor(label_data.labels)

        return emg, labels

    @staticmethod
    def collate(
        samples: Sequence[tuple[torch.Tensor, torch.Tensor] | None]
    ) -> dict[str, torch.Tensor]:
        """Collates a list of samples into a padded batch of inputs and targets.
        Each input sample in the list should be a tuple of (input, target) tensors.
        Also returns the lengths of unpadded inputs and targets for use in loss
        functions such as CTC or RNN-T.

        Follows time-first format. That is, the retured batch is of shape (T, N, ...).
        """
        # Filter out the samples that were not able to load
        valid_samples: Sequence[tuple[torch.Tensor, torch.Tensor]] = [
            s for s in samples if s is not None
        ]

        inputs = [sample[0].flatten(-2) for sample in valid_samples]  # [(T, ...)]
        targets = [sample[1] for sample in valid_samples]  # [(T,)]

        # Batch of inputs and targets padded along time
        padding_value = default_charset().null_class
        input_batch = nn.utils.rnn.pad_sequence(inputs)  # (N, T ...)
        target_batch = nn.utils.rnn.pad_sequence(
            targets, padding_value=padding_value
        )  # (N, T)

        input_batch = torch.permute(input_batch, (1, 0, 2))

        # Transpose tokens to shape (N, T)
        target_batch = target_batch.T

        # Create masks
        B, T_input, _ = input_batch.shape
        emg_attention_mask = torch.ones(
            (B, T_input), dtype=torch.int64
        )  # All 1s for now
        tokens_attention_mask = (target_batch != padding_value).to(torch.int64)

        return {
            "emg": input_batch,
            "tokens": target_batch,
            "emg_attention_mask": emg_attention_mask,
            "tokens_attention_mask": tokens_attention_mask,
        }


class QwertyDataset(torch.utils.data.Dataset):
    """Main class for emg2qwerty dataset interface"""

    def __init__(
        self,
        data_path: str,
        session_ids: list[str],
        window_length: int,
        padding: tuple[int, int],
        seed: int,
    ):
        self.seed = seed

        self.data_path = data_path
        self.transform = ToTensor(fields=["emg_left", "emg_right"])
        self.window_length = window_length
        self.padding = padding

        self.session_ids = session_ids
        random.Random(seed).shuffle(self.session_ids)
        self.dataset = self._build_dataset(session_ids)

        # This is necessary otherwise all workers fetch the same session at the same time and is very inefficient, this reduces collisions
        self.set_epoch(0)

    def _build_dataset(self, session_ids: list[str]):
        return ConcatDataset(  # Concatenate datasets from each session (behaves like larger map-style dataset)
            [
                WindowedEMGDataset(
                    Path(os.path.join(self.data_path, session_id)),
                    transform=self.transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for session_id in session_ids
            ]
        )

    def set_epoch(self, epoch: int) -> None:

        # This is necessary otherwise all workers fetch the same session at the same time and is very inefficient, this reduces collisions
        g = torch.Generator()
        g.manual_seed(self.seed + epoch)
        self.idx_shuffle = torch.arange(len(self.dataset))[
            torch.randperm(len(self.dataset), generator=g)
        ]

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        return self.dataset[self.idx_shuffle[idx]]

    def _filter_sample(self, sample) -> bool:
        return True

    def _prepare_sample(self, sample):
        return sample

    def _apply_augmentations(self, sample):
        return sample
