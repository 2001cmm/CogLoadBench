"""Map the six official dataset IDs to their readers."""

from __future__ import annotations

from pathlib import Path

from ..contracts import ContractError
from .base import DatasetReader
from .clare import ClareReader
from .cldrive import ClDriveReader
from .cogbci import CogBciReader
from .eegmat import EegMatReader
from .neuro2021 import Neuro2021Reader
from .stew import StewReader

_READERS: dict[str, type[DatasetReader]] = {
    "cldrive": ClDriveReader,
    "clare": ClareReader,
    "cogbci": CogBciReader,
    "eegmat": EegMatReader,
    "neuro2021": Neuro2021Reader,
    "stew": StewReader,
}

DATASET_IDS: tuple[str, ...] = tuple(_READERS)


def get_dataset_reader(dataset_id: str, raw_root: str | Path) -> DatasetReader:
    if dataset_id not in _READERS:
        raise ContractError(
            f"unknown dataset id {dataset_id!r}; the six official ids are {sorted(_READERS)}"
        )
    return _READERS[dataset_id](raw_root)
