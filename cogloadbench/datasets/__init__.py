"""Dataset readers: raw files in, source records and atom indices out."""

from .base import DatasetReader
from .registry import DATASET_IDS, get_dataset_reader

__all__ = ["DATASET_IDS", "DatasetReader", "get_dataset_reader"]
