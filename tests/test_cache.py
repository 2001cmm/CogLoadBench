"""Signal-cache contracts and train-only fold statistics."""

from __future__ import annotations

import numpy as np
import pytest

from cogloadbench.cache import (
    BROADBAND_FILE,
    FILTERBANK_FILE,
    WINDOW_INDEX_FIELDS,
    SignalCache,
    build_fold_stats,
    load_fold_data,
)
from cogloadbench.config import Config
from cogloadbench.contracts import ContractError, Protocol, Role, SplitRecord
from cogloadbench.utils import (
    preprocessing_code_hash,
    read_json,
    sha256_mapping,
    write_csv,
    write_json,
)

N_CHANNELS = 4
N_BANDS = 5
WINDOW_POINTS = 256


def make_cache(directory, *, subjects=("sub-01", "sub-02"), atoms_per_class=5, n_classes=2):
    """A cache whose 10 s atoms each hold exactly 5 windows."""

    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    index = 0
    for subject in subjects:
        for label in range(n_classes):
            for atom_number in range(atoms_per_class):
                atom_id = f"syn::{subject}::rec-1::{label}-{atom_number}"
                for window_in_atom in range(5):
                    rows.append(
                        {
                            "window_index": index,
                            "atom_id": atom_id,
                            "source_id": f"{subject}::rec-1",
                            "subject_id": subject,
                            "session_id": "S1",
                            "record_id": "rec-1",
                            "label": label,
                            "window_in_atom": window_in_atom,
                        }
                    )
                    index += 1

    total = len(rows)
    generator = np.random.default_rng(2025)
    # Give the two classes different means so a model has something learnable.
    offsets = np.asarray([row["label"] for row in rows], dtype=np.float64)[:, None, None]
    broadband = generator.normal(size=(total, N_CHANNELS, WINDOW_POINTS)) + offsets * 3.0
    filterbank = generator.normal(size=(total, N_BANDS, N_CHANNELS, WINDOW_POINTS))
    filterbank += offsets[:, None] * 3.0
    np.save(directory / BROADBAND_FILE, broadband.astype(np.float32))
    np.save(directory / FILTERBANK_FILE, filterbank.astype(np.float32))
    write_csv(directory / "window_index.csv", rows, WINDOW_INDEX_FIELDS)

    meta = {
        "dataset": "synthetic",
        "scenario": "synthetic2",
        "n_classes": n_classes,
        "class_names": [f"class{i}" for i in range(n_classes)],
        "channel_names": [f"C{i}" for i in range(N_CHANNELS)],
        "target_fs": 128.0,
        "window_points": WINDOW_POINTS,
        "n_atoms": total // 5,
        "n_windows": total,
        "views": {
            "broadband": {"file": BROADBAND_FILE, "shape": list(broadband.shape)},
            "filterbank": {"file": FILTERBANK_FILE, "shape": list(filterbank.shape)},
        },
        # A hand-made cache still has to claim which code produced it, or `SignalCache`
        # refuses it exactly as it refuses a cache the real pipeline left behind after a
        # change to the signal path.
        "preprocessing_code_hash": preprocessing_code_hash(),
    }
    meta["cache_hash"] = sha256_mapping(meta)
    write_json(directory / "cache_meta.json", meta)
    return directory


@pytest.fixture
def cache(tmp_path):
    return SignalCache(make_cache(tmp_path / "signals" / "synthetic2"))


def test_a_ten_second_atom_contributes_exactly_five_windows(cache):
    assert cache.window_in_atom.max() == 4
    for atom_id in set(cache.atom_id.tolist()):
        assert cache.rows_for_atoms([atom_id]).size == 5


def test_both_views_share_the_same_row_identity(cache):
    rows = cache.rows_for_atoms([str(cache.atom_id[0])])
    broadband = cache.take("broadband", rows)
    filterbank = cache.take("filterbank", rows)
    assert broadband.shape == (5, N_CHANNELS, WINDOW_POINTS)
    assert filterbank.shape == (5, N_BANDS, N_CHANNELS, WINDOW_POINTS)
    assert broadband.shape[0] == filterbank.shape[0]


def test_the_cache_carries_no_protocol_information(cache):
    assert not {"protocol", "split_id", "role", "group_id"} & set(cache.meta)


def test_the_cache_holds_only_finite_values(cache):
    rows = np.arange(len(cache.y))
    assert np.isfinite(cache.take("broadband", rows)).all()
    assert np.isfinite(cache.take("filterbank", rows)).all()


def test_asking_for_an_unknown_atom_fails_loudly(cache):
    with pytest.raises(ContractError, match="no windows"):
        cache.rows_for_atoms(["not-an-atom"])


def test_an_unknown_view_fails_loudly(cache):
    with pytest.raises(ContractError, match="unknown cache view"):
        cache.view("wavelet")


def _config_writing_to(config, tmp_path) -> Config:
    """A copy of the project config whose fold statistics land in a temporary directory."""

    import copy

    raw = copy.deepcopy(dict(config.raw))
    raw["paths"]["fold_stats"] = str(tmp_path / "fold_stats")
    return Config(path=config.path, raw=raw, mode=config.mode)


def _split_records(cache, train_atoms, test_atoms, protocol=Protocol.P2):
    records = []
    for role, atom_ids in ((Role.TRAIN, train_atoms), (Role.TEST, test_atoms)):
        for atom_id in atom_ids:
            records.append(
                SplitRecord(
                    atom_id=atom_id,
                    dataset="synthetic",
                    scenario="synthetic2",
                    subject_id=str(cache.subject_id[cache.rows_for_atoms([atom_id])[0]]),
                    protocol=protocol,
                    split_id="sub-01_fold-1",
                    fold=1,
                    group_id=1,
                    role=role,
                )
            )
    return records


def test_fold_statistics_are_fitted_on_the_training_role_only(config, cache, tmp_path):
    atom_ids = sorted(set(cache.atom_id.tolist()))
    train_atoms, test_atoms = atom_ids[:12], atom_ids[12:]
    records = _split_records(cache, train_atoms, test_atoms)

    stats_dir = build_fold_stats(
        _config_writing_to(config, tmp_path),
        "synthetic2",
        "P2",
        "sub-01_fold-1",
        "broadband_identity",
        records,
        cache,
        "broadband",
    )
    meta = __import__("json").loads((stats_dir / "stats_meta.json").read_text(encoding="utf-8"))
    assert meta["train_atom_count"] == len(train_atoms)
    assert meta["train_window_count"] == len(train_atoms) * 5
    assert meta["signal_cache_hash"] == cache.cache_hash

    statistics = np.load(stats_dir / "stats.npz")
    train_rows = cache.rows_for_atoms(train_atoms)
    expected_mean = cache.take("broadband", train_rows).mean(axis=(0, 2), keepdims=True)
    assert np.allclose(statistics["mean"], expected_mean, atol=1e-5)


def test_load_fold_data_applies_but_never_refits_the_statistics(config, cache, tmp_path):
    atom_ids = sorted(set(cache.atom_id.tolist()))
    records = _split_records(cache, atom_ids[:12], atom_ids[12:])
    stats_dir = build_fold_stats(
        _config_writing_to(config, tmp_path),
        "synthetic2",
        "P2",
        "sub-01_fold-1",
        "broadband_identity",
        records,
        cache,
        "broadband",
    )
    folds = load_fold_data(cache, records, "broadband", stats_dir)

    assert set(folds) == {Role.TRAIN, Role.TEST}
    assert folds[Role.TRAIN].n_windows == 12 * 5
    assert folds[Role.TRAIN].x.mean() == pytest.approx(0.0, abs=1e-4)
    # The test role is transformed with the training statistics, so it is not centred.
    assert folds[Role.TEST].atom_id.size == folds[Role.TEST].n_windows
    assert np.isfinite(folds[Role.TEST].x).all()


def test_fold_data_rows_stay_aligned_with_their_identity(config, cache, tmp_path):
    atom_ids = sorted(set(cache.atom_id.tolist()))
    records = _split_records(cache, atom_ids[:12], atom_ids[12:])
    stats_dir = build_fold_stats(
        _config_writing_to(config, tmp_path),
        "synthetic2",
        "P2",
        "sub-01_fold-1",
        "broadband_identity",
        records,
        cache,
        "broadband",
    )
    folds = load_fold_data(cache, records, "broadband", stats_dir)
    for role, data in folds.items():
        assert data.x.shape[0] == data.y.size == data.atom_id.size == data.subject_id.size, role
        assert set(data.atom_id.tolist()) <= set(atom_ids)


# --- the cache must know which code built it --------------------------------------


def test_a_cache_built_by_other_code_is_refused(tmp_path):
    """Reject caches produced by a different preprocessing implementation."""

    directory = make_cache(tmp_path / "signals" / "synthetic2")
    SignalCache(directory)  # current code: accepted

    meta = read_json(directory / "cache_meta.json")
    meta["preprocessing_code_hash"] = "0" * 64
    write_json(directory / "cache_meta.json", meta)
    with pytest.raises(ContractError, match="preprocessing code"):
        SignalCache(directory)


def test_a_cache_with_no_code_hash_at_all_is_refused(tmp_path):
    """Caches written before the field existed must not be silently trusted."""

    directory = make_cache(tmp_path / "signals" / "synthetic2")
    meta = read_json(directory / "cache_meta.json")
    del meta["preprocessing_code_hash"]
    write_json(directory / "cache_meta.json", meta)
    with pytest.raises(ContractError, match="preprocessing code"):
        SignalCache(directory)


def test_the_preprocessing_hash_is_narrower_than_the_run_identity_hash():
    """Editing a model must not invalidate 36 GB of cache; editing the signal path must.

    ``local_code_hash`` covers the whole package and belongs in ``run_id``. The cache
    hash deliberately covers only the modules that decide what a cached view contains,
    or the discipline would be abandoned the first time someone edited a backbone.
    """

    from cogloadbench.utils import PREPROCESSING_MODULES, local_code_hash

    assert preprocessing_code_hash() != local_code_hash()
    assert "features.py" in PREPROCESSING_MODULES
    assert "cache.py" in PREPROCESSING_MODULES
    assert "datasets" in PREPROCESSING_MODULES
    # A backbone is not part of it.
    assert not any("backbones" in name for name in PREPROCESSING_MODULES)
