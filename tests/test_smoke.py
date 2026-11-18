"""One classical and one PyTorch model, from cache to receipt, on a single fold."""

from __future__ import annotations

import pytest

from cogloadbench.atoms import read_atoms
from cogloadbench.cache import SignalCache, signal_cache_dir
from cogloadbench.contracts import ContractError, Protocol, RunStatus
from cogloadbench.evaluate import compute_atom_metrics
from cogloadbench.splits import build_splits
from cogloadbench.utils import read_csv, read_json

SCENARIO = "stew_condition2"


@pytest.fixture(scope="module")
def prepared(smoke_config):
    """Skip unless the manifest, atoms and cache for the smoke scenario already exist."""

    config = smoke_config
    if not config.path_for("atoms").is_file():
        pytest.skip("run `manifest` and `atoms` first; the smoke tests need real data")
    if not (signal_cache_dir(config, SCENARIO) / "cache_meta.json").is_file():
        pytest.skip(f"run `signal-cache --scenario {SCENARIO}` first")
    # A cache built by different preprocessing code is refused by SignalCache rather than
    # read, so skip with that reason instead of failing eight tests that are really one
    # stale artifact. Rebuilding the cache makes them run again.
    try:
        SignalCache(signal_cache_dir(config, SCENARIO))
    except ContractError as reason:
        pytest.skip(f"the {SCENARIO} signal cache is stale: {reason}")
    atoms = read_atoms(config, SCENARIO)
    for protocol in (Protocol.P1, Protocol.P2):
        directory = config.path_for("splits") / SCENARIO / protocol.value
        if not directory.is_dir() or not any(directory.glob("*.csv")):
            build_splits(config, SCENARIO, protocol, atoms)
    return config


@pytest.mark.parametrize("model_id", ["Poly-SVM", "EEGNet"])
def test_one_p2_fold_runs_from_cache_to_receipt(prepared, model_id):
    from cogloadbench.train import run_job

    result = run_job(
        prepared,
        scenario_id=SCENARIO,
        protocol=Protocol.P2,
        split_id="sub-01_fold-1",
        model_id=model_id,
        smoke=True,
        max_epochs=2,
    )
    assert result.status is RunStatus.SUCCESS, result.receipt.error_message

    receipt = read_json(result.run_dir / "run_receipt.json")
    assert receipt["status"] == "success"
    assert receipt["protocol"] == "P2"
    # P2 has no validation, so nothing was selected on a score.
    assert receipt["selection"]["metric"] is None
    assert receipt["selection"]["selected_candidate"] == "frozen"
    assert receipt["paths"]["val_prediction_path"] is None
    for key in ("config_hash", "atoms_hash", "signal_cache_hash", "local_code_hash"):
        assert receipt["hashes"][key]

    predictions = read_csv(result.run_dir / "atom_predictions_test.csv")
    assert len({row["atom_id"] for row in predictions}) == len(predictions)
    assert all(int(row["n_windows"]) == 5 for row in predictions)


@pytest.mark.parametrize("model_id", ["Poly-SVM", "EEGNet"])
def test_one_p1_fold_selects_on_validation_and_reports_every_test_subject(prepared, model_id):
    from cogloadbench.train import run_job

    result = run_job(
        prepared,
        scenario_id=SCENARIO,
        protocol=Protocol.P1,
        split_id="fold-1",
        model_id=model_id,
        smoke=True,
        max_epochs=2,
    )
    assert result.status is RunStatus.SUCCESS, result.receipt.error_message

    receipt = read_json(result.run_dir / "run_receipt.json")
    if receipt["model_info"]["backend"] == "torch":
        assert receipt["selection"]["metric"] == "validation_subject_mean_macro_f1"
        assert receipt["selection"]["selected_candidate"] == "best_validation"
        assert receipt["paths"]["val_prediction_path"]
        assert isinstance(receipt["model_info"]["parameter_count"], int)
    else:
        assert receipt["model_info"]["parameter_count"] == "NA"
        assert receipt["model_info"]["model_size_definition"] == "fitted_numeric_state"

    subjects = read_csv(result.run_dir / "subject_metrics.csv")
    assert len(subjects) == len({row["subject_id"] for row in subjects})
    assert receipt["metrics"]["n_subjects"] == len(subjects)


def test_atom_probabilities_and_subject_metrics_can_be_recomputed_by_hand(prepared):
    """An independent recomputation from the saved predictions must agree."""

    from cogloadbench.train import run_job

    result = run_job(
        prepared,
        scenario_id=SCENARIO,
        protocol=Protocol.P2,
        split_id="sub-01_fold-1",
        model_id="Poly-SVM",
        smoke=True,
    )
    assert result.status is RunStatus.SUCCESS

    predictions = read_csv(result.run_dir / "atom_predictions_test.csv")
    n_classes = prepared.scenario(SCENARIO).n_classes

    # 1. The stored label is the argmax of the stored probabilities.
    for row in predictions:
        probabilities = [float(row[f"prob_{index}"]) for index in range(n_classes)]
        assert sum(probabilities) == pytest.approx(1.0, abs=1e-6)
        assert int(row["pred_label"]) == max(range(n_classes), key=lambda i: probabilities[i])

    # 2. The subject metric follows from those labels alone.
    recomputed = compute_atom_metrics(
        [int(row["true_label"]) for row in predictions],
        [int(row["pred_label"]) for row in predictions],
        n_classes,
    )
    stored = read_csv(result.run_dir / "subject_metrics.csv")[0]
    assert float(stored["BACC"]) == pytest.approx(recomputed["BACC"])
    assert float(stored["MacroF1"]) == pytest.approx(recomputed["MacroF1"])
    assert float(stored["ACC"]) == pytest.approx(recomputed["ACC"])


def test_a_reloaded_classical_checkpoint_predicts_identically(prepared):
    import numpy as np

    from cogloadbench.models.classical import SvmPoly
    from cogloadbench.train import run_job

    result = run_job(
        prepared,
        scenario_id=SCENARIO,
        protocol=Protocol.P2,
        split_id="sub-01_fold-2",
        model_id="Poly-SVM",
        smoke=True,
    )
    assert result.status is RunStatus.SUCCESS

    restored = SvmPoly.load(result.run_dir / "checkpoint.pkl")
    features = np.random.default_rng(2025).normal(size=(8, restored.estimator.n_features_in_))
    first = restored.predict_proba(features)
    second = SvmPoly.load(result.run_dir / "checkpoint.pkl").predict_proba(features)
    assert np.array_equal(first, second)
