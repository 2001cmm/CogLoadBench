"""Frozen configuration values."""

from __future__ import annotations

import copy

import pytest

from cogloadbench.config import Config, ConfigurationError, validate_config
from cogloadbench.contracts import InputView


def _mutated(config: Config, mutate) -> Config:
    raw = copy.deepcopy(dict(config.raw))
    mutate(raw)
    return Config(path=config.path, raw=raw, mode="formal")


def test_nine_scenarios_have_unique_ids_and_contiguous_labels(config):
    scenarios = config.scenarios()
    assert len(scenarios) == 9
    assert len(set(scenarios)) == 9
    for scenario_id, scenario in scenarios.items():
        encoded = sorted(set(scenario.label_mapping.values()))
        assert encoded == list(range(scenario.n_classes)), scenario_id
        assert len(scenario.class_names) == scenario.n_classes


def test_observation_window_is_two_seconds_at_128_hz(config):
    preprocessing = config.preprocessing
    assert preprocessing["target_fs"] == 128
    assert preprocessing["window_seconds"] == 2
    assert preprocessing["window_points"] == 256
    assert preprocessing["windows_per_10s_atom"] == 5


def test_every_dataset_resamples_exactly_onto_the_target_rate(config):
    for scenario in config.scenarios().values():
        derived = scenario.original_fs * scenario.resample_up / scenario.resample_down
        assert derived == pytest.approx(128.0), scenario.scenario_id


def test_p2_declares_no_validation_and_both_protocols_use_five_groups(config):
    assert config.protocols["P1"]["groups"] == 5
    assert config.protocols["P2"]["groups"] == 5
    assert config.protocols["P2"]["validation"] is False
    assert config.protocols["P2"]["min_atoms_per_class"] == 5


def test_training_block_matches_the_frozen_table(config):
    training = config.training
    assert training["seed"] == 2025
    assert training["batch_size"] == 32
    assert training["max_epochs"] == 100
    assert training["patience"] == 15
    assert training["gradient_clip_norm"] == 1.0
    assert training["lr_scheduler"] is None


def test_each_model_declares_one_input_view_and_one_frozen_configuration(config):
    """One configuration per model: a list is a search space, except a layer geometry.

    ``hidden_layer_sizes`` and ``fc_widths`` are sequences because a layer stack *is* a
    sequence, not because anything is being searched over. Every other list in ``params``
    would be a candidate grid and is refused in formal mode.
    """

    from cogloadbench.config import STRUCTURAL_SEQUENCE_PARAMS

    for model_id, model in config.models.items():
        InputView(str(model["input_view"]))  # raises if it is neither of the two views
        assert isinstance(model["params"], dict), model_id
        grids = [
            name
            for name, value in model["params"].items()
            if isinstance(value, list) and name not in STRUCTURAL_SEQUENCE_PARAMS
        ]
        assert not grids, f"{model_id} holds candidate grids for {grids}"


def test_formal_mode_rejects_a_candidate_grid(config):
    broken = _mutated(
        config, lambda raw: raw["models"]["Poly-SVM"]["params"].update({"C": [0.1, 1.0, 10.0]})
    )
    with pytest.raises(ConfigurationError, match="candidate list"):
        validate_config(broken, "formal")


def test_formal_mode_rejects_a_temporary_or_smoke_configuration(config):
    broken = _mutated(config, lambda raw: raw["project"].update({"smoke": True}))
    with pytest.raises(ConfigurationError, match="smoke"):
        validate_config(broken, "formal")


def test_a_drifting_frozen_value_is_refused(config):
    broken = _mutated(config, lambda raw: raw["preprocessing"].update({"target_fs": 256}))
    with pytest.raises(ConfigurationError, match="128"):
        validate_config(broken, "formal")

    broken = _mutated(config, lambda raw: raw["preprocessing"]["broadband"].update({"high": 40.0}))
    with pytest.raises(ConfigurationError, match="1-45"):
        validate_config(broken, "formal")


def test_bands_must_stay_ordered_and_non_overlapping(config):
    broken = _mutated(
        config, lambda raw: raw["preprocessing"]["bands"].update({"theta": [3.0, 8.0]})
    )
    with pytest.raises(ConfigurationError):
        validate_config(broken, "formal")
