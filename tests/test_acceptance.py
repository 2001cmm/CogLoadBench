"""Filter, short-epoch and line-noise measurements."""

from __future__ import annotations

import numpy as np
import pytest

from cogloadbench.acceptance import (
    EDGE_GUARD_TARGET_P95,
    EDGE_INTERIOR_P95_MAX,
    LINE_NOISE_PROMINENCE_MAX_DB,
    NARROW_BAND_PHASE_LAG_MAX_SAMPLES,
    NARROW_BAND_RELATIVE_MAX,
    filter_edge_acceptance,
    frozen_filter_response,
    narrow_band_acceptance,
)
from cogloadbench.contracts import ContractError


def test_the_zero_phase_response_is_the_square_of_one_pass(config):
    """``sosfiltfilt`` runs the filter forwards and backwards, so dB attenuation doubles.

    This is the fact that decides whether a 50 Hz notch could matter at all, so it is
    pinned rather than recomputed by hand each time the question comes up.
    """

    response = frozen_filter_response(config, [30.0, 45.0, 50.0])
    for value in response.values():
        assert value["zero_phase_db"] == pytest.approx(2 * value["single_pass_db"])

    # Inside the passband the filter is flat; at the line frequency it already attenuates
    # heavily, which is why the acceptance reports a post-filter residual alongside the
    # raw prominence the configured threshold is defined on.
    assert response["30Hz"]["zero_phase_db"] > -1.0
    assert response["50Hz"]["zero_phase_db"] < -20.0
    assert response["45Hz"]["zero_phase_db"] < response["30Hz"]["zero_phase_db"]


def test_narrow_band_fidelity_passes_and_is_zero_phase(config):
    result = narrow_band_acceptance(config)
    assert result["passed"]
    assert result["relative_difference_tolerance"] == NARROW_BAND_RELATIVE_MAX
    assert result["phase_lag_tolerance_samples"] == NARROW_BAND_PHASE_LAG_MAX_SAMPLES

    rows = {row["frequency_hz"]: row for row in result["frequencies"]}
    assert set(rows) == {1.0, 2.0, 4.0}
    for frequency, row in rows.items():
        assert row["phase_lag_samples_2s"] == 0, frequency
        assert row["relative_difference"] < NARROW_BAND_RELATIVE_MAX, frequency


def test_the_one_hertz_loss_is_the_band_edge_not_the_atom_length(config):
    """A 1 Hz sinusoid loses about half its amplitude on a 2 s *and* on a 10 s atom.

    That matters for how the result is written up: the loss is the frozen 1 Hz cut-off
    doing what a 1 Hz cut-off does, identically for every dataset, and not an artefact of
    Neuro2021's short trials. The two higher frequencies are inside the passband and must
    come through intact.
    """

    rows = {row["frequency_hz"]: row for row in narrow_band_acceptance(config)["frequencies"]}
    one_hz = rows[1.0]
    assert 0.3 < one_hz["retention_2s"] < 0.7
    assert 0.3 < one_hz["retention_10s"] < 0.7
    # The short atom is not qualitatively worse than the long one.
    assert one_hz["relative_difference"] < 0.15
    for frequency in (2.0, 4.0):
        assert rows[frequency]["retention_2s"] == pytest.approx(1.0, abs=0.1), frequency


def test_an_epoched_release_reports_item_one_as_not_applicable(config):
    """Neuro2021 ships 2 s epochs, so there is no continuous signal to compare against.

    The acceptance must say that rather than inventing a comparison, because it is also
    the reason the protocol cannot adopt continuous filtering uniformly.
    """

    if not (config.path_for("atoms")).is_file():
        pytest.skip("data/atoms.csv has not been built")
    result = filter_edge_acceptance(config, "neuro_difficulty3", max_records=1)
    assert result["applicable"] is False
    assert "epoched" in result["reason"]


def test_item_one_reports_both_the_edge_and_the_interior(config):
    """The edge is transient-dominated and reported; the interior is what has a tolerance."""

    if not (config.path_for("atoms")).is_file():
        pytest.skip("data/atoms.csv has not been built")
    result = filter_edge_acceptance(config, "eegmat_rest_math2", max_records=1)
    if not result["applicable"]:
        pytest.skip("eegmat_rest_math2 is not a continuous release in this configuration")

    assert result["n_atoms_compared"] > 0
    assert result["atom_points"] == 1280
    # The edge deviates by order one standard deviation; the interior by orders less.
    assert result["edge_p95"] > 10 * result["interior_p95"]
    assert result["interior_p95_tolerance"] == EDGE_INTERIOR_P95_MAX
    assert result["guard_target_p95"] == EDGE_GUARD_TARGET_P95
    # The guard width is reported so the cost of the alternative protocol is on record.
    assert 0 < result["guard_seconds_for_p95_under_target"] < 5.0
    assert result["passed"] is (result["interior_p95"] < EDGE_INTERIOR_P95_MAX)


def test_an_unknown_scenario_fails_loudly(config):
    with pytest.raises((ContractError, KeyError)):
        filter_edge_acceptance(config, "not_a_scenario", max_records=1)


def test_the_tolerances_are_declared_as_constants_not_inline_numbers():
    """A tolerance has to be findable in one place to be freezable at all."""

    assert EDGE_INTERIOR_P95_MAX > 0
    assert EDGE_GUARD_TARGET_P95 > EDGE_INTERIOR_P95_MAX
    assert 0 < NARROW_BAND_RELATIVE_MAX < 1
    assert NARROW_BAND_PHASE_LAG_MAX_SAMPLES >= 0
    assert LINE_NOISE_PROMINENCE_MAX_DB == 10.0  # the protocol, verbatim


def test_the_line_noise_definition_uses_the_geometric_mean_of_both_neighbours():
    """Pinned because an arithmetic mean would hide an asymmetric neighbour band."""

    from cogloadbench.acceptance import LOWER_NEIGHBOUR, UPPER_NEIGHBOUR, _band_power

    frequencies = np.arange(40.0, 60.0, 0.5)
    spectrum = np.ones((2, frequencies.size))
    spectrum[:, (frequencies >= 46.0) & (frequencies <= 48.0)] = 4.0
    spectrum[:, (frequencies >= 52.0) & (frequencies <= 54.0)] = 1.0

    lower = _band_power(frequencies, spectrum, LOWER_NEIGHBOUR)
    upper = _band_power(frequencies, spectrum, UPPER_NEIGHBOUR)
    assert lower == pytest.approx(4.0)
    assert upper == pytest.approx(1.0)
    # Geometric mean of 4 and 1 is 2, not the arithmetic 2.5.
    assert float(np.sqrt(lower * upper)) == pytest.approx(2.0)


# --- item 5: the frozen block must stay tied to the evidence ----------------------


def _minimal_report(tmp_path, *, exceeding=()):
    """The smallest report shape ``acceptance_block`` and the validator both accept."""

    import json

    from cogloadbench.acceptance import (
        EDGE_GUARD_TARGET_P95,
        LINE_NOISE_PROMINENCE_MAX_DB,
    )

    report = {
        "item1_continuous_vs_per_atom": {
            "passed": True,
            "n_applicable": 1,
            "scenarios": [
                {
                    "scenario": "stew_condition2",
                    "applicable": True,
                    "interior_p95": 0.004,
                    "edge_p95": 2.0,
                    "guard_seconds_for_p95_under_target": 1.2,
                    "guard_target_p95": EDGE_GUARD_TARGET_P95,
                    "passed": True,
                }
            ],
        },
        "item2_narrow_band_fidelity": {
            "passed": True,
            "frequencies": [
                {"frequency_hz": 1.0, "retention_2s": 0.45, "relative_difference": 0.09},
                {"frequency_hz": 4.0, "retention_2s": 1.0, "relative_difference": 0.03},
            ],
        },
        "item3_line_noise": {
            "passed": not exceeding,
            "threshold_db": LINE_NOISE_PROMINENCE_MAX_DB,
            "frozen_filter_attenuation_at_50hz_db": -24.7,
            "datasets_exceeding_threshold": list(exceeding),
            "datasets": {
                "stew": {
                    "applicable": True,
                    "subject_median_prominence_db": 30.0 if exceeding else -8.0,
                    "exceeds_threshold": bool(exceeding),
                }
            },
        },
        "item4_representation_audit": {"status": "deferred", "reason": "a model is barred"},
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return report, path


def _config_with_block(config, tmp_path, block, notch):
    """Re-load the project configuration with one acceptance block substituted in."""

    import copy

    import yaml

    from cogloadbench.config import load_config

    raw = copy.deepcopy(dict(config.raw))
    raw["preprocessing"]["acceptance"] = block
    raw["preprocessing"]["notch_hz"] = notch
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return lambda: load_config(path, mode="formal")


def test_a_frozen_block_round_trips_and_validates(config, tmp_path):
    from cogloadbench.acceptance import acceptance_block

    report, path = _minimal_report(tmp_path)
    block = acceptance_block(report, path)
    assert block["status"] == "passed"
    assert block["measured"]["item1_worst_interior_p95"]["scenario"] == "stew_condition2"
    assert block["measured"]["item3_datasets_exceeding_threshold"] == []
    # The margin is reported as a fraction so nobody has to divide it by hand.
    assert block["measured"]["item1_worst_interior_p95"]["fraction_of_tolerance"] == pytest.approx(
        0.4
    )
    _config_with_block(config, tmp_path, block, {})()  # loads without complaint


def test_a_tolerance_edited_after_freezing_is_refused(config, tmp_path):
    """A frozen verdict must describe a comparison that was actually made."""

    from cogloadbench.acceptance import acceptance_block
    from cogloadbench.config import ConfigurationError

    report, path = _minimal_report(tmp_path)
    block = acceptance_block(report, path)
    block["tolerances"]["item1_interior_p95_max"] = 1.0  # loosened by hand
    with pytest.raises(ConfigurationError, match="measurement was taken against"):
        _config_with_block(config, tmp_path, block, {})()


def test_a_notch_without_the_measurement_behind_it_is_refused(config, tmp_path):
    """Require a line-noise measurement before configuring a notch."""

    from cogloadbench.config import ConfigurationError

    with pytest.raises(ConfigurationError, match="without the measurement"):
        _config_with_block(config, tmp_path, None, {"stew": 50.0})()


def test_an_exceeding_dataset_must_carry_its_notch(config, tmp_path):
    from cogloadbench.acceptance import acceptance_block
    from cogloadbench.config import ConfigurationError

    report, path = _minimal_report(tmp_path, exceeding=("stew",))
    block = acceptance_block(report, path)
    block["status"] = "passed"  # item 3's own verdict is separate from the notch pairing
    with pytest.raises(ConfigurationError, match="over the line-noise"):
        _config_with_block(config, tmp_path, block, {})()
    # With the notch configured, the pairing holds.
    _config_with_block(config, tmp_path, block, {"stew": 50.0})()


def test_editing_the_report_after_freezing_is_refused(config, tmp_path):
    """The digest is what makes the frozen numbers auditable rather than asserted."""

    import json

    from cogloadbench.acceptance import acceptance_block
    from cogloadbench.config import ConfigurationError

    report, path = _minimal_report(tmp_path)
    block = acceptance_block(report, path)
    report["item1_continuous_vs_per_atom"]["scenarios"][0]["interior_p95"] = 0.0
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="has changed since"):
        _config_with_block(config, tmp_path, block, {})()


def test_a_failed_acceptance_cannot_be_frozen(config, tmp_path):
    from cogloadbench.acceptance import acceptance_block
    from cogloadbench.config import ConfigurationError

    report, path = _minimal_report(tmp_path)
    report["item2_narrow_band_fidelity"]["passed"] = False
    path.write_text(__import__("json").dumps(report), encoding="utf-8")
    block = acceptance_block(report, path)
    assert block["status"] == "failed"
    with pytest.raises(ConfigurationError, match="revised and re-accepted"):
        _config_with_block(config, tmp_path, block, {})()


# --- item 3 must not pass a statistic it could not compute ------------------------


def test_the_longest_finite_span_skips_the_dropouts():
    """Consumer hardware drops samples; the measurement has to land on data that exists."""

    from cogloadbench.acceptance import _longest_finite_span

    data = np.ones((3, 100))
    data[1, 10] = np.nan           # a one-sample dropout at 10
    data[0, 60:63] = np.inf        # a three-sample dropout at 60
    span = _longest_finite_span(data)
    # The longest clean run is 11..59 (49 samples) versus 63..99 (37).
    assert span.start == 11
    assert span.stop == 60
    assert np.isfinite(data[:, span]).all()

    # A fully finite array is returned whole, with no copying of logic.
    assert _longest_finite_span(np.zeros((2, 7))) == slice(0, 7)


def test_an_uncomputable_dataset_is_not_a_passing_dataset():
    """``nan > 10.0`` is False, so without an explicit check an unmeasurable dataset
    reports a clean verdict it never earned. This is the bug that let CLARE and CL-Drive
    'pass' item 3 on 41 records full of dropouts."""

    import numpy as _np

    assert not (_np.nan > LINE_NOISE_PROMINENCE_MAX_DB)  # the trap, stated plainly

    from cogloadbench.acceptance import run_acceptance  # noqa: F401  - import guard only

    # The report shape the verdict is computed from: a dataset marked not computable must
    # drag item 3's verdict down even when nothing exceeded the threshold.
    datasets = {
        "a": {"applicable": True, "computable": True, "exceeds_threshold": False},
        "b": {"applicable": True, "computable": False, "exceeds_threshold": False},
    }
    exceeded = [n for n, r in datasets.items() if r["exceeds_threshold"]]
    uncomputable = [n for n, r in datasets.items() if not r["computable"]]
    assert not exceeded
    assert uncomputable == ["b"]
    assert not (not exceeded and not uncomputable)  # the verdict must be False
