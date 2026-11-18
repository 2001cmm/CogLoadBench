"""Input-view declarations and adapter shape contracts."""

from __future__ import annotations

import numpy as np
import pytest

from cogloadbench.contracts import ContractError, InputView
from cogloadbench.models.adapters import adapter_ids, get_adapter
from cogloadbench.models.registry import model_specs

#: Table IV freezes each active model's view. All 17 ids are listed,
#: so a view that changes after results exist fails here rather than silently invalidating
#: a cache. Only Bayesian-FC-GCN reads the filter bank. Poly-SVM uses raw broadband
#: windows to preserve the source handcrafted-feature construction.
FROZEN_INPUT_VIEWS = {
    "Poly-SVM": InputView.BROADBAND,
    "Bayesian-FC-GCN": InputView.FILTERBANK,
    "Shrinkage-LDA": InputView.BROADBAND,
    "Random-Forest": InputView.BROADBAND,
    "Topological-FC": InputView.BROADBAND,
    "MLP-Torch": InputView.BROADBAND,
    "ResNet-Feature": InputView.BROADBAND,
    "CLARE-Transformer": InputView.BROADBAND,
    "EEGNet": InputView.BROADBAND,
    "ShallowConvNet": InputView.BROADBAND,
    "Lightweight-1D-CNN": InputView.BROADBAND,
    "EEG-TNet": InputView.BROADBAND,
    "DHPL-Net": InputView.BROADBAND,
    "HINSS-MDM": InputView.BROADBAND,
    "Energy-EoE-MLP": InputView.BROADBAND,
    "EEG-Deformer": InputView.BROADBAND,
    "CAMFT-EEG": InputView.BROADBAND,
}


def test_every_registered_model_declares_its_frozen_input_view(config):
    specs = model_specs(config)
    for model_id, spec in specs.items():
        assert model_id in FROZEN_INPUT_VIEWS, f"{model_id} has no frozen view in the table"
        assert spec.input_view is FROZEN_INPUT_VIEWS[model_id]


def test_a_registered_model_points_at_an_existing_adapter(config):
    for spec in model_specs(config).values():
        assert spec.adapter in adapter_ids()
        assert callable(get_adapter(spec.adapter))


def test_broadband_identity_keeps_the_window_shape():
    data = np.random.default_rng(1).normal(size=(12, 14, 256)).astype(np.float32)
    output = get_adapter("broadband_identity")(data)
    assert output.shape == (12, 14, 256)
    assert np.array_equal(output, data)


def test_band_log_variance_collapses_time_into_band_times_channel():
    data = np.random.default_rng(2).normal(size=(12, 5, 14, 256))
    output = get_adapter("band_log_variance")(data)
    assert output.shape == (12, 70)


def test_adapters_are_deterministic():
    data = np.random.default_rng(3).normal(size=(4, 5, 4, 256))
    adapter = get_adapter("band_log_variance")
    assert np.array_equal(adapter(data), adapter(data))


def test_an_adapter_refuses_the_wrong_view():
    with pytest.raises(ContractError, match=r"\[N, C, T\]"):
        get_adapter("broadband_identity")(np.zeros((4, 5, 14, 256)))
    with pytest.raises(ContractError, match="bands"):
        get_adapter("band_log_variance")(np.zeros((4, 14, 256)))


def test_an_unknown_adapter_id_fails_loudly():
    with pytest.raises(ContractError, match="unknown adapter"):
        get_adapter("does_not_exist")


# --- the adapters added with the 21-model registry ---------------------------------


def test_every_registered_adapter_is_reachable_from_a_model(config):
    """Unused adapters are limited to the explicit historical implementations."""

    used = {spec.adapter for spec in model_specs(config).values()}
    # Preserve provenance for the former RBF and correlation-graph configurations.
    assert set(adapter_ids()) - used == {"band_log_variance", "beta_band_connectivity"}
    assert model_specs(config)["Bayesian-FC-GCN"].adapter == "beta_band_bdeu_v1"
    assert used <= set(adapter_ids())


def test_cldrive_handcrafted_40_returns_forty_values_per_channel():
    data = np.random.default_rng(4).normal(size=(3, 4, 256))
    output = get_adapter("cldrive_handcrafted_40")(data)
    assert output.shape == (3, 4 * 40)
    assert np.isfinite(output).all()


def test_clare_handcrafted_41_keeps_one_token_per_electrode():
    """Token ``c`` must hold channel ``c``'s own features and mix nothing across them."""

    rng = np.random.default_rng(5)
    data = rng.normal(size=(2, 6, 256))
    output = get_adapter("clare_handcrafted_41")(data)
    assert output.shape == (2, 6, 41)
    single = get_adapter("clare_handcrafted_41")(data[:, 2:3])
    assert np.allclose(output[:, 2], single[:, 0], atol=1e-5)


def test_energy_eoe_returns_two_values_per_band_and_channel():
    data = np.random.default_rng(6).normal(size=(3, 7, 256))
    output = get_adapter("energy_eoe_tau2_states3")(data)
    assert output.shape == (3, 2 * 5 * 7)
    assert np.isfinite(output).all()


def test_eeg_tnet_fragments_cut_four_contiguous_half_second_pieces():
    """The paper's 0.5 s fragment is 64 points at 128 Hz, so nothing overlaps or pads."""

    data = np.arange(2 * 3 * 256, dtype=np.float32).reshape(2, 3, 256)
    output = get_adapter("eeg_tnet_fragments_64")(data)
    assert output.shape == (2, 4, 3, 64)
    for fragment in range(4):
        start = fragment * 64
        assert np.array_equal(output[:, fragment], data[:, :, start : start + 64])


def test_beta_band_connectivity_reads_the_beta_band_only():
    """Band index 3 is beta in the frozen bank; changing the other bands must not move it."""

    rng = np.random.default_rng(9)
    data = rng.normal(size=(3, 5, 8, 256)).astype(np.float32)
    output = get_adapter("beta_band_connectivity")(data)
    assert output.shape == (3, 8, 8)
    assert np.allclose(output, output.transpose(0, 2, 1), atol=1e-6)
    assert np.allclose(np.diagonal(output, axis1=1, axis2=2), 0.0)

    altered = data.copy()
    altered[:, [0, 1, 2, 4]] = rng.normal(size=(3, 4, 8, 256))
    assert np.array_equal(get_adapter("beta_band_connectivity")(altered), output)


def test_an_adapter_refuses_a_filterbank_view_where_broadband_is_required():
    for adapter_id in ("cldrive_handcrafted_40", "energy_eoe_tau2_states3"):
        with pytest.raises(ContractError):
            get_adapter(adapter_id)(np.zeros((2, 5, 4, 256)))
    with pytest.raises(ContractError, match="bands"):
        get_adapter("beta_band_connectivity")(np.zeros((2, 4, 256)))
