"""Registry completeness, construction and the formal status gate."""

from __future__ import annotations

import numpy as np
import pytest

from cogloadbench.contracts import ContractError, ImplementationStatus
from cogloadbench.models.registry import (
    FORMAL_STATUS,
    assert_runnable,
    build_model,
    get_model_spec,
    list_models,
    model_specs,
)

#: Table IV freezes exactly these 17 active model ids. The list is spelled
#: out rather than counted so a typo in config.yaml cannot pass by keeping the total at
#: 21, and so the two Koca 2025 files (KNN, XGBoost) can never drift into the main
#: registry: they are not part of the frozen set.
FROZEN_MODEL_IDS = {
    "Poly-SVM",
    "Shrinkage-LDA",
    "Random-Forest",
    "Topological-FC",
    "MLP-Torch",
    "ResNet-Feature",
    "CLARE-Transformer",
    "EEGNet",
    "ShallowConvNet",
    "Lightweight-1D-CNN",
    "EEG-TNet",
    "DHPL-Net",
    "Bayesian-FC-GCN",
    "HINSS-MDM",
    "Energy-EoE-MLP",
    "EEG-Deformer",
    "CAMFT-EEG",
}
FROZEN_MODEL_COUNT = 17

#: The display names the integration contract fixes for the three adapted models.
REQUIRED_DISPLAY_NAMES = {"EEGNet": "EEGNet (Chaturvedi)"}

#: Model ids that must never appear: outside the frozen 21 and barred from the baseline.
EXCLUDED_MODEL_IDS = {"KNN", "XGBoost", "Koca-KNN", "Koca-XGBoost"}


def test_the_registry_is_exactly_the_twenty_one_frozen_ids(config):
    specs = model_specs(config)
    assert set(specs) == FROZEN_MODEL_IDS
    assert len(specs) == FROZEN_MODEL_COUNT
    assert not set(specs) & EXCLUDED_MODEL_IDS


def test_each_spec_carries_one_frozen_configuration_and_its_provenance(config):
    for model_id, spec in model_specs(config).items():
        assert spec.params, model_id
        assert spec.source_reference, model_id
        assert spec.backend in {"sklearn", "torch", "custom"}
        assert spec.model_id == model_id


def test_an_unknown_model_id_fails_loudly(config):
    with pytest.raises(ContractError, match="unknown model"):
        get_model_spec(config, "NotAModel")


def test_list_models_filters_by_implementation_status(config):
    everything = list_models(config)
    registered = list_models(config, ImplementationStatus.REGISTERED)
    assert set(registered) <= set(everything)


@pytest.mark.parametrize(
    "status", [ImplementationStatus.REGISTERED, ImplementationStatus.RUNNABLE]
)
def test_a_formal_run_refuses_a_model_that_is_not_fidelity_verified(config, status):
    """The gate is tested on a synthetic spec so it stays meaningful once every
    registered model has been promoted."""

    import dataclasses

    spec = dataclasses.replace(
        get_model_spec(config, "ShallowConvNet"),
        implementation_status=status,
        unverified_reason="synthetic spec for the gate test",
    )
    assert_runnable(spec, smoke=True)  # smoke mode is always allowed
    with pytest.raises(ContractError, match="admission checks"):
        assert_runnable(spec, smoke=False)


def test_a_verified_model_passes_the_formal_gate(config):
    for spec in model_specs(config).values():
        if spec.implementation_status is FORMAL_STATUS:
            assert_runnable(spec, smoke=False)


def test_a_torch_model_builds_forwards_and_backwards(config):
    torch = pytest.importorskip("torch")
    spec = get_model_spec(config, "EEGNet")
    network = build_model(spec, (14, 256), 3, spec.params)

    batch = torch.randn(4, 14, 256)
    logits = network(batch)
    assert logits.shape == (4, 3)

    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 0]))
    loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in network.parameters()
    )


def test_a_classical_model_produces_a_valid_probability_matrix(config):
    spec = get_model_spec(config, "Poly-SVM")
    model = build_model(spec, (70,), 3, spec.params)

    generator = np.random.default_rng(2025)
    features = np.concatenate(
        [generator.normal(loc=offset, size=(20, 6)) for offset in (0.0, 4.0, 8.0)]
    )
    labels = np.repeat([0, 1, 2], 20)
    model.fit(features, labels, n_classes=3, seed=2025)

    probabilities = model.predict_proba(features)
    assert probabilities.shape == (60, 3)
    assert np.all(probabilities >= 0.0) and np.all(probabilities <= 1.0)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_a_classical_model_reports_state_size_not_a_parameter_count(config):
    spec = get_model_spec(config, "Poly-SVM")
    model = build_model(spec, (6,), 2, spec.params)
    generator = np.random.default_rng(1)
    features = np.concatenate([generator.normal(loc=o, size=(15, 6)) for o in (0.0, 5.0)])
    model.fit(features, np.repeat([0, 1], 15), n_classes=2, seed=2025)

    assert model.parameter_count() == "NA"
    value, definition = model.model_size()
    assert isinstance(value, int) and value > 0
    assert definition == "fitted_numeric_state"


def test_a_classical_checkpoint_reloads_to_identical_predictions(config, tmp_path):
    spec = get_model_spec(config, "Poly-SVM")
    model = build_model(spec, (6,), 2, spec.params)
    generator = np.random.default_rng(4)
    features = np.concatenate([generator.normal(loc=o, size=(15, 6)) for o in (0.0, 5.0)])
    model.fit(features, np.repeat([0, 1], 15), n_classes=2, seed=2025)

    path = model.save(tmp_path / "checkpoint.pkl")
    restored = type(model).load(path)
    assert np.array_equal(model.predict_proba(features), restored.predict_proba(features))


def test_training_data_missing_a_class_is_refused(config):
    spec = get_model_spec(config, "Poly-SVM")
    model = build_model(spec, (6,), 3, spec.params)
    features = np.random.default_rng(9).normal(size=(20, 6))
    with pytest.raises(ContractError, match="covers classes"):
        model.fit(features, np.repeat([0, 1], 10), n_classes=3, seed=2025)


# --- fidelity properties checked against the accepted source reproduction ----------


def test_eegnet_same_padding_preserves_the_temporal_length(config):
    """Keras "same" padding is asymmetric for an even kernel.

    Symmetric padding would add one sample per temporal convolution and silently change
    the classifier input size, so the property is pinned rather than the padding value.
    """

    torch = pytest.importorskip("torch")
    spec = get_model_spec(config, "EEGNet")
    network = build_model(spec, (19, 256), 2, spec.params)

    padded = network.block1[0](torch.zeros(1, 1, 19, 256))
    assert padded.shape[-1] == 256

    spatial_filters = int(spec.params["F1"]) * int(spec.params["D"])
    separable = network.depthwise(torch.zeros(1, spatial_filters, 1, 64))
    assert separable.shape[-1] == 64


def test_eegnet_applies_the_source_dropout(config):
    spec = get_model_spec(config, "EEGNet")
    assert float(spec.params["dropout"]) == 0.5
    assert int(spec.params["F1"]) == 64
    assert int(spec.params["D"]) == 4
    assert int(spec.params["separable_kernel_length"]) == 16


def test_eegnet_max_norm_constraints_clamp_the_documented_layers(config):
    """Depthwise filters are capped at 1.0 and the classifier at 0.25."""

    torch = pytest.importorskip("torch")
    spec = get_model_spec(config, "EEGNet")
    network = build_model(spec, (19, 256), 2, spec.params)

    with torch.no_grad():
        network._depthwise_spatial.weight.mul_(50.0)
        network.classifier.weight.mul_(50.0)
    network.apply_constraints()

    depthwise = network._depthwise_spatial.weight.data
    assert depthwise.view(depthwise.shape[0], -1).norm(dim=1).max().item() <= 1.0 + 1e-6
    assert network.classifier.weight.data.norm(dim=1).max().item() <= 0.25 + 1e-6


def test_a_model_that_declares_constraints_has_them_applied_during_training(config):
    """The trainer must re-impose weight constraints after every optimizer step."""

    torch = pytest.importorskip("torch")
    spec = get_model_spec(config, "EEGNet")
    network = build_model(spec, (4, 256), 2, spec.params)
    assert callable(getattr(network, "apply_constraints", None))

    optimizer = torch.optim.Adam(network.parameters(), lr=0.5)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        logits = network(torch.randn(8, 4, 256))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1] * 4)).backward()
        optimizer.step()
        network.apply_constraints()

    assert network.classifier.weight.data.norm(dim=1).max().item() <= 0.25 + 1e-6


def test_svm_refuses_the_platt_probability_path(config):
    """Disallow Platt calibration because it adds an internal cross-validation search."""

    spec = get_model_spec(config, "Poly-SVM")
    assert "probability" not in spec.params
    with pytest.raises(ContractError, match="probability=False"):
        build_model(spec, (70,), 3, {**spec.params, "probability": True})


def test_svm_uses_the_frozen_unified_configuration(config):
    """The benchmark uses the source polynomial kernel and handcrafted input."""

    spec = get_model_spec(config, "Poly-SVM")
    assert float(spec.params["C"]) == 0.1
    assert spec.params["gamma"] == "scale"
    assert spec.params["class_weight"] is None
    assert spec.adapter == "cldrive_handcrafted_40"
    assert spec.fit_transform == "feature_standardizer"
    model = build_model(spec, (160,), 3)
    assert model.params["kernel"] == "poly"
    assert model.params["degree"] == 3
    assert model.params["coef0"] == 0.0
    assert spec.params["decision_function_shape"] == "ovr"
    assert float(spec.params["softmax_temperature"]) == 1.0
    assert "Polynomial" in spec.adaptation_note
    # And it must not be presented as a faithful migration of that script.
    assert spec.implementation_status is not FORMAL_STATUS
    assert "fold indices" in spec.unverified_reason

# --- the 21-model integration contract --------------------------------------------


def test_every_model_carries_both_reference_fields_and_an_evidence_tier(config):
    """The portable ledger identifies optional external source files explicitly."""

    from pathlib import Path

    for model_id, spec in model_specs(config).items():
        assert spec.reproduction_reference, model_id
        reference = Path(spec.reproduction_reference)
        assert not reference.is_absolute(), model_id
        assert reference.parts[0] == "external_reproductions", model_id
        assert spec.source_reference, model_id
        # A source reference may name the paper, but it may never stand in for the
        # reproduction reference.
        assert spec.source_reference != spec.reproduction_reference, model_id
        assert spec.evidence_tier is not None, model_id
        assert spec.adaptation_note.strip(), model_id


def test_reproduction_references_resolve_in_explicit_mount(config, reproduction_root):
    from pathlib import Path

    for model_id, spec in model_specs(config).items():
        relative = Path(spec.reproduction_reference)
        assert (reproduction_root / Path(*relative.parts[1:])).is_file(), model_id


def test_every_reproduction_reference_is_one_of_the_frozen_single_files(config):
    """The 17 entries point at one supplied single-file implementation each."""

    from pathlib import Path

    references = [Path(spec.reproduction_reference) for spec in model_specs(config).values()]
    assert len({str(path) for path in references}) == FROZEN_MODEL_COUNT
    for path in references:
        assert path.parent.name in {
            "paper_faithful_single_file_models", "paper_faithful_single_file_results"
        }, path
        assert "koca2025" not in path.name, path


def test_the_frozen_display_names_are_set_and_unique(config):
    specs = model_specs(config)
    for model_id, expected in REQUIRED_DISPLAY_NAMES.items():
        assert specs[model_id].display_name == expected
    names = [spec.display_name for spec in specs.values()]
    assert len(names) == len(set(names))


def test_energy_eoe_keeps_its_two_second_adaptation_disclosed(config):
    spec = get_model_spec(config, "Energy-EoE-MLP")
    assert "2 s" in spec.adaptation_note


def test_a_model_below_fidelity_verified_states_why(config):
    for model_id, spec in model_specs(config).items():
        if spec.implementation_status is FORMAL_STATUS:
            assert not spec.unverified_reason, f"{model_id} is accepted but carries a reason"
        else:
            assert len(spec.unverified_reason.strip()) > 40, model_id


def test_the_formal_gate_is_default_deny_with_only_an_explicit_exemption(config):
    """Formal execution requires verified status or an explicit exemption."""

    exempt = []
    for model_id, spec in model_specs(config).items():
        if spec.implementation_status is FORMAL_STATUS:
            assert_runnable(spec, smoke=False)
        elif spec.formal_exemption.strip():
            assert_runnable(spec, smoke=False)
            exempt.append(model_id)
        else:
            with pytest.raises(ContractError, match="formal_exemption"):
                assert_runnable(spec, smoke=False)
        assert_runnable(spec, smoke=True)
    # Kept explicit: exemptions may change only through a reviewed project decision.
    assert exempt == [
        "Poly-SVM", "Topological-FC", "MLP-Torch", "Energy-EoE-MLP", "EEGNet",
        "DHPL-Net", "Bayesian-FC-GCN", "EEG-Deformer", "CAMFT-EEG",
    ]


def test_an_exemption_must_explain_itself_and_cannot_decorate_an_accepted_model(config):
    import dataclasses

    spec = get_model_spec(config, "Poly-SVM")
    assert len(spec.formal_exemption.strip()) >= 40
    assert "replacement" in spec.formal_exemption

    with pytest.raises(ContractError, match="in full"):
        dataclasses.replace(spec, formal_exemption="because")
    with pytest.raises(ContractError, match="dead text"):
        dataclasses.replace(
            get_model_spec(config, "ShallowConvNet"),
            formal_exemption="an accepted model has nothing to be exempt from, so this is dead",
        )


def test_multiwindow_models_declare_their_atom_requirements(config):
    specs = model_specs(config)
    assert specs["EEG-Deformer"].min_windows_per_atom == 2
    assert specs["CAMFT-EEG"].min_windows_per_atom == 4
    assert specs["DHPL-Net"].min_windows_per_atom == 5


def test_no_table_iv_model_uses_an_unreported_channel_floor(config):
    assert all(spec.min_channels == 1 for spec in model_specs(config).values())


def test_models_that_standardize_features_declare_the_fitted_hook(config):
    """A feature-space transform must be a declared hook, never hidden in an adapter."""

    expected = {
        "Poly-SVM",
        "Shrinkage-LDA",
        "Random-Forest",
        "Topological-FC",
        "MLP-Torch",
        "ResNet-Feature",
        "CLARE-Transformer",
        "Energy-EoE-MLP",
        "DHPL-Net",
        "CAMFT-EEG",
    }
    specs = model_specs(config)
    declared = {
        model_id for model_id, spec in specs.items() if spec.fit_transform != "identity"
    }
    assert declared == expected
    for spec in specs.values():
        assert spec.fit_transform in {"identity", "feature_standardizer"}


def test_energy_eoe_refuses_a_configuration_outside_the_paper_grid(config):
    spec = get_model_spec(config, "Energy-EoE-MLP")
    build_model(spec, (190,), 2, spec.params)  # the frozen point builds
    with pytest.raises(ContractError, match="outside the paper"):
        build_model(spec, (190,), 2, {**spec.params, "activation": "logistic"})


def test_hinss_mdm_probabilities_reproduce_the_minimum_distance_decision(config):
    """The softmax only reads the distances the paper's rule already computes."""

    spec = get_model_spec(config, "HINSS-MDM")
    model = build_model(spec, (6, 256), 3, spec.params)
    generator = np.random.default_rng(31)
    signals = np.concatenate(
        [generator.normal(scale=scale, size=(12, 6, 256)) for scale in (1.0, 3.0, 9.0)]
    )
    labels = np.repeat([0, 1, 2], 12)
    model.fit(signals, labels, n_classes=3, seed=2025)

    covariances, _ = model._covariance_matrices(signals, fit=False)
    probabilities = model.predict_proba(signals)
    distances = model.classifier.transform(covariances)
    assert np.array_equal(probabilities.argmax(axis=1), distances.argmin(axis=1))
    assert np.array_equal(probabilities.argmax(axis=1), model.classifier.predict(covariances))


def test_hinss_mdm_regularizes_average_referenced_rank_deficiency(config):
    """Average reference removes one channel rank but MDM still needs strict SPD input."""

    spec = get_model_spec(config, "HINSS-MDM")
    model = build_model(spec, (12, 256), 3, spec.params)
    generator = np.random.default_rng(2026)
    signals = generator.normal(size=(36, 12, 256))
    signals -= signals.mean(axis=1, keepdims=True)
    labels = np.repeat([0, 1, 2], 12)

    report = model.fit(signals, labels, n_classes=3, seed=2025)
    probabilities = model.predict_proba(signals)

    assert report["n_regularized_train_covariances"] == len(signals)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
