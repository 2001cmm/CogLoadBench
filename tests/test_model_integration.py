"""The 21-model integration contract: every model builds, adapts, forwards and learns."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from cogloadbench.contracts import ContractError, EvidenceTier, ImplementationStatus, InputView
from cogloadbench.models.adapters import get_adapter
from cogloadbench.models.registry import build_model, model_specs

#: The real montage sizes across the six datasets, with the class count each comes with.
#: The montage sizes exercised by the active Table IV models.
MONTAGES = (
    ("cldrive_clare", 4, 3),
    ("stew", 14, 2),
    ("eegmat", 19, 2),
    ("cogbci_neuro", 62, 3),
)

N_WINDOWS = 24
WINDOW_POINTS = 256

#: Where the accepted single-file reproductions and their feature extractors live. The
#: equivalence tests below skip rather than fail if the tree is not mounted, because the
#: framework must stay testable on its own.


def _synthetic(view: InputView, n_channels: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shape = (
        (N_WINDOWS, n_channels, WINDOW_POINTS)
        if view is InputView.BROADBAND
        else (N_WINDOWS, 5, n_channels, WINDOW_POINTS)
    )
    return rng.normal(size=shape).astype(np.float32)


def _balanced_labels(n_classes: int) -> np.ndarray:
    return np.tile(np.arange(n_classes), N_WINDOWS // n_classes + 1)[:N_WINDOWS]


def _model_ids(config) -> list[str]:
    return sorted(model_specs(config))


# ---------------------------------------------------------------------------
# construction, adaptation, forward, backward
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("montage", MONTAGES, ids=[row[0] for row in MONTAGES])
def test_every_model_builds_adapts_and_learns_on_every_montage(config, montage):
    """One pass for single-window models; multi-window models have a dedicated test."""

    _, n_channels, n_classes = montage
    torch = pytest.importorskip("torch")
    labels = _balanced_labels(n_classes)

    for index, model_id in enumerate(_model_ids(config)):
        spec = model_specs(config)[model_id]
        if n_channels < spec.min_channels:
            # Not a failure: the architecture has no valid configuration here, and the
            # plan marks these jobs PNA instead of running them.
            continue
        if spec.collate_fn != "default":
            continue
        adapted = get_adapter(spec.adapter)(_synthetic(spec.input_view, n_channels, 2025 + index))
        assert adapted.shape[0] == N_WINDOWS, model_id
        assert np.isfinite(adapted).all(), model_id
        shape = tuple(adapted.shape[1:])

        if spec.backend == "torch":
            network = build_model(spec, shape, n_classes, spec.params)
            logits = network(torch.from_numpy(np.ascontiguousarray(adapted)))
            assert logits.shape == (N_WINDOWS, n_classes), model_id

            torch.nn.functional.cross_entropy(
                logits, torch.from_numpy(labels.astype(np.int64))
            ).backward()
            gradients = [
                parameter.grad
                for parameter in network.parameters()
                if parameter.requires_grad and parameter.grad is not None
            ]
            assert gradients, f"{model_id}: no gradient reached any parameter"
            assert all(bool(torch.isfinite(g).all()) for g in gradients), model_id
        else:
            model = build_model(spec, shape, n_classes, spec.params)
            summary = model.fit(adapted, labels, n_classes=n_classes, seed=2025)
            assert summary["n_train_windows"] == N_WINDOWS, model_id

            probabilities = model.predict_proba(adapted)
            assert probabilities.shape == (N_WINDOWS, n_classes), model_id
            assert np.allclose(probabilities.sum(axis=1), 1.0), model_id
            assert model.parameter_count() == "NA", model_id
            size, definition = model.model_size()
            assert isinstance(size, int) and size > 0, model_id
            assert definition, model_id


def test_table_iv_multiwindow_models_build_forward_and_learn(config):
    torch = pytest.importorskip("torch")
    specs = model_specs(config)
    rng = np.random.default_rng(44)

    topological = specs["Topological-FC"]
    topo_x = get_adapter(topological.adapter)(
        rng.normal(size=(12, 14, 512)).astype(np.float32)
    )
    topo = build_model(topological, topo_x.shape[1:], 2, topological.params)
    labels = np.tile([0, 1], 6)
    topo.fit(topo_x, labels, n_classes=2, seed=2025)
    assert topo.predict_proba(topo_x).shape == (12, 2)

    dhpl = specs["DHPL-Net"]
    dhpl_x = get_adapter(dhpl.adapter)(
        rng.normal(size=(10, 14, 256)).astype(np.float32)
    ).reshape(2, 5, 14, 9)
    dhpl_network = build_model(dhpl, dhpl_x.shape[1:], 2, dhpl.params,
                               channel_names=config.scenario("stew_condition2").channels)
    dhpl_logits = dhpl_network(torch.from_numpy(dhpl_x))
    assert dhpl_logits.shape == (2, 2)
    dhpl_logits.sum().backward()

    deformer = specs["EEG-Deformer"]
    deformer_x = rng.normal(size=(2, 19, 512)).astype(np.float32)
    deformer_network = build_model(deformer, deformer_x.shape[1:], 2, deformer.params)
    deformer_logits = deformer_network(torch.from_numpy(deformer_x))
    assert deformer_logits.shape == (2, 2)
    deformer_logits.sum().backward()

    camft = specs["CAMFT-EEG"]
    camft_x = get_adapter(camft.adapter)(
        rng.normal(size=(8, 14, 256)).astype(np.float32)
    ).reshape(2, 4, 2, 70)
    camft_network = build_model(camft, camft_x.shape[1:], 2, camft.params)
    camft_logits = camft_network(torch.from_numpy(camft_x))
    assert camft_logits.shape == (2, 2)
    camft_logits.sum().backward()


def test_training_drops_only_a_singleton_tail_batch():
    from cogloadbench.train import _drops_singleton_tail

    assert _drops_singleton_tail(65, 32)
    assert not _drops_singleton_tail(64, 32)
    assert not _drops_singleton_tail(66, 32)
    assert not _drops_singleton_tail(1, 32)


def test_a_classical_checkpoint_reloads_to_identical_predictions(config):
    """Every classical wrapper, not only Poly-SVM, must round-trip exactly."""

    import tempfile

    classical = [
        model_id
        for model_id, spec in model_specs(config).items()
        if spec.backend in {"sklearn", "custom"}
    ]
    assert len(classical) >= 5
    for model_id in classical:
        spec = model_specs(config)[model_id]
        adapted = get_adapter(spec.adapter)(_synthetic(spec.input_view, 8, 11))
        labels = _balanced_labels(2)
        model = build_model(spec, tuple(adapted.shape[1:]), 2, spec.params)
        model.fit(adapted, labels, n_classes=2, seed=2025)
        with tempfile.TemporaryDirectory() as directory:
            path = model.save(Path(directory) / "checkpoint.pkl")
            restored = type(model).load(path)
            assert np.array_equal(
                model.predict_proba(adapted), restored.predict_proba(adapted)
            ), model_id


# ---------------------------------------------------------------------------
# the handcrafted extractors against their source files
# ---------------------------------------------------------------------------


def _load_source_module(root: Path, folder: str, module: str):
    directory = root / folder
    if not directory.is_dir():
        pytest.skip(f"the accepted-reproduction tree is not mounted at {directory}")
    sys.path.insert(0, str(directory))
    try:
        return __import__(module)
    finally:
        sys.path.pop(0)


def test_the_cldrive_vector_matches_its_source_extractor_exactly(reproduction_root):
    """The CL-Drive models have no architecture apart from this vector, so it has to be
    the paper's own 40 values per channel and not a stand-in."""

    source = _load_source_module(reproduction_root, "CLDrive_EEG_original_model", "cldrive_features")
    from cogloadbench.handcrafted import handcrafted_window_features

    rng = np.random.default_rng(7)
    for _ in range(3):
        segment = rng.normal(size=(4, WINDOW_POINTS))
        mine = handcrafted_window_features(segment[None], 128.0, "cldrive")[0]
        theirs = source.extract_eeg_features(segment, fs=128)
        assert mine.shape == (160,)
        assert np.array_equal(mine, theirs)


def test_the_clare_vector_matches_its_source_extractor_exactly(reproduction_root):
    source = _load_source_module(reproduction_root, "CLARE_EEG_original_model", "clare_features")
    from cogloadbench.handcrafted import handcrafted_window_features

    rng = np.random.default_rng(8)
    for _ in range(3):
        segment = rng.normal(size=(4, WINDOW_POINTS))
        mine = handcrafted_window_features(segment[None], 128.0, "clare")[0]
        theirs = source.extract_eeg_features(segment, fs=128)
        assert mine.shape == (164,)
        assert np.array_equal(mine, theirs)


def test_the_energy_eoe_vector_matches_its_source_extractor(reproduction_root):
    """float32 rounding only: the source returns float64, the adapter returns float32."""

    source = _load_source_module(reproduction_root, "paper_faithful_single_file_models", "eegmat_energy_eoe_mlp")
    from cogloadbench.handcrafted import energy_eoe_features

    rng = np.random.default_rng(9)
    segment = rng.normal(size=(19, WINDOW_POINTS))
    mine = energy_eoe_features(segment[None], 128.0, tau=2, state_count=3)[0]
    theirs = source.extract_features(segment, 128.0, tau=2, state_count=3)
    assert mine.shape == (190,)
    assert np.allclose(mine, theirs, rtol=1e-5, atol=0.0)


def test_the_two_second_window_is_why_energy_eoe_keeps_its_suffix():
    """At 2 s the delta band holds six bins, which only just admits two EoE windows.

    This is the concrete reason the model is named ``-2s``: one step narrower and the
    paper's own formula has nothing to compute.
    """

    from cogloadbench.handcrafted import entropy_of_entropy

    assert entropy_of_entropy(np.linspace(0.0, 1.0, 6), tau=2, state_count=3) >= 0.0
    with pytest.raises(ContractError, match="two windows"):
        entropy_of_entropy(np.linspace(0.0, 1.0, 3), tau=2, state_count=3)


# ---------------------------------------------------------------------------
# the substituted operators must be numerically identical
# ---------------------------------------------------------------------------


def test_the_eeg_tnet_deterministic_pooling_substitution_is_bit_identical():

    torch = pytest.importorskip("torch")
    from torch import nn

    from cogloadbench.models.backbones.eeg_tnet import TemporalAvgPool3d

    generator = torch.Generator().manual_seed(7)
    reference = nn.AvgPool3d((1, 1, 4), (1, 1, 4))
    for width in (64, 16):
        volume = torch.randn(5, 16, 4, 1, width, generator=generator)
        assert torch.equal(TemporalAvgPool3d(4)(volume), reference(volume))


def test_shallow_convnet_exposes_the_hook_the_trainer_calls(config):
    """The source names its max-norm step ``constrain``; the trainer calls
    ``apply_constraints``, so the rename has to actually clamp."""

    torch = pytest.importorskip("torch")
    spec = model_specs(config)["ShallowConvNet"]
    network = build_model(spec, (19, 256), 2, spec.params)
    assert callable(getattr(network, "apply_constraints", None))

    with torch.no_grad():
        network.features[1].weight.mul_(50.0)
        network.classifier.weight.mul_(50.0)
    network.apply_constraints()

    spatial = network.features[1].weight.data
    assert spatial.view(spatial.shape[0], -1).norm(dim=1).max().item() <= 2.0 + 1e-5
    assert network.classifier.weight.data.norm(dim=1).max().item() <= 0.5 + 1e-5


# ---------------------------------------------------------------------------
# leakage protection around the fitted feature transform
# ---------------------------------------------------------------------------


def test_the_feature_standardizer_reads_the_training_role_only(config):
    """Changing test features must not change standardized training features."""

    from cogloadbench.contracts import Role
    from cogloadbench.train import _apply_fit_transform

    spec = model_specs(config)["Random-Forest"]
    rng = np.random.default_rng(17)
    train = rng.normal(size=(30, 12)).astype(np.float32)
    test = rng.normal(loc=50.0, scale=9.0, size=(10, 12)).astype(np.float32)

    first, info = _apply_fit_transform(spec, {Role.TRAIN: train, Role.TEST: test}, config)
    assert info["fit_transform_fitted_on"] == "train"
    assert np.allclose(first[Role.TRAIN].mean(axis=0), 0.0, atol=1e-5)
    # The test role is transformed by the training statistics, so it is *not* centred.
    assert np.abs(first[Role.TEST].mean()) > 1.0

    shifted = test + 1000.0
    second, _ = _apply_fit_transform(spec, {Role.TRAIN: train, Role.TEST: shifted}, config)
    assert np.array_equal(first[Role.TRAIN], second[Role.TRAIN])


def test_the_identity_transform_touches_nothing(config):
    from cogloadbench.contracts import Role
    from cogloadbench.train import _apply_fit_transform

    spec = model_specs(config)["EEGNet"]
    data = np.random.default_rng(19).normal(size=(8, 4, 256)).astype(np.float32)
    result, info = _apply_fit_transform(spec, {Role.TRAIN: data}, config)
    assert info == {}
    assert result[Role.TRAIN] is data


def test_an_unregistered_fit_transform_fails_loudly(config):
    import dataclasses

    from cogloadbench.contracts import Role
    from cogloadbench.train import _apply_fit_transform

    spec = dataclasses.replace(model_specs(config)["EEGNet"], fit_transform="whitening")
    data = np.zeros((4, 4, 256), dtype=np.float32)
    with pytest.raises(ContractError, match="is not registered"):
        _apply_fit_transform(spec, {Role.TRAIN: data}, config)


# ---------------------------------------------------------------------------
# the ledger itself
# ---------------------------------------------------------------------------


def test_the_evidence_tiers_match_the_frozen_assignment(config):
    """The tier describes provenance strength and is set by the integration contract,
    not by how a model scores."""

    expected_high = {"Random-Forest", "HINSS-MDM"}
    expected_adapted = {"Topological-FC", "DHPL-Net", "EEG-Deformer", "CAMFT-EEG"}
    specs = model_specs(config)
    high = {m for m, s in specs.items() if s.evidence_tier is EvidenceTier.HIGH_CONFIDENCE}
    adapted = {m for m, s in specs.items() if s.evidence_tier is EvidenceTier.BENCHMARK_ADAPTED}
    assert high == expected_high
    assert adapted == expected_adapted
    for model_id in adapted:
        assert (
            "adapt" in specs[model_id].adaptation_note.lower()
            or specs[model_id].unverified_reason
        )


def test_the_status_ledger_is_explicit_about_what_is_accepted(config):
    specs = model_specs(config)
    verified = sorted(
        m
        for m, s in specs.items()
        if s.implementation_status is ImplementationStatus.FIDELITY_VERIFIED
    )
    assert verified == [
        "CLARE-Transformer",
        "EEG-TNet",
        "HINSS-MDM",
        "Lightweight-1D-CNN",
        "Random-Forest",
        "ResNet-Feature",
        "ShallowConvNet",
        "Shrinkage-LDA",
    ]
    # No model may sit at `registered`: each one has passed a single-fold smoke run.
    assert not [
        m for m, s in specs.items() if s.implementation_status is ImplementationStatus.REGISTERED
    ]


# ---------------------------------------------------------------------------
# the raw-view rule and the adapted-feature cache
# ---------------------------------------------------------------------------


def test_the_handcrafted_adapters_are_exactly_the_raw_view_set():
    """Raw-view membership is a property of the extractor, not a per-model preference."""

    from cogloadbench.models.adapters import RAW_VIEW_ADAPTERS, adapter_ids, consumes_raw_view

    assert set(RAW_VIEW_ADAPTERS) == {
        "cldrive_handcrafted_40",
        "clare_handcrafted_41",
        "energy_eoe_tau2_states3",
        "beta_band_bdeu_v1",
        "dhpl_psd_statistics_9",
        "camft_psd_sampen_5bands",
    }
    assert set(RAW_VIEW_ADAPTERS).issubset(adapter_ids())
    for adapter_id in adapter_ids():
        assert consumes_raw_view(adapter_id) == (adapter_id in RAW_VIEW_ADAPTERS)


def test_signal_standardization_would_destroy_the_handcrafted_features():
    """The measurement behind the raw-view rule, pinned so it cannot be undone quietly.

    Per-channel standardization forces three of the CL-Drive vector's 40 features per
    channel to constants and strips the units off the absolute band powers. The source
    applies its z-scoring to the feature matrix instead, which is what
    ``fit_transform: feature_standardizer`` reproduces.
    """

    from cogloadbench.features import apply_standardizer, fit_standardizer
    from cogloadbench.handcrafted import handcrafted_window_features

    rng = np.random.default_rng(23)
    raw = (rng.normal(size=(40, 4, WINDOW_POINTS)) * 9.0 + 2.0).astype(np.float32)
    mean, std = fit_standardizer(raw)
    standardized = apply_standardizer(raw.copy(), mean, std)

    on_raw = handcrafted_window_features(raw, 128.0, "cldrive")
    on_standardized = handcrafted_window_features(standardized, 128.0, "cldrive")

    # Channel 0's time-domain block starts at index 30: mobility, complexity, lzc, hfd,
    # mean, min, max, median, activity, std.
    channel_mean, activity, channel_std = 34, 38, 39
    assert abs(float(on_standardized[:, channel_mean].mean())) < 1e-4
    assert abs(float(on_standardized[:, activity].mean()) - 1.0) < 0.05
    assert abs(float(on_standardized[:, channel_std].mean()) - 1.0) < 0.05
    # On the raw signal none of the three is a constant.
    assert abs(float(on_raw[:, activity].mean()) - 1.0) > 1.0
    # And the absolute delta power keeps its scale only on the raw signal.
    assert float(on_raw[:, 0].mean()) > 10.0 * float(on_standardized[:, 0].mean())

    # The shape-free features are untouched either way, which is why only some of the
    # vector is affected rather than all of it.
    for index, name in ((30, "mobility"), (31, "complexity"), (32, "lzc"), (33, "hfd")):
        assert np.allclose(on_raw[:, index], on_standardized[:, index], atol=1e-5), name


def test_a_split_dependent_adapter_may_not_be_cached(config):
    """The cache is only sound for adapters that run before the standardizer."""

    from cogloadbench.cache import build_adapted_cache

    with pytest.raises(ContractError, match="must never be cached"):
        build_adapted_cache(config, "eegmat_rest_math2", "broadband_identity")


def test_the_adapted_cache_round_trips_and_matches_a_direct_adapter_call(config, tmp_path):
    """Built from the raw view, so a cached row must equal a direct call on that row."""

    import json
    import shutil

    from cogloadbench.cache import AdaptedCache, SignalCache, signal_cache_dir
    from cogloadbench.utils import preprocessing_code_hash

    source = signal_cache_dir(config, "eegmat_rest_math2")
    if not (source / "cache_meta.json").is_file():
        pytest.skip("the eegmat_rest_math2 signal cache has not been built")
    try:
        SignalCache(source)
    except ContractError as reason:
        pytest.skip(f"the eegmat_rest_math2 signal cache is stale: {reason}")

    cache = SignalCache(source)
    directory = tmp_path / "adapted"
    directory.mkdir()

    # Build a miniature cache by hand rather than over the whole scenario, so the test
    # stays a unit test: the property under check is row-for-row agreement.
    adapter = get_adapter("energy_eoe_tau2_states3")
    rows = np.arange(16)
    expected = adapter(np.asarray(cache.view("broadband")[rows], dtype=np.float32))
    np.save(directory / "X_adapted.npy", expected)
    (directory / "adapted_meta.json").write_text(
        json.dumps(
            {
                "scenario": "eegmat_rest_math2",
                "adapter_id": "energy_eoe_tau2_states3",
                "file": "X_adapted.npy",
                "n_windows": len(cache.atom_id),
                "feature_shape": list(expected.shape[1:]),
                "dtype": "float32",
                "signal_cache_hash": cache.cache_hash,
                "preprocessing_code_hash": preprocessing_code_hash(),
                "standardized": False,
                "cache_hash": "test",
            }
        ),
        encoding="utf-8",
    )
    adapted = AdaptedCache(directory, cache)
    assert np.array_equal(adapted.take(rows), expected)

    # A cache built from a different signal cache must be refused, not silently reused.
    stale = tmp_path / "stale"
    shutil.copytree(directory, stale)
    meta = json.loads((stale / "adapted_meta.json").read_text(encoding="utf-8"))
    meta["signal_cache_hash"] = "0" * 64
    (stale / "adapted_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ContractError, match="rebuild it"):
        AdaptedCache(stale, cache)


def test_a_standardized_adapted_cache_is_refused(config, tmp_path):
    """A cache that had the standardizer applied is split-dependent and unusable."""

    import json

    from cogloadbench.cache import AdaptedCache, SignalCache, signal_cache_dir
    from cogloadbench.utils import preprocessing_code_hash

    source = signal_cache_dir(config, "eegmat_rest_math2")
    if not (source / "cache_meta.json").is_file():
        pytest.skip("the eegmat_rest_math2 signal cache has not been built")
    try:
        SignalCache(source)
    except ContractError as reason:
        pytest.skip(f"the eegmat_rest_math2 signal cache is stale: {reason}")
    cache = SignalCache(source)
    directory = tmp_path / "bad"
    directory.mkdir()
    (directory / "adapted_meta.json").write_text(
        json.dumps(
            {
                "standardized": True,
                "signal_cache_hash": cache.cache_hash,
                "preprocessing_code_hash": preprocessing_code_hash(),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="must not be standardized"):
        AdaptedCache(directory, cache)


def test_raw_view_features_are_standardized_but_bdeu_adjacency_is_preserved(config):
    """Continuous powers need training statistics; discrete graph edges retain 0/1."""

    from cogloadbench.models.adapters import consumes_raw_view

    for model_id, spec in model_specs(config).items():
        if consumes_raw_view(spec.adapter):
            if model_id == "Bayesian-FC-GCN":
                assert spec.adapter == "beta_band_bdeu_v1"
                assert spec.fit_transform == "identity"
            else:
                assert spec.fit_transform == "feature_standardizer", model_id
