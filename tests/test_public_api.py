"""Public entry points: synthetic inputs only, no recording or training access."""
from copy import deepcopy
from pathlib import Path
import runpy

import pytest

from cogloadbench import api
from cogloadbench.config import Config
from cogloadbench.contracts import ContractError
from cogloadbench.models.registry import build_model, get_model_spec

ROOT = Path(__file__).resolve().parents[1]
SHAPES = {
    "Poly-SVM": (560,), "Shrinkage-LDA": (560,), "Random-Forest": (560,),
    "MLP-Torch": (560,), "ResNet-Feature": (560,), "Topological-FC": (200,),
    "Energy-EoE-MLP": (140,), "EEGNet": (14, 256),
    "ShallowConvNet": (14, 256), "Lightweight-1D-CNN": (14, 256),
    "EEG-TNet": (4, 14, 64), "DHPL-Net": (5, 14, 9),
    "Bayesian-FC-GCN": (14, 14), "HINSS-MDM": (14, 256),
    "CLARE-Transformer": (14, 41), "EEG-Deformer": (14, 512),
    "CAMFT-EEG": (4, 2, 70),
}


@pytest.fixture
def public_config():
    return api.load_config(ROOT / "config.example.yaml")


@pytest.mark.parametrize("name", SHAPES)
def test_native_model_and_forward(name, public_config):
    import torch
    torch.set_num_threads(1)
    shape = SHAPES[name]
    channels = public_config.scenario("stew_condition2").channels
    before = deepcopy(public_config.models[name])
    spec = get_model_spec(public_config, name)
    torch.manual_seed(13)
    expected = build_model(spec, shape, 3, channel_names=channels)
    torch.manual_seed(13)
    model = api.create_model(name, shape, 3, config=public_config, channel_names=channels)
    assert type(model) is type(expected)
    assert public_config.models[name] == before
    if isinstance(model, torch.nn.Module):
        assert all(torch.equal(value, expected.state_dict()[key])
                   for key, value in model.state_dict().items())
        model.eval()
        values = torch.rand(2, *shape)
        if name == "Bayesian-FC-GCN":
            values = (values + values.transpose(-1, -2)) / 2
        with torch.no_grad():
            logits = model(values)
        assert logits.shape == (2, 3)
        assert torch.isfinite(logits).all()
    else:
        assert callable(model.fit)
        assert callable(model.predict_proba)
        assert model.params == expected.params


def test_classical_api_fit_predict(public_config):
    import numpy as np
    values = np.random.default_rng(13).normal(size=(18, 8))
    labels = np.tile([0, 1, 2], 6)
    model = api.create_model("Poly-SVM", (8,), 3, config=public_config)
    model.fit(values, labels, n_classes=3, seed=13)
    probabilities = model.predict_proba(values[:4])
    assert probabilities.shape == (4, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


def test_registry_and_unknown_model(public_config):
    assert set(api.list_models(public_config)) == set(SHAPES)
    with pytest.raises(ContractError, match="unknown model"):
        api.create_model("missing", (14, 256), 2, config=public_config)


@pytest.mark.parametrize("protocol", ["P1", "P2", "P3"])
def test_experiment_delegates_and_propagates_failure(monkeypatch, protocol):
    from cogloadbench import run
    received = []
    monkeypatch.setattr(run, "main", lambda argv: received.append(argv) or 7)
    assert api.run_experiment(config_path="my.yaml", scenario="stew_condition2",
                              protocol=protocol, model="EEGNet", device="cpu",
                              prepare_only=True) == 7
    assert received == [["--config", "my.yaml", "pipeline", "--scenario",
                         "stew_condition2", "--protocol", protocol, "--model",
                         "EEGNet", "--device", "cpu", "--stop-before-execute"]]


def test_transfer_requires_dedicated_entry():
    with pytest.raises(ValueError, match="P4"):
        api.run_experiment(config_path="missing.yaml", scenario="missing",
                           protocol="P4", model="EEGNet")


@pytest.mark.parametrize("name", SHAPES)
def test_model_script_selects_its_registered_model(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import train_model
    received = []
    monkeypatch.setattr(train_model, "main", lambda **kw: received.append(kw) or 0)
    script = ROOT / "examples" / (name.replace("-", "_") + "_train.py")
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 0
    assert received == [{"default_model": name}]


def test_common_script_forwards_user_options(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    import train_model
    received = []
    monkeypatch.setattr(train_model, "run_experiment", lambda **kw: received.append(kw) or 4)
    assert train_model.main("EEGNet", ["--config", "custom.yaml", "--scenario",
        "stew_condition2", "--protocol", "P2", "--device", "cpu", "--prepare-only"]) == 4
    assert received == [dict(config_path="custom.yaml", scenario="stew_condition2",
                            protocol="P2", model="EEGNet", device="cpu", prepare_only=True)]


def test_pipeline_selects_only_requested_features_and_jobs(public_config, tmp_path, monkeypatch):
    from cogloadbench import atoms, cache, run
    import argparse
    import csv
    config = Config(path=tmp_path / "config.yaml", raw=deepcopy(public_config.raw), mode="formal")
    manifest = config.path_for("source_manifest")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("synthetic placeholder", encoding="utf-8")
    splits = config.path_for("splits") / "stew_condition2" / "P1"
    splits.mkdir(parents=True)
    (splits / "fold-1.csv").write_text("", encoding="utf-8")
    signal = cache.signal_cache_dir(config, "stew_condition2")
    signal.mkdir(parents=True)
    (signal / "cache_meta.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(atoms, "read_atoms", lambda *args: [])
    adapters = []
    monkeypatch.setattr(cache, "build_adapted_cache", lambda cfg, scenario, adapter, **kw:
                        adapters.append(adapter))
    args = argparse.Namespace(scenarios=["stew_condition2"], protocols=["P1"],
        models=["CAMFT-EEG", "CAMFT-EEG"], force=False, stop_before_execute=True,
        device="cpu", smoke=False)
    assert run._run_pipeline(args, config) == 0
    expected_adapter = get_model_spec(config, "CAMFT-EEG").adapter
    assert adapters == [expected_adapter]
    with (config.path_for("results") / "run_plan.csv").open(encoding="utf-8-sig") as stream:
        jobs = list(csv.DictReader(stream))
    assert len(jobs) == 1
    assert jobs[0]["model_id"] == "CAMFT-EEG"
    assert run._required_feature_adapters(config) == run._required_feature_adapters(config, None)


def test_unknown_pipeline_model_fails_before_data_access(public_config):
    from cogloadbench import run
    import argparse
    with pytest.raises(ContractError, match="unknown models"):
        run._run_pipeline(argparse.Namespace(scenarios=["stew_condition2"], models=["missing"]), public_config)


def test_cli_accepts_repeated_model_selection():
    from cogloadbench.run import build_parser
    args = build_parser().parse_args(["pipeline", "--scenario", "stew_condition2",
                                    "--model", "EEGNet", "--model", "CAMFT-EEG"])
    assert args.models == ["EEGNet", "CAMFT-EEG"]
    assert build_parser().parse_args(["pipeline", "--scenario", "stew_condition2"]).models is None
