"""Regression checks against the local reproduction operators, not just shapes."""
from pathlib import Path
import ast
import __future__
from functools import lru_cache
import importlib.util

import numpy as np
import pytest
from scipy.special import gammaln
import torch
from torch import nn
from torch.nn import functional as F

from cogloadbench.models.backbones import dhpl_net, eeg_deformer, camft_eeg
from cogloadbench.models.adapters import beta_band_bdeu_v1
from cogloadbench.bdeu import learn_bayesian_graph

torch.set_num_threads(1)


def source_operators(root, relative):
    path = root / relative
    if not path.exists():
        pytest.skip("local source reproduction is not mounted")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # Load operators without executing source CLI, datasets or training imports.
    keep = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) or
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CHANNEL_COORDINATES" for t in node.targets)]
    scope = dict(np=np, torch=torch, nn=nn, F=F, lru_cache=lru_cache, gammaln=gammaln,
                 Path=Path, __name__="source_operators")
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), scope)
    return scope


def compare_modes(original, restored, inputs, source_call=None):
    for training in (False, True):
        original.train(training)
        restored.train(training)
        torch.manual_seed(17)
        expected = original(inputs) if source_call is None else source_call(original, inputs)
        torch.manual_seed(17)
        actual = restored(inputs)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        actual.square().mean().backward()
        expected.square().mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in restored.parameters() if p.grad is not None)
        original.zero_grad()
        restored.zero_grad()


def test_dhpl_source_attention_priors_and_training_dropout(reproduction_root):
    source = source_operators(reproduction_root, "paper_faithful_single_file_models/stew_zhang2025_dhplnet.py")
    original = source["DHPLNet"](12, 1)
    restored = dhpl_net.DHPLNet(12, 1, dhpl_net.STEW_CHANNELS, 2)
    restored.load_state_dict(original.state_dict(), strict=True)
    compare_modes(original, restored, torch.randn(2, 5, 14, 9))
    a, _ = dhpl_net.prior_matrices(dhpl_net.STEW_CHANNELS)
    b, _ = dhpl_net.prior_matrices(tuple(reversed(dhpl_net.STEW_CHANNELS)))
    torch.testing.assert_close(b, a.flip((0, 1)))


def test_deformer_source_qkv_hct_and_gradients(reproduction_root):
    source = source_operators(reproduction_root, "paper_faithful_single_file_results/ding_2025_eeg_deformer.py")
    original = source["EEGDeformer"]()
    restored = eeg_deformer.EEGDeformer(19, 2000, 2)
    restored.load_state_dict(original.state_dict(), strict=True)
    compare_modes(original, restored, torch.randn(2, 19, 2000))
    assert all(block.attn.qkv.out_features == 768 and block.attn.qkv.bias is None for block in restored.blocks)


def test_camft_source_eeg_only_including_training_drop_path(reproduction_root):
    source = source_operators(reproduction_root, "paper_faithful_single_file_results/xue_2026_camft.py")
    original = source["CAMFT"](3, dim=32, eeg_only=True)
    restored = camft_eeg.CAMFTEEG(310, 3, dim=32)
    names = {"psd_projection": "pa", "entropy_projection": "pb", "psd_position": "pose_a",
             "entropy_position": "pose_b", "psd_to_entropy": "ab", "entropy_to_psd": "ba",
             "cls": "eeg_enc.cls", "position": "eeg_enc.pos", "encoder": "eeg_enc.enc", "norm": "eeg_enc.norm"}
    weights = original.state_dict()
    mapped = {}
    for name in restored.state_dict():
        root, separator, tail = name.partition(".")
        mapped[name] = weights[names.get(root, root) + (separator + tail if separator else "")]
    restored.load_state_dict(mapped, strict=True)
    compare_modes(original, restored, torch.randn(2, 4, 2, 310),
                  lambda model, x: model(x[:, :, 0], x[:, :, 1], None))
    assert [block.dp.p for block in restored.psd_to_entropy] == [0.0, 0.5]


def test_bdeu_graph_matches_source_not_dense_correlation(reproduction_root):
    source = source_operators(reproduction_root, "Bayesian_FC_GCN_EEGMAT_reproduction/eegmat_bfcgcn/bsl.py")
    data = np.random.default_rng(2).normal(size=(2, 5, 14, 256)).astype(np.float32)
    actual = beta_band_bdeu_v1(data)
    expected = np.stack([source["learn_bayesian_graph"](np.asarray(x, dtype=np.float64)) for x in data[:, 3]])
    np.testing.assert_array_equal(actual, expected)
    assert np.count_nonzero(actual[0]) < 14 * 13
    assert np.isfinite(actual).all()


def test_dynamic_models_accept_actual_dataset_montages(config):
    for scenario in config.scenarios().values():
        channels = len(scenario.channels)
        dhpl = dhpl_net.build_model((5, channels, 9), scenario.n_classes,
                                   {"hidden": 12, "channel_names": scenario.channels})
        deformer = eeg_deformer.EEGDeformer(channels, 512, scenario.n_classes)
        camft = camft_eeg.CAMFTEEG(channels * 5, scenario.n_classes, dim=32)
        for model, shape in [(dhpl, (2, 5, channels, 9)), (deformer, (2, channels, 512)),
                             (camft, (2, 4, 2, channels * 5))]:
            output = model(torch.randn(shape))
            assert output.shape == (2, scenario.n_classes)
            output.square().mean().backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
