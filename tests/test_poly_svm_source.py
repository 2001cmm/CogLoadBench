"""Poly-SVM must retain the source SVC decision function on identical features."""
import numpy as np
import pytest
from sklearn.svm import SVC

from cogloadbench.contracts import ContractError
from cogloadbench.models.classical import SvmPoly, SvmRbf
from cogloadbench.models.registry import build_model, get_model_spec


def test_poly_svm_matches_source_svc_and_keeps_legacy_checkpoints_separate(config, tmp_path):
    spec = get_model_spec(config, "Poly-SVM")
    rng = np.random.default_rng(2025)
    x = rng.normal(size=(36, 160))
    y = np.repeat([0, 1, 2], 12)
    x[:, :3] += np.eye(3)[y] * 3
    source = SVC(C=0.1, kernel="poly").fit(x, y)
    model = build_model(spec, (160,), 3)
    model.fit(x, y, n_classes=3, seed=2025)
    np.testing.assert_array_equal(model.estimator.predict(x), source.predict(x))
    np.testing.assert_array_equal(model.estimator.decision_function(x), source.decision_function(x))
    path = model.save(tmp_path / "poly.pkl")
    np.testing.assert_array_equal(SvmPoly.load(path).predict_proba(x), model.predict_proba(x))
    with pytest.raises(ContractError, match="checkpoint holds"):
        SvmRbf.load(path)
    legacy = SvmRbf()
    legacy.fit(x, y, n_classes=3, seed=2025)
    legacy_path = legacy.save(tmp_path / "rbf.pkl")
    with pytest.raises(ContractError, match="checkpoint holds"):
        SvmPoly.load(legacy_path)
