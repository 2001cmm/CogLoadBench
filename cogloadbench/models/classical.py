"""Classical and Riemannian classifiers with fit, predict_proba and checkpoint methods.

Wrappers report fitted state size rather than neural parameter counts. SVM scores
and MDM distances use fixed-temperature softmax without an extra calibration fit."""

from __future__ import annotations

import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from ..contracts import ContractError, assert_probabilities

NA = "NA"


class _SklearnWrapper:
    """Shared plumbing for an estimator that already returns calibrated probabilities."""

    model_id = ""
    backend = "sklearn"

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        self.params = self._settings(dict(params or {}))
        self.estimator: Any | None = None
        self.n_classes: int | None = None

    def _settings(self, params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _build(self, seed: int) -> Any:
        raise NotImplementedError

    def _check(
        self, x: np.ndarray, y: Sequence[int], n_classes: int
    ) -> tuple[np.ndarray, np.ndarray]:
        features = np.asarray(x, dtype=np.float64)
        labels = np.asarray(y, dtype=np.int64)
        if features.ndim != 2 or features.shape[0] != labels.size:
            raise ContractError(
                f"{self.model_id} expects aligned [N, F] features, got {features.shape}"
            )
        present = sorted(set(labels.tolist()))
        if present != list(range(n_classes)):
            raise ContractError(
                f"{self.model_id} training data covers classes {present}, not 0..{n_classes - 1}"
            )
        return features, labels

    def fit(
        self, x: np.ndarray, y: Sequence[int], *, n_classes: int, seed: int = 2025
    ) -> dict[str, Any]:
        features, labels = self._check(x, y, n_classes)
        self.n_classes = n_classes
        self.estimator = self._build(seed)
        self.estimator.fit(features, labels)
        return {"n_train_windows": int(labels.size), "epochs_run": 0, **self._fit_report()}

    def _fit_report(self) -> dict[str, Any]:
        return {}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.estimator is None or self.n_classes is None:
            raise ContractError(f"{self.model_id} has not been fitted")
        probabilities = np.asarray(
            self.estimator.predict_proba(np.asarray(x, dtype=np.float64)), dtype=np.float64
        )
        return assert_probabilities(probabilities, self.n_classes, where=self.model_id)

    def save(self, path: str | Path) -> Path:
        if self.estimator is None:
            raise ContractError(f"{self.model_id} has not been fitted")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(
                {
                    "model_id": self.model_id,
                    "params": self.params,
                    "n_classes": self.n_classes,
                    "estimator": self.estimator,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return target

    @classmethod
    def load(cls, path: str | Path) -> Any:
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("model_id") != cls.model_id:
            raise ContractError(f"checkpoint holds {payload.get('model_id')!r}, not {cls.model_id}")
        model = cls(payload["params"])
        model.estimator = payload["estimator"]
        model.n_classes = int(payload["n_classes"])
        return model

    def parameter_count(self) -> str:
        return NA

    def model_size(self) -> tuple[int, str]:
        raise NotImplementedError


class SvmRbf:
    """Legacy RBF SVM on five-band log-variance features.
    
    Convert one-vs-rest scores to probabilities with fixed-temperature softmax (T=1)."""

    model_id = "SVM-RBF"
    backend = "sklearn"
    kernel = "rbf"
    default_c = 1.0
    default_class_weight = "balanced"

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        settings = dict(params or {})
        self.temperature = float(settings.pop("softmax_temperature", 1.0))
        if self.temperature <= 0:
            raise ContractError("softmax_temperature must be positive")
        self.params = {
            "C": float(settings.get("C", self.default_c)),
            "kernel": self.kernel,
            "gamma": settings.get("gamma", "scale"),
            "class_weight": settings.get("class_weight", self.default_class_weight),
            "decision_function_shape": settings.get("decision_function_shape", "ovr"),
            "cache_size": float(settings.get("cache_size", 200.0)),
        }
        if self.kernel == "poly":
            self.params.update(
                degree=int(settings.get("degree", 3)), coef0=float(settings.get("coef0", 0.0))
            )
        # `probability` is left at its sklearn default of False rather than passed
        # explicitly: the parameter itself is deprecated, and enabling it would run the
        # internal Platt cross-validation that the protocol rules out.
        if settings.get("probability", False):
            raise ContractError(
                f"{self.model_id} freezes probability=False; the OVR decision scores are converted "
                "by the T=1.0 softmax in predict_proba (section 7.1)"
            )
        self.estimator: SVC | None = None
        self.n_classes: int | None = None

    def fit(
        self,
        x: np.ndarray,
        y: Sequence[int],
        *,
        n_classes: int,
        seed: int = 2025,
    ) -> dict[str, Any]:
        features = np.asarray(x, dtype=np.float64)
        labels = np.asarray(y, dtype=np.int64)
        if features.ndim != 2 or features.shape[0] != labels.size:
            raise ContractError(
                f"{self.model_id} expects aligned [N, F] features, got {features.shape}"
            )
        present = sorted(set(labels.tolist()))
        if present != list(range(n_classes)):
            raise ContractError(
                f"{self.model_id} training data covers classes {present}, not 0..{n_classes - 1}"
            )
        self.n_classes = n_classes
        self.estimator = SVC(random_state=seed, **self.params)
        self.estimator.fit(features, labels)
        return {
            "n_train_windows": int(labels.size),
            "n_support_vectors": int(self.estimator.n_support_.sum()),
            "epochs_run": 0,
        }

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.estimator is None or self.n_classes is None:
            raise ContractError(f"{self.model_id} has not been fitted")
        scores = np.asarray(
            self.estimator.decision_function(np.asarray(x, dtype=np.float64)), dtype=np.float64
        )
        if scores.ndim == 1:
            # Binary: sklearn returns a single margin. Splitting it symmetrically makes
            # the T=1.0 softmax the standard logistic of that same margin.
            scores = np.column_stack([-scores / 2.0, scores / 2.0])
        if scores.shape[1] != self.n_classes:
            raise ContractError(
                f"{self.model_id} decision scores have {scores.shape[1]} columns, "
                f"expected {self.n_classes}"
            )
        return _softmax(scores, self.temperature, self.n_classes, self.model_id)

    def save(self, path: str | Path) -> Path:
        if self.estimator is None:
            raise ContractError(f"{self.model_id} has not been fitted")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(
                {
                    "model_id": self.model_id,
                    "params": self.params,
                    "temperature": self.temperature,
                    "n_classes": self.n_classes,
                    "estimator": self.estimator,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return target

    @classmethod
    def load(cls, path: str | Path) -> SvmRbf:
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("model_id") != cls.model_id:
            raise ContractError(f"checkpoint holds {payload.get('model_id')!r}, not {cls.model_id}")
        model = cls({"softmax_temperature": payload["temperature"], **payload["params"]})
        model.estimator = payload["estimator"]
        model.n_classes = int(payload["n_classes"])
        return model

    def parameter_count(self) -> str:
        return NA

    def model_size(self) -> tuple[int, str]:
        if self.estimator is None:
            raise ContractError(f"{self.model_id} has not been fitted")
        values = (
            self.estimator.dual_coef_.size
            + self.estimator.support_vectors_.size
            + self.estimator.intercept_.size
        )
        return int(values), "fitted_numeric_state"


# Paper: Angkan et al. 2024, CL-Drive classical baseline
# Source: local paper-based reconstruction: cldrive_svm.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.
class SvmPoly(SvmRbf):
    """CL-Drive polynomial SVC on 40 handcrafted features per electrode.

    C=0.1 and the polynomial kernel follow the paper. Degree=3, gamma=scale,
    coef0=0 and no class weights follow the source reconstruction's SVC defaults.
    Window duration, montage, train-only feature scaling and atom probability
    aggregation remain explicit benchmark adaptations. SvmRbf is retained only
    to make historical RBF checkpoints readable.
    """

    model_id = "Poly-SVM"
    kernel = "poly"
    default_c = 0.1
    default_class_weight = None


# Paper: Angkan et al. 2024, CL-Drive LDA baseline
# Source: local paper-based reconstruction: cldrive_lda.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.
class WoasLda(_SklearnWrapper):
    """CL-Drive LDA baseline, migrated from ``cldrive_lda.py``.

    The reproduction builds ``LinearDiscriminantAnalysis(solver="lsqr")`` with no
    shrinkage, and that is what is migrated. Note the mismatch with the frozen model id:
    "wOAS" names a weighted oracle-approximating-shrinkage covariance estimator, which
    this estimator does not use. The id is kept because it is frozen; the estimator is
    kept because the reproduction is the migration basis. The gap is recorded in the
    model's ``unverified_reason`` rather than resolved by changing either one.
    """

    model_id = "Shrinkage-LDA"

    def _settings(self, params: dict[str, Any]) -> dict[str, Any]:
        solver = str(params.get("solver", "lsqr"))
        settings: dict[str, Any] = {"solver": solver}
        shrinkage = params.get("shrinkage")
        if shrinkage is not None:
            if solver == "svd":
                raise ContractError("the svd solver does not accept shrinkage")
            settings["shrinkage"] = shrinkage
        return settings

    def _build(self, seed: int) -> Any:
        del seed  # LDA is a closed-form fit with no stochastic component
        return LinearDiscriminantAnalysis(**self.params)

    def model_size(self) -> tuple[int, str]:
        if self.estimator is None:
            raise ContractError("Shrinkage-LDA has not been fitted")
        values = int(self.estimator.coef_.size + self.estimator.intercept_.size)
        return values, "fitted_numeric_state"


# Paper: Angkan et al. 2024, CL-Drive Random Forest baseline
# Source: local paper-based reconstruction: cldrive_rf.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.
class RandomForest(_SklearnWrapper):
    """CL-Drive random forest from cldrive_rf.py.
    
    Use depth 50, 1000 trees and balanced class weights, with the configured experiment seed."""

    model_id = "Random-Forest"

    def _settings(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "n_estimators": int(params.get("n_estimators", 1000)),
            "max_depth": int(params.get("max_depth", 50)),
            "class_weight": params.get("class_weight", "balanced"),
            "n_jobs": int(params.get("n_jobs", -1)),
        }

    def _build(self, seed: int) -> Any:
        return RandomForestClassifier(random_state=seed, **self.params)

    def _fit_report(self) -> dict[str, Any]:
        return {"n_trees": int(len(self.estimator.estimators_))}

    def model_size(self) -> tuple[int, str]:
        if self.estimator is None:
            raise ContractError("Random-Forest has not been fitted")
        nodes = sum(int(tree.tree_.node_count) for tree in self.estimator.estimators_)
        return nodes, "decision_tree_nodes"


# Paper: Yan et al. 2023, IEEE TIM, functional-connectivity persistent homology
# Source: https://github.com/qiliang28-dev/gtda4MentalWorkload
# Reference repository: MIT; see licenses/Topological-FC-MIT.txt.
class TopologicalFcMlp(_SklearnWrapper):
    """Yan et al.'s MLP classifier on the 200-value persistence landscape."""

    model_id = "Topological-FC"

    def _settings(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "hidden_layer_sizes": tuple(params.get("hidden_layer_sizes", (100,))),
            "learning_rate_init": float(params.get("learning_rate_init", 1e-3)),
            "max_iter": int(params.get("max_iter", 200)),
        }

    def _build(self, seed: int) -> Any:
        return MLPClassifier(random_state=seed, **self.params)

    def _fit_report(self) -> dict[str, Any]:
        return {"sklearn_iterations": int(self.estimator.n_iter_)}

    def model_size(self) -> tuple[int, str]:
        if self.estimator is None:
            raise ContractError("Topological-FC has not been fitted")
        values = sum(w.size for w in self.estimator.coefs_) + sum(
            b.size for b in self.estimator.intercepts_
        )
        return int(values), "fitted_numeric_state"


# Paper: Jahadi et al., energy and entropy-of-entropy features
# Source: local paper-based reconstruction: eegmat_energy_eoe_mlp.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.
class EnergyEoeMlp(_SklearnWrapper):
    """Energy/EoE MLP (Jahadi et al.) from eegmat_energy_eoe_mlp.py.
    
    The adapter extracts source features. The classifier uses one configured point from
    the paper grid; the source nested model-selection search is not performed."""

    model_id = "Energy-EoE-MLP"

    #: ``paper_parameter_grid()`` in the source file. Anything outside it would not be a
    #: point of the paper's search space at all.
    PAPER_GRID: dict[str, tuple[Any, ...]] = {
        "hidden_layer_sizes": ((100,), (50,), (30,)),
        "solver": ("sgd", "adam", "lbfgs"),
        "learning_rate": ("constant", "adaptive"),
        "activation": ("tanh", "relu"),
        "learning_rate_init": (0.01, 0.005),
    }

    def _settings(self, params: dict[str, Any]) -> dict[str, Any]:
        settings = {
            "hidden_layer_sizes": tuple(params.get("hidden_layer_sizes", (100,))),
            "solver": str(params.get("solver", "adam")),
            "learning_rate": str(params.get("learning_rate", "constant")),
            "activation": str(params.get("activation", "relu")),
            "learning_rate_init": float(params.get("learning_rate_init", 0.01)),
            "max_iter": int(params.get("max_iter", 1000)),
        }
        for name, allowed in self.PAPER_GRID.items():
            if settings[name] not in allowed:
                raise ContractError(
                    f"Energy-EoE-MLP {name}={settings[name]!r} is outside the paper's grid "
                    f"{allowed}; a value the paper never searched is not a frozen grid point"
                )
        return settings

    def _build(self, seed: int) -> Any:
        return MLPClassifier(random_state=seed, **self.params)

    def _fit_report(self) -> dict[str, Any]:
        return {"sklearn_iterations": int(self.estimator.n_iter_)}

    def model_size(self) -> tuple[int, str]:
        if self.estimator is None:
            raise ContractError("Energy-EoE-MLP has not been fitted")
        values = sum(w.size for w in self.estimator.coefs_) + sum(
            b.size for b in self.estimator.intercepts_
        )
        return int(values), "fitted_numeric_state"


# Paper: Hinss et al. 2023, affine-invariant Riemannian MDM
# Source: local paper-based reconstruction: cogbci_hinss_mdm.py
# Model-source terms: see THIRD_PARTY_NOTICES.md.
class RiemannianMdm:
    """Hinss et al. (2023) affine-invariant Riemannian MDM.

    Migrated from ``paper_faithful_single_file_models/cogbci_hinss_mdm.py``: sample
    covariance estimation followed by ``pyriemann.classification.MDM`` with the
    ``riemann`` metric. The covariance estimator and the metric are the mechanism and
    are untouched; the estimator is fitted on the training role only, through the normal
    ``fit`` call, so no test covariance contributes to a class centroid.

    The source exposes ``predict`` but no ``predict_proba``. The framework needs a
    probability row per window, so the geodesic distances to the class means are turned
    into probabilities by the same fixed ``T = 1.0`` softmax of the negative distance
    that SVM-RBF uses on its margins. That reads the distances the paper's rule already
    computes -- ``argmax`` of this softmax is exactly the paper's minimum-distance
    decision -- and adds no calibrator and no internal cross-validation.
    """

    model_id = "HINSS-MDM"
    backend = "custom"
    # Floor small eigenvalues: average-referenced SCMs can be rank deficient,
    # while the affine-invariant Riemannian metric requires positive-definite matrices.
    _DEFAULT_SPD_RELATIVE_FLOOR = 1.0e-6

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        settings = dict(params or {})
        self.temperature = float(settings.get("softmax_temperature", 1.0))
        if self.temperature <= 0:
            raise ContractError("softmax_temperature must be positive")
        self.spd_relative_floor = float(
            settings.get("spd_relative_floor", self._DEFAULT_SPD_RELATIVE_FLOOR)
        )
        if not 0.0 < self.spd_relative_floor < 1.0:
            raise ContractError("spd_relative_floor must lie strictly between zero and one")
        self.params = {
            "covariance_estimator": str(settings.get("covariance_estimator", "scm")),
            "metric": str(settings.get("metric", "riemann")),
            "softmax_temperature": self.temperature,
            "spd_relative_floor": self.spd_relative_floor,
        }
        self.covariances: Any | None = None
        self.classifier: Any | None = None
        self.n_classes: int | None = None

    def _new(self) -> tuple[Any, Any]:
        from pyriemann.classification import MDM
        from pyriemann.estimation import Covariances

        return (
            Covariances(estimator=self.params["covariance_estimator"]),
            MDM(metric=self.params["metric"]),
        )

    def fit(
        self, x: np.ndarray, y: Sequence[int], *, n_classes: int, seed: int = 2025
    ) -> dict[str, Any]:
        del seed  # the MDM fit is deterministic
        signals = np.asarray(x, dtype=np.float64)
        labels = np.asarray(y, dtype=np.int64)
        if signals.ndim != 3:
            raise ContractError(f"HINSS-MDM expects [N, C, T] windows, got {signals.shape}")
        if signals.shape[0] != labels.size:
            raise ContractError("HINSS-MDM features and labels are not aligned")
        present = sorted(set(labels.tolist()))
        if present != list(range(n_classes)):
            raise ContractError(
                f"HINSS-MDM training data covers classes {present}, not 0..{n_classes - 1}"
            )
        self.n_classes = n_classes
        self.covariances, self.classifier = self._new()
        train_covariances, n_regularized = self._covariance_matrices(signals, fit=True)
        self.classifier.fit(train_covariances, labels)
        return {
            "n_train_windows": int(labels.size),
            "epochs_run": 0,
            "n_class_means": int(len(self.classifier.covmeans_)),
            "spd_relative_floor": self.spd_relative_floor,
            "n_regularized_train_covariances": n_regularized,
        }

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.classifier is None or self.covariances is None or self.n_classes is None:
            raise ContractError("HINSS-MDM has not been fitted")
        signals = np.asarray(x, dtype=np.float64)
        covariances, _ = self._covariance_matrices(signals, fit=False)
        distances = np.asarray(self.classifier.transform(covariances), dtype=np.float64)
        if distances.shape[1] != self.n_classes:
            raise ContractError(
                f"HINSS-MDM produced {distances.shape[1]} distances, expected {self.n_classes}"
            )
        return _softmax(-distances, self.temperature, self.n_classes, "HINSS-MDM")

    def _covariance_matrices(
        self, signals: np.ndarray, *, fit: bool
    ) -> tuple[np.ndarray, int]:
        if self.covariances is None:
            raise ContractError("HINSS-MDM covariance estimator has not been fitted")
        matrices = (
            self.covariances.fit_transform(signals)
            if fit
            else self.covariances.transform(signals)
        )
        return _regularize_spd(matrices, self.spd_relative_floor)

    def save(self, path: str | Path) -> Path:
        if self.classifier is None:
            raise ContractError("HINSS-MDM has not been fitted")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(
                {
                    "model_id": self.model_id,
                    "params": self.params,
                    "n_classes": self.n_classes,
                    "covariances": self.covariances,
                    "classifier": self.classifier,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return target

    @classmethod
    def load(cls, path: str | Path) -> RiemannianMdm:
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        if payload.get("model_id") != cls.model_id:
            raise ContractError(f"checkpoint holds {payload.get('model_id')!r}, not {cls.model_id}")
        model = cls(payload["params"])
        model.covariances = payload["covariances"]
        model.classifier = payload["classifier"]
        model.n_classes = int(payload["n_classes"])
        return model

    def parameter_count(self) -> str:
        return NA

    def model_size(self) -> tuple[int, str]:
        if self.classifier is None:
            raise ContractError("HINSS-MDM has not been fitted")
        return int(sum(mean.size for mean in self.classifier.covmeans_)), "class_mean_spd_entries"


def _softmax(scores: np.ndarray, temperature: float, n_classes: int, where: str) -> np.ndarray:
    scaled = np.asarray(scores, dtype=np.float64) / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exponentials = np.exp(scaled)
    return assert_probabilities(
        exponentials / exponentials.sum(axis=1, keepdims=True), n_classes, where=where
    )


def _regularize_spd(
    matrices: np.ndarray, relative_floor: float
) -> tuple[np.ndarray, int]:
    """Lift only numerically singular covariance matrices into the SPD cone.

    The floor is relative to each matrix's mean eigenvalue (trace / channels), so it is
    invariant to EEG amplitude units. A matrix already above the floor is returned
    unchanged apart from exact symmetrization.
    """

    values = np.asarray(matrices, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ContractError(
            f"HINSS-MDM covariance stack must be [N, C, C], got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ContractError("HINSS-MDM covariance matrices contain non-finite values")
    symmetric = (values + values.transpose(0, 2, 1)) * 0.5
    minimum = np.linalg.eigvalsh(symmetric)[:, 0]
    scale = np.trace(symmetric, axis1=1, axis2=2) / symmetric.shape[-1]
    floor = np.maximum(scale * relative_floor, np.finfo(np.float64).eps)
    shift = np.maximum(floor - minimum, 0.0)
    regularized = symmetric + shift[:, None, None] * np.eye(
        symmetric.shape[-1], dtype=np.float64
    )
    if not np.isfinite(regularized).all():
        raise ContractError("HINSS-MDM regularization produced non-finite matrices")
    return regularized, int(np.count_nonzero(shift))
