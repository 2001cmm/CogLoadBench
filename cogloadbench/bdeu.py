"""BDeu structure learning transplanted from eegmat_bfcgcn/bsl.py."""
from functools import lru_cache
import numpy as np
from scipy.special import gammaln


def quantile_discretize(window: np.ndarray, n_states: int = 3) -> np.ndarray:
    """Discretize each channel using within-window quantiles.

    The paper applies a Dirichlet-multinomial score to continuous EEG but does
    not state a discretizer. Equal-frequency bins are therefore an explicit
    reconstruction assumption.
    """
    if n_states < 2:
        raise ValueError("n_states must be at least 2")
    cuts = np.linspace(0.0, 1.0, n_states + 1)[1:-1]
    out = np.empty(window.shape, dtype=np.int8)
    for node, row in enumerate(window):
        thresholds = np.quantile(row, cuts)
        out[node] = np.searchsorted(thresholds, row, side="right")
    return out


def bdeu_local_score(
    discrete: np.ndarray,
    node: int,
    parents: tuple[int, ...],
    n_states: int = 3,
    equivalent_sample_size: float = 1.0,
) -> float:
    parents = tuple(sorted(parents))
    q = n_states ** len(parents)
    if parents:
        code = np.zeros(discrete.shape[1], dtype=np.int64)
        factor = 1
        for parent in parents:
            code += discrete[parent].astype(np.int64) * factor
            factor *= n_states
    else:
        code = np.zeros(discrete.shape[1], dtype=np.int64)
    joint = code * n_states + discrete[node].astype(np.int64)
    counts = np.bincount(joint, minlength=q * n_states).reshape(q, n_states)
    alpha_ij = equivalent_sample_size / q
    alpha_ijk = equivalent_sample_size / (q * n_states)
    totals = counts.sum(axis=1)
    score = np.sum(gammaln(alpha_ij) - gammaln(alpha_ij + totals))
    score += np.sum(gammaln(alpha_ijk + counts) - gammaln(alpha_ijk))
    return float(score)


def _connect_components(adjacency: np.ndarray, strength: np.ndarray) -> np.ndarray:
    n_nodes = adjacency.shape[0]
    parent = list(range(n_nodes))

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> bool:
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            return False
        parent[root_right] = root_left
        return True

    for source, target in zip(*np.where(adjacency > 0)):
        union(int(source), int(target))
    candidates = sorted(
        (
            (float(strength[source, target]), source, target)
            for source in range(n_nodes)
            for target in range(source + 1, n_nodes)
        ),
        reverse=True,
    )
    for weight, source, target in candidates:
        if union(source, target):
            adjacency[source, target] = weight
        if len({find(node) for node in range(n_nodes)}) == 1:
            break
    return adjacency


def learn_bayesian_graph(
    window: np.ndarray,
    n_states: int = 3,
    equivalent_sample_size: float = 1.0,
    max_parents: int = 2,
    max_steps: int = 8,
    min_improvement: float = 1e-8,
) -> np.ndarray:
    """Deterministic score-based local search under a fixed topological order.

    Starting from an empty DAG, the best BDeu-improving edge is added at each
    step. Directions follow channel order, which guarantees acyclicity. A
    maximum-correlation spanning tree is finally added if required by the
    paper's weak-connectivity constraint.
    """
    discrete = quantile_discretize(window, n_states)
    n_nodes = window.shape[0]
    corr = np.nan_to_num(np.abs(np.corrcoef(window)), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    parents: list[tuple[int, ...]] = [tuple() for _ in range(n_nodes)]

    @lru_cache(maxsize=None)
    def score(node: int, node_parents: tuple[int, ...]) -> float:
        return bdeu_local_score(
            discrete, node, node_parents, n_states, equivalent_sample_size
        )

    current_scores = [score(node, tuple()) for node in range(n_nodes)]
    for _ in range(max_steps):
        best: tuple[float, int, int, tuple[int, ...], float] | None = None
        for source in range(n_nodes):
            for target in range(source + 1, n_nodes):
                if adjacency[source, target] > 0 or len(parents[target]) >= max_parents:
                    continue
                proposed = tuple(sorted((*parents[target], source)))
                proposed_score = score(target, proposed)
                delta = proposed_score - current_scores[target]
                candidate = (delta, source, target, proposed, proposed_score)
                if best is None or candidate[:3] > best[:3]:
                    best = candidate
        if best is None or best[0] <= min_improvement:
            break
        _, source, target, proposed, proposed_score = best
        adjacency[source, target] = corr[source, target]
        parents[target] = proposed
        current_scores[target] = proposed_score

    adjacency = _connect_components(adjacency, corr)
    adjacency = adjacency + adjacency.T
    np.fill_diagonal(adjacency, 0.0)
    return adjacency.astype(np.float32)
