"""CogLoadBench: EEG cognitive workload models and evaluation protocols.

Initialize NumPy BLAS before PyTorch to avoid duplicate OpenMP runtimes on Windows."""

__all__ = ["FRAMEWORK_NAME", "__version__"]

FRAMEWORK_NAME = "CogLoadBench"
__version__ = "0.1.0"


def _share_one_openmp_runtime() -> None:
    """Load numpy's BLAS before anything can load a second OpenMP runtime."""

    try:
        import numpy as np

        np.linalg.svd(np.eye(2, dtype=np.float64))
    except Exception:  # noqa: BLE001
        # Leave dependency errors to the importing operation.
        pass


_share_one_openmp_runtime()
