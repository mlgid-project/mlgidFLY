"""Lightweight stand-in for the real `mlgidbase` package.

mlgidfly.mlgidBASE_untils imports several names from mlgidbase purely to
exist at module level - it never calls the real detection/fitting/matching
pipeline in this test suite (see tests/test_peak_tracking.py). Installing
the real package just to satisfy those imports would also pull in its own
heavy dependency chain (mlgiddetect -> PyTorch/CUDA/onnxruntime-gpu,
mlgidmatch -> PyTorch/pymatgen/spglib), which is unnecessary weight for
running unit tests and has been known to exhaust CI runners' disk space.

tests/conftest.py puts this directory ahead of site-packages on sys.path
so `import mlgidbase` resolves here instead.
"""
from .main import mlgidBASE

__all__ = ["mlgidBASE"]
