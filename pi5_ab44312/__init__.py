"""Contraste histórico de la variante de 44.3.11 sin acceso a los sensores."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
