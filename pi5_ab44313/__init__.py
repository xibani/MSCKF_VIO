"""44.3.13 · Diagnóstico de asimetrías en la toma P10, solo en reproducción."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
