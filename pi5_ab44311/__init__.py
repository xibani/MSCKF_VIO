"""44.3.11 · Reproducción experimental para comprobar la admisión de pistas."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
