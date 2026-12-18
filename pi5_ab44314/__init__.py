"""44.3.14 · Comprobar la sensibilidad al límite de iteraciones de LM en P10."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
