"""44.3.10 · Influencia local de un punto 3D aislado, solo en reproducción."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
