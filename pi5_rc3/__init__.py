"""V5 RC3 experimental. Carga explícita, sin modificar la instalación estable."""

import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_var] = "1"

VERSION = "V5 RC3 experimental · perfil 44.3.7"
