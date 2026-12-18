"""Ejecución manual de V5 en la Raspberry Pi, con el estimador de 44.3.11."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

VERSION = "V5 CAMPO · RC3 experimental · 44.3.11 · 2 iteraciones"
