"""Ejecución manual de V5 en la Raspberry Pi, con el estimador de 44.3.11."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

VERSION = "V5.0 ESTABLE · base CAMPO 44.3.11 · 2 iteraciones"
BASE = "d6510735882a1f7073d1d9ade45eaedab2b9ac48"
HUELLA = "acf04b3928f1a49102837ee1de211660ca75513cec43fedd45a5662be2bf68ef"
