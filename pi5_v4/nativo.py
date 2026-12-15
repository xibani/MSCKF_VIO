"""Compilación local fuera del repositorio. Validar forma y tipo antes de llamar a C++."""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import numpy as np
from vins.preintegracion import Preintegracion


@lru_cache(maxsize=1)
def cargar():
    src = Path(__file__).with_name("nucleo.cpp")
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off"]
    clave = hashlib.sha256(src.read_bytes() + str(flags).encode()).hexdigest()[:20]
    d = Path.home() / ".cache" / "pi5_v4"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    lib = d / f"{platform.machine()}-{clave}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=d) as tmp:
            out = Path(tmp) / "nucleo.so"
            subprocess.run(["g++", *flags, str(src), "-o", str(out)], check=True)
            os.replace(out, lib)
    dll = ct.CDLL(str(lib))
    ptr = ct.c_void_p
    dll.paso.argtypes = [ptr, ptr, ptr, ct.c_double, ct.c_int]
    dll.acumular.argtypes = [ct.c_int] * 3 + [ptr] * 9
    dll.paso.restype = dll.acumular.restype = None
    return dll


def acumular(out, h, j, l, J, r, w):
    nx, nl = out["H_xl"].shape
    n = len(l)
    idx = np.ascontiguousarray(np.column_stack((h, j, l)), dtype=np.int64)
    J, r, w = [np.ascontiguousarray(a, dtype=np.float64) for a in (J, r, w)]
    if not n:
        return
    if (
        idx.shape != (n, 3)
        or idx.min() < 0
        or idx[:, :2].max() >= nx // 15
        or idx[:, 2].max() >= nl // 3
        or J.shape != (n, 2, 15)
        or r.shape != (n, 2)
        or w.shape != (n,)
        or nx * max(nx, nl) > 2**31 - 1
        or n > 2**26
    ):
        raise ValueError("Índices o dimensiones inválidas en los factores visuales")
    matrices = []
    for nombre, forma in zip(
        ("H_xx", "H_xl", "H_ll", "b_x", "b_l"),
        ((nx, nx), (nx, nl), (nl // 3, 3, 3), (nx,), (nl,)),
    ):
        x = out[nombre]
        if x.shape != forma or x.dtype != np.float64 or not x.flags.carray:
            raise ValueError(nombre)
        matrices.append(x)
    cargar().acumular(n, nx, nl, *[x.ctypes.data for x in (idx, J, r, w, *matrices)])


class PreRapida(Preintegracion):
    """Las vistas NumPy exponen los mismos campos que la preintegración base."""

    def _reiniciar(self):
        self.dt_total = 0.0
        s = self._s = np.zeros(294)
        self.dR = s[:9].reshape(3, 3)
        self.dR[:] = np.eye(3)
        self.dv, self.dp = s[9:12], s[12:15]
        J = s[15:69].reshape(9, 6)
        self.J_R_bg, self.J_v_bg, self.J_p_bg = J[:3, :3], J[3:6, :3], J[6:, :3]
        self.J_v_ba, self.J_p_ba = J[3:6, 3:], J[6:, 3:]
        self.cov = s[69:].reshape(15, 15)
        self._q = np.array(
            [
                self.ruido[k] ** 2
                for k in (
                    "ruido_gir",
                    "ruido_acc",
                    "paseo_sesgo_gir",
                    "paseo_sesgo_acc",
                )
            ],
            float,
        )
        self._wa = np.empty(6)
        self._fn = cargar().paso

    def _paso(self, dt, w, a):
        self._wa[:3] = w - self.b_g_lin
        self._wa[3:] = a - self.b_a_lin
        self._fn(
            self._s.ctypes.data,
            self._wa.ctypes.data,
            self._q.ctypes.data,
            dt,
            int(self.con_covarianza),
        )
        self.dt_total += dt

    @classmethod
    def desde(cls, p, profunda=False):
        nueva = cls(p.b_g_lin, p.b_a_lin, p.ruido, p.con_covarianza)
        nueva.medidas = (
            [(t, w.copy(), a.copy()) for t, w, a in p.medidas]
            if profunda
            else p.medidas
        )
        nueva.dt_total = p.dt_total
        for nombre in (
            "dR",
            "dv",
            "dp",
            "cov",
            "J_R_bg",
            "J_v_bg",
            "J_p_bg",
            "J_v_ba",
            "J_p_ba",
        ):
            getattr(nueva, nombre)[:] = getattr(p, nombre)
        return nueva

    def copia(self):
        return self.desde(self, True)

    def fusionada(self, otra):
        # La base reasigna los campos. Volver a enlazarlos al búfer antes de
        # aceptar más muestras. No copiar toda la historia en cada descarte.
        base = Preintegracion(
            self.b_g_lin, self.b_a_lin, self.ruido, self.con_covarianza
        )
        base.__dict__.update(self.__dict__)
        base.medidas = []
        salida = base.fusionada(otra)
        salida.medidas = self.medidas + salida.medidas
        return self.desde(salida)


if __name__ == "__main__":
    print("Núcleo local", cargar()._name)
