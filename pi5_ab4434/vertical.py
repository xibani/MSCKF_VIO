"""Factor escalar de sesgo. El eje queda fijo al aceptar cada bloque."""

import numpy as np

from pi5_ab4431.observador import vector
from pi5_ab4432.motor import Diagnostico
from pi5_ab4432.zaru import Detector, FactorZaru
from vins.preintegracion import BG, DIM


def eje_imu(R_w_i):
    R = np.asarray(R_w_i, dtype=float)
    if (
        R.shape != (3, 3)
        or not np.isfinite(R).all()
        or not np.allclose(R.T @ R, np.eye(3), atol=1e-5, rtol=0)
        or np.linalg.det(R) <= 0
    ):
        raise ValueError("Orientación inválida para la vertical")
    n = R.T @ np.array([0.0, 0.0, 1.0])
    return n / np.linalg.norm(n)


class FactorVertical(FactorZaru):
    """El observador 44.3.2 contabiliza también esta subclase en zaru_activas."""

    def __init__(self, k, media, sigma, n):
        super().__init__(k, media, sigma)
        self.n = np.array(n, dtype=float, copy=True)
        if self.n.shape != (3,) or not np.isclose(
            np.linalg.norm(self.n), 1.0, atol=1e-8, rtol=0
        ):
            raise ValueError("Eje de proyección no unitario")
        self.W = np.array([[1.0 / sigma**2]])

    def evaluar_bloques(self, estados):
        J = np.zeros((1, DIM))
        J[0, BG] = self.n
        return np.array([self.n @ (estados[0].b_g - self.media)]), [J]


def instalar_vertical(v):
    """Vincular al id del estado, sin alterar ninguna otra ventana o clase."""
    medidas = {}
    construir = v._problema

    def problema():
        prob, ids = construir()
        indices = {f.id: k for k, f in enumerate(v.frames)}
        for ident in list(medidas):
            if ident not in indices:
                del medidas[ident]
                continue
            prob.priores.append(FactorVertical(indices[ident], *medidas[ident]))
        return prob, ids

    v._problema = problema
    return medidas


class Vertical(Diagnostico):
    def __init__(self, *args, **kw):
        # El detector propio usa el mismo perfil. No instalar el factor XYZ.
        super().__init__(*args, zaru=False, **kw)
        self.bloque = Detector()
        self.verticales = None

    def nueva_imagen(self, t, gris):
        r = super().nueva_imagen(t, gris)
        if r is None:
            return r
        v = self.filtro.ventana
        if self.verticales is None:
            self.verticales = instalar_vertical(v)
        f = self.filas[-1]
        media = self.bloque.paso(f, gris, r["R_w_i"], self)
        if media is not None:
            n = eje_imu(r["R_w_i"])
            self.verticales[v.frames[-1].id] = (
                media.copy(),
                self.bloque.perfil.sigma_rad_s,
                n,
            )
            f.update(
                vector("eje_imu", n),
                zaru_vertical_rad_s=float(n @ media),
                residual_pre_rad_s=float(n @ (v.estado.b_g - media)),
            )
        return r
