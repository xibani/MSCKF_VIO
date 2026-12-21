"""Estimación de la componente vertical del sesgo del giróscopo en reposo."""

from dataclasses import dataclass

import numpy as np

from vins.preintegracion import BG, DIM

from .optica import Contraste, vector


@dataclass(frozen=True)
class Perfil:
    # Umbrales de la versión CAMPO a 10 Hz.
    segundos: float = 1.95  # unas 20 imágenes a 10 Hz
    sigma_rad_s: float = 0.0005
    hueco_s: float = 0.012
    flujo_px: float = 0.45
    residuo_px: float = 0.40
    yaw_deg: float = 0.04
    pistas: int = 25
    giro_dps: float = 0.20
    dispersion_giro_dps: float = 0.25
    dispersion_acc: float = 0.18
    residual_g: float = 0.20
    velocidad: float = 0.04


PERFIL = Perfil()


class FactorZaru:
    """r = b_g - media(w). El signo positivo del jacobiano corresponde a este orden."""

    def __init__(self, k, media, sigma):
        self.indices = [k]
        self.media = np.array(media, dtype=float, copy=True)
        if (
            self.media.shape != (3,)
            or not np.isfinite(self.media).all()
            or not np.isfinite(sigma)
            or sigma <= 0
        ):
            raise ValueError("Medida ZARU inválida")
        self.W = np.eye(3) / sigma**2

    def informacion(self):
        return self.W

    def evaluar_bloques(self, estados):
        J = np.zeros((3, DIM))
        J[:, BG] = np.eye(3)
        return estados[0].b_g - self.media, [J]


def filtro_imu(f, perfil=PERFIL):
    if not f["zupt"] or f["giro_puro"]:
        return "movimiento"
    if not 0 < f.get("dt_s", 0) <= 0.15 or f["max_dt_s"] > perfil.hueco_s:
        return "hueco"
    if f["seguidos"] < perfil.pistas:
        return "pistas"
    if np.linalg.norm([f["v_m_s_" + k] for k in "xyz"]) > perfil.velocidad:
        return "velocidad"
    if (
        np.degrees(np.linalg.norm([f["wc_rad_s_" + k] for k in "xyz"]))
        > perfil.giro_dps
    ):
        return "giro"
    if (
        f["std_w_dps"] > perfil.dispersion_giro_dps
        or f["std_a"] > perfil.dispersion_acc
        or abs(f["residual_g"]) > perfil.residual_g
    ):
        return "vibracion"
    return None


class Detector:
    """Usa datos hasta la imagen actual. Dos bloques aceptados no se solapan."""

    def __init__(self, perfil=PERFIL):
        self.perfil = perfil
        self.reiniciar()

    def reiniciar(self):
        self.optico = Contraste()
        self.dt = 0.0
        self.suma = np.zeros(3)
        self.ancla = None

    def paso(self, f, gris, R, pipe):
        p = self.perfil
        f["zaru_nueva"] = 0
        motivo = filtro_imu(f, p)
        if motivo:
            f["filtro_zaru"] = motivo
            self.reiniciar()
            return None
        opt = self.optico.comparar(gris, f["imu_ns"], R, pipe, True)
        if self.ancla is None:
            self.ancla = f["imu_ns"]
            f["filtro_zaru"] = "ancla"
            return None
        f["zaru_flujo_px"] = opt.get("flujo_ancla_px")
        f["zaru_yaw_optico_deg"] = opt.get("yaw_optico_deg")
        if (
            opt.get("pistas_opticas", 0) < p.pistas
            or opt["error_optico_px"] > p.residuo_px
            or opt["flujo_ancla_px"] > p.flujo_px
            or abs(opt["yaw_optico_deg"]) > p.yaw_deg
        ):
            f["filtro_zaru"] = "veto_optico"
            self.reiniciar()
            return None
        dt = f["dt_s"]
        self.suma += dt * np.array([f["w_rad_s_" + k] for k in "xyz"])
        self.dt += dt
        f["zaru_duracion_s"] = self.dt
        if self.dt < p.segundos:
            f["filtro_zaru"] = "acumulando"
            return None
        media = self.suma / self.dt
        f.update(
            filtro_zaru="aceptado",
            zaru_nueva=1,
            zaru_desde_ns=self.ancla,
            **vector("zaru_media_rad_s", media),
        )
        self.reiniciar()
        return media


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
    """Residual escalar sobre la vertical expresada en el sistema de la IMU."""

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
