"""Peso adaptativo de la restricción de giro, sin información de la sesión ni muestras futuras."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PerfilGiro:
    velocidad_libre_sigmas: float = 0.5
    paralaje_px: tuple = (0.30, 1.50)
    aceleracion_m_s2: tuple = (0.20, 0.80)
    velocidad_anterior_m_s: tuple = (0.05, 0.15)
    max_dt_imagen_s: float = 0.15
    max_dt_imu_s: float = 0.012
    min_comunes: int = 15
    min_peso: float = 0.10


PERFIL_GIRO = PerfilGiro()


def rampa(x, limites):
    lo, hi = limites
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def vector(f, campo):
    return np.array([f[campo + "_" + k] for k in "xyz"], dtype=float)


def ponderar(f, anterior, sigma):
    """Solo para un giro ya aceptado. La velocidad se lee antes de aplicar su factor.

    dv_pred es el incremento en mundo de la preintegración usada en esta imagen.
    Incluye gravedad y corrección de sesgos. Su proyección estima el aumento de
    velocidad junto al movimiento actual, sin diferenciar poses de cámara.
    """
    if not f["giro_puro"] or f["zupt"] or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Se necesita un giro puro con sigma positiva")
    p = PERFIL_GIRO
    out = {
        "sigma_base_m_s": float(sigma),
        "sigma_giro_m_s": float(sigma),
        "peso_giro": 1.0,
        "giro_atenuado": 0,
        "motivo_peso": "sin_intervalo",
    }
    if anterior is None or "dt_s" not in f:
        return out
    dt = f["dt_s"]
    hueco = f.get("max_dt_s", math.inf)
    if (
        not 0 < dt <= p.max_dt_imagen_s
        or not 0 < hueco <= p.max_dt_imu_s
        or not math.isclose(
            (f["imu_ns"] - anterior["imu_ns"]) * 1e-9, dt, abs_tol=1e-8, rel_tol=0
        )
    ):
        out["motivo_peso"] = "tiempo_invalido"
        return out
    sep = f.get("separacion_frames", 0)
    px = f.get("paralaje_px")
    if (
        px is None
        or not math.isfinite(px)
        or px < 0
        or not math.isfinite(sep)
        or sep < 1
        or not f.get("comunes", 0) >= p.min_comunes
    ):
        out["motivo_peso"] = "sin_geometria"
        return out
    v = vector(f, "v_m_s")
    v0 = vector(anterior, "v_m_s")
    dv = vector(f, "dv_pred_m_s")
    if not np.isfinite([v, v0, dv]).all():
        raise ValueError("Velocidad o incremento inercial no finito")
    rapidez = float(np.linalg.norm(v))
    u = v / max(rapidez, 1e-12)
    acel = float(dv @ u / dt)
    previa = float(v0 @ u)
    px_img = float(px / sep)
    visual = rampa(px_img, p.paralaje_px)
    continuidad = max(
        rampa(acel, p.aceleracion_m_s2), rampa(previa, p.velocidad_anterior_m_s)
    )
    apoyo = min(visual, continuidad)
    exceso = max(0.0, rapidez / sigma - p.velocidad_libre_sigmas)
    peso = max(p.min_peso, 1.0 / (1.0 + (apoyo * exceso) ** 2))
    out.update(
        rapidez_m_s=rapidez,
        anterior_proyectada_m_s=previa,
        aceleracion_proyectada_m_s2=acel,
        paralaje_por_imagen_px=px_img,
        apoyo_visual=visual,
        apoyo_dinamico=continuidad,
        peso_giro=peso,
        sigma_giro_m_s=sigma / math.sqrt(peso),
        giro_atenuado=int(peso < 1.0),
        motivo_peso="atenuado" if peso < 1 else "nominal",
    )
    return out


def ajustar_giro(filtro, filas, sigma):
    f = filas[-1]
    f["giro_atenuado"] = 0
    if not f["giro_puro"]:
        return
    v = filtro.ventana
    frame = v.frames[-1]
    if (
        frame.t_ns != f["imu_ns"]
        or v.zupt.get(frame.id) != sigma
        or f["sigma_v_nueva"] != sigma
    ):
        raise ValueError("El giro no está asociado al estado actual")
    datos = ponderar(f, filas[-2] if len(filas) > 1 else None, sigma)
    nueva = datos["sigma_giro_m_s"]
    if datos["giro_atenuado"]:
        # VINS guarda una única entrada por id. Se sustituye el valor antes del
        # próximo LM. Conservar la clave evita perder el keyframe de giro.
        filtro.corregir_reposo(nueva)
    if v.zupt.get(frame.id) != nueva:
        raise ValueError("No se registró la sigma solicitada")
    f.update(datos, sigma_v_nueva=nueva)
