"""Reproducción aislada. El control comparte el algoritmo exacto de la RC2."""

import hashlib
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from pi5_ab4431.__main__ import HUELLA, app, procesar, reproducir
from pi5_ab4431.observador import LoteObservado, Observado, vector
from vio.constantes import G

from .zaru import Detector, FactorZaru, instalar


class Lote(LoteObservado):
    def optimizar(self, prob, iteraciones_max=None):
        # El último factor cubre el intervalo actual antes de descartar frames.
        previo, pred = prob.estados[-2:]
        medidas = prob.factores_imu[-1].pre.medidas
        dt, w, a = map(np.asarray, zip(*medidas))
        extra = dict(
            max_dt_s=float(dt.max()),
            std_w_dps=float(np.degrees(w.std(axis=0).max())),
            std_a=float(a.std(axis=0).max()),
            residual_g=float(np.linalg.norm(np.average(a, axis=0, weights=dt)) - G),
            zaru_activas=sum(isinstance(pr, FactorZaru) for pr in prob.priores),
            **vector("dp_pred_m", pred.p_w - previo.p_w),
            **vector("dv_pred_m_s", pred.v_w - previo.v_w),
        )
        pos = pred.p_w.copy()
        vel = pred.v_w.copy()
        r = super().optimizar(prob, iteraciones_max)
        extra.update(
            **vector("dp_ajuste_m", prob.estados[-1].p_w - pos),
            **vector("dv_ajuste_m_s", prob.estados[-1].v_w - vel),
        )
        self.instante["otros_priores"] -= extra["zaru_activas"]
        self.instante.update(extra)
        return r


def geometria(v):
    # La última imagen siempre queda en la ventana. Este indicador compara
    # observaciones con el frame retenido anterior, que puede no ser consecutivo.
    if len(v.frames) < 2:
        return {}
    a, b = v.frames[-2:]
    comunes = sorted(a.obs.keys() & b.obs.keys())
    info = {"comunes": len(comunes), "separacion_frames": b.id - a.id}
    if comunes:
        Q = v.R_c_i @ b.estado.R_w_i.T @ a.estado.R_w_i @ v.R_i_c
        rayos = np.c_[[a.obs[k] for k in comunes], np.ones(len(comunes))] @ Q.T
        ok = rayos[:, 2] > 1e-6
        if ok.any():
            xy = np.array([b.obs[k] for k in comunes])[ok]
            info["paralaje_px"] = float(
                v.focal
                * np.median(np.linalg.norm(xy - rayos[ok, :2] / rayos[ok, 2:], axis=1))
            )
    return info


class Diagnostico(Observado):
    def __init__(self, *args, zaru=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.detector = Detector() if zaru else None
        self.medidas = None

    def preparar(self):
        super().preparar()
        if self.filtro is not None and self.filtro.inicializado:
            v = self.filtro.ventana
            if type(v.opt) is LoteObservado:
                v.opt = Lote(self.cfgs["vins"], self.K[0, 0])
                if self.detector:
                    self.medidas = instalar(v)

    def nueva_imagen(self, t, gris):
        r = super().nueva_imagen(t, gris)
        if r is not None:
            v = self.filtro.ventana
            f = self.filas[-1]
            f.update(geometria(v))
            if self.detector:
                media = self.detector.paso(f, gris, r["R_w_i"], self)
                if media is not None:
                    # La decisión se toma tras el ajuste, como la ZUPT de RC2.
                    self.medidas[v.frames[-1].id] = (
                        media,
                        self.detector.perfil.sigma_rad_s,
                    )
        return r


def ejecutar(entrada, salida, filas, zaru):
    cv2.setNumThreads(1)
    cfg = {
        n: app.cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = {"tipo": "vins", "inicializacion_vins": "reposo"}
    cfg["frontend"]["deteccion"]["max_puntos"] = 80
    cfg["vins"]["ventana"]["iteraciones_max"] = 2
    K, dist, tamano = app.cargar_intrinsecos()
    ext = app.cargar_config("camara_imu")
    R = np.array(ext["R_i_c"], float).T
    t = -R @ np.array(ext["p_i_c_m"], float)
    td = int(ext["t_d_ns"])
    yaml = Path(app.__file__).with_name("imu_piloto.yaml")
    if hashlib.sha256(yaml.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != HUELLA:
        raise ValueError("YAML diferente de la calibración piloto")
    calib = app.cargar_calibracion_imu(ruta=yaml)
    app.cargar()

    def crear():
        return Diagnostico(K, dist, R, t, td, cfg, calib, filas=filas, zaru=zaru)

    with closing(reproducir(entrada)) as eventos:
        return procesar(
            eventos,
            crear,
            tamano,
            salida,
            rapido=True,
            mapa=False,
            vivo=False,
            enlace=None,
        )
