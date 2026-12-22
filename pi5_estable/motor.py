"""Motor de campo. Cada instancia conserva exclusivamente el estado de su tramo."""

from collections import deque

import numpy as np

from pi5_v4.motor import LoteV4
from pi5_v5.__main__ import PipelineV5
from vio.constantes import G

from .giro import ajustar_giro
from .optica import angulos, media_giro, vector
from .triangulacion import revisar
from .vertical import Detector, FactorZaru, eje_imu, instalar_vertical


class LoteEstable(LoteV4):
    """Medidas previas a LM que usan el detector y el peso adaptativo."""

    instante = None
    medir_apoyo = False

    def optimizar(self, prob, iteraciones_max=None):
        previo, pred = prob.estados[-2:]
        medidas = prob.factores_imu[-1].pre.medidas
        dt, w, a = map(np.asarray, zip(*medidas))
        duracion, media = media_giro(medidas)
        self.instante = dict(
            dt_s=duracion,
            max_dt_s=float(dt.max()),
            std_w_dps=float(np.degrees(w.std(axis=0).max())),
            std_a=float(a.std(axis=0).max()),
            residual_g=float(np.linalg.norm(np.average(a, axis=0, weights=dt)) - G),
            factores_visuales=len(prob.factores_visuales),
            zaru_activas=sum(isinstance(pr, FactorZaru) for pr in prob.priores),
            **vector("w_rad_s", media),
            **vector("wc_rad_s", media - previo.b_g),
            **vector("dv_pred_m_s", pred.v_w - previo.v_w),
        )
        if self.medir_apoyo:
            ultimo = len(prob.estados) - 1
            self.instante["factores_actual"] = sum(f.j == ultimo for f in prob.factores_visuales)
        return super().optimizar(prob, iteraciones_max)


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


class Motor(PipelineV5):
    """Orden por imagen de CAMPO: triangulación, ajuste, ZARU y peso de giro."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.filas = deque(maxlen=2)
        self.bloque = Detector()
        self.verticales = None
        self._instalada = None
        self._evento = {}

    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if self._instalada is v:
            return
        v.opt = LoteEstable(self.cfgs["vins"], self.K[0, 0])
        v.opt.medir_apoyo = getattr(self, "medir_apoyo", False)
        self._instalada = v
        normal = v._triangular_pendientes

        def triangular():
            ids = {p.id for p in v.puntos.values() if p.theta is None}
            cuentas = normal()
            # El giro actual se decide después de LM. Solo usar la decisión anterior.
            previa = bool(self.filas and self.filas[-1]["giro_puro"])
            self._evento = revisar(v, ids, previa, cuentas)
            return cuentas

        v._triangular_pendientes = triangular

    def nueva_imagen(self, t, gris):
        self._evento = {}
        r = super().nueva_imagen(t, gris)
        if r is None:
            return None
        v = self.filtro.ventana
        info, v.opt.instante = v.opt.instante, None
        if self.filas and (
            info is None
            or abs(info["dt_s"] - (r["t_ns"] - self.filas[-1]["imu_ns"]) * 1e-9) > 1e-8
        ):
            raise ValueError(
                "La preintegración no corresponde al intervalo entre imágenes"
            )
        m = r["msckf"]
        f = dict(
            sensor_ns=int(t),
            imu_ns=int(r["t_ns"]),
            yaw_deg=float(angulos(r["R_w_i"])[2]),
            **vector("p_m", v.estado.p_w),
            **vector("v_m_s", v.estado.v_w),
            zupt=int(m["quieto"]),
            giro_puro=int(m["giro_puro"]),
            seguidos=int(r["frontend"]["seguidos"]),
            puntos_3d=int(m["usadas"]),
            rechazados=int(m["reproyeccion"]),
            coste=float(m["coste"]),
            keyframe=int(m["keyframe"]),
            marginalizacion=m["marginalizacion"],
            sigma_v_nueva=v.zupt.get(v.frames[-1].id),
        )
        f.update(info or {})
        f.update(geometria(v))
        self.filas.append(f)
        if self.verticales is None:
            self.verticales = instalar_vertical(v)
        media = self.bloque.paso(f, gris, r["R_w_i"], self)
        if media is not None:
            self.verticales[v.frames[-1].id] = (
                media.copy(),
                self.bloque.perfil.sigma_rad_s,
                eje_imu(r["R_w_i"]),
            )
        ajustar_giro(
            self.filtro,
            self.filas,
            self.cfgs["vio"]["giro_puro"]["sigma_velocidad_m_s"],
        )
        f.update(self._evento)
        if self._evento.get("aplazada") and (f["puntos_3d"] or f["factores_visuales"]):
            raise ValueError("Un punto aplazado entró en el ajuste")
        return r
