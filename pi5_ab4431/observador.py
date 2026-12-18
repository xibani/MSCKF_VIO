"""Lectura de estados y factores de una instancia V5, sin tocar su función de coste."""

import cv2
import numpy as np
from pi5_v4.motor import LoteV4
from pi5_v5.__main__ import PipelineV5
from vins.factores import FactorVelocidadNula
from vio.pipeline import direcciones, giro_que_mejor_explica


def angulos(R):
    """Roll, pitch, yaw en grados, para R_w_i = Rz Ry Rx."""
    return np.degrees(
        [
            np.arctan2(R[2, 1], R[2, 2]),
            np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])),
            np.arctan2(R[1, 0], R[0, 0]),
        ]
    )


def diferencia(a, b):
    return float((a - b + 180.0) % 360.0 - 180.0)


def vector(prefijo, x):
    return {f"{prefijo}_{k}": float(v) for k, v in zip("xyz", x)}


def media_giro(medidas):
    """Media temporal de los puntos medios que integró la ventana."""
    dt = np.array([m[0] for m in medidas])
    w = np.array([m[1] for m in medidas])
    if (
        not len(dt)
        or np.any(dt <= 0)
        or not np.isfinite(dt).all()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Intervalo IMU no válido")
    return float(dt.sum()), np.average(w, axis=0, weights=dt)


def giro_visual(uv0, uv1, K, dist, Rci, R0):
    """Rotación sin traslación. Convertir movimiento aparente de rayos al del cuerpo."""
    if len(uv0) < 15:
        return None
    a, b = (direcciones(u, K, dist) for u in (uv0, uv1))
    if np.linalg.svd(a, compute_uv=False)[-1] < 0.02 * np.sqrt(len(a)):
        return None
    Q = giro_que_mejor_explica(a, b)

    # Recorte determinista sin modificar el generador aleatorio de OpenCV.
    def residuo(Q):
        return np.linalg.norm(a @ Q.T - b, axis=1) * K[0, 0]

    err = residuo(Q)
    buenos = err <= max(0.3, 3 * np.median(err))
    if buenos.sum() < 15:
        return None
    Q = giro_que_mejor_explica(a[buenos], b[buenos])
    # Q = Rci R1^T R0 Rci^T
    R1 = R0 @ Rci.T @ Q.T @ Rci
    return {
        "pistas_opticas": int(buenos.sum()),
        "error_optico_px": float(np.median(residuo(Q)[buenos])),
        "yaw_optico_deg": diferencia(angulos(R1)[2], angulos(R0)[2]),
    }


class Contraste:
    """Contraste directo frente a una imagen fija de cada reposo, sin predicción IMU."""

    def __init__(self):
        self.ancla = None

    def comparar(self, gris, t, R, pipe, quieto):
        if not quieto:
            self.ancla = None
            return {}
        if self.ancla is None:
            pts = cv2.goodFeaturesToTrack(gris, 120, 0.01, 12)
            self.ancla = (t, gris.copy(), R.copy(), pts)
        inicio, original, R0, p = self.ancla
        base = {
            "ancla_ns": inicio,
            "yaw_vins_ancla_deg": diferencia(angulos(R)[2], angulos(R0)[2]),
        }
        if p is None or len(p) < 15 or inicio == t:
            return base
        # Ida y vuelta contra el mismo fotograma, sin acumular errores KLT.
        q, ok, _ = cv2.calcOpticalFlowPyrLK(
            original, gris, p, None, winSize=(21, 21), maxLevel=2
        )
        if q is None:
            return base
        atras, ok2, _ = cv2.calcOpticalFlowPyrLK(
            gris, original, q, None, winSize=(21, 21), maxLevel=2
        )
        if atras is None:
            return base
        mask = (
            (ok.ravel() > 0)
            & (ok2.ravel() > 0)
            & (np.linalg.norm((p - atras).reshape(-1, 2), axis=1) < 0.5)
        )
        u, v = p[mask, 0], q[mask, 0]
        if len(u):
            base["flujo_ancla_px"] = float(np.median(np.linalg.norm(u - v, axis=1)))
        base.update(giro_visual(u, v, pipe.K, pipe.dist, pipe.R_c_i, R0) or {})
        return base


class LoteObservado(LoteV4):
    """Tomar la instantánea ANTES de optimizar, descartar o marginalizar."""

    instante = None

    def optimizar(self, prob, iteraciones_max=None):
        pre = prob.factores_imu[-1].pre
        anterior, predicho = prob.estados[-2:]
        dt, w = media_giro(pre.medidas)
        bg = anterior.b_g.copy()
        wc = w - bg
        r0 = angulos(anterior.R_w_i)[2]
        r1 = angulos(predicho.R_w_i)[2]
        n = sum(isinstance(p, FactorVelocidadNula) for p in prob.priores)
        self.instante = dict(
            dt_s=dt,
            intervalos_imu=len(pre.medidas),
            **vector("w_rad_s", w),
            **vector("bg_pre_rad_s", bg),
            **vector("wc_rad_s", wc),
            wc_vertical_dps=float(np.degrees((anterior.R_w_i @ wc)[2])),
            dyaw_pred_deg=diferencia(r1, r0),
            yaw_pred_deg=float(r1),
            estados_opt=prob.n_estados,
            factores_imu=len(prob.factores_imu),
            factores_visuales=len(prob.factores_visuales),
            anclas=len(prob.factores_ancla),
            factores_v0=n,
            otros_priores=len(prob.priores) - n,
        )
        return super().optimizar(prob, iteraciones_max=iteraciones_max)


class Observado(PipelineV5):
    """V5 intacta en disco. Solo esta instancia utiliza el lote observado."""

    def __init__(self, *args, filas, **kwargs):
        super().__init__(*args, **kwargs)
        self.filas = filas
        self.contraste = Contraste()
        self.prev_t = None

    def preparar(self):
        super().preparar()
        if self.filtro is not None and self.filtro.inicializado:
            v = self.filtro.ventana
            if type(v.opt) is LoteV4:
                v.opt = LoteObservado(self.cfgs["vins"], self.K[0, 0])

    def nueva_imagen(self, t, gris):
        r = super().nueva_imagen(t, gris)
        if r is None:
            return r
        v = self.filtro.ventana
        e = v.estado
        roll, pitch, yaw = angulos(r["R_w_i"])
        m = r["msckf"]
        info = v.opt.instante
        v.opt.instante = None
        if self.prev_t is not None:
            if (
                info is None
                or abs(info["dt_s"] - (r["t_ns"] - self.prev_t) * 1e-9) > 1e-8
            ):
                raise ValueError(
                    "La preintegración no corresponde al intervalo entre imágenes"
                )
            info["dyaw_ajuste_deg"] = diferencia(yaw, info["yaw_pred_deg"])
        self.prev_t = r["t_ns"]
        fila = dict(
            sensor_ns=int(t),
            imu_ns=int(r["t_ns"]),
            roll_deg=float(roll),
            pitch_deg=float(pitch),
            yaw_deg=float(yaw),
            **vector("bg_rad_s", e.b_g),
            **vector("ba_m_s2", e.b_a),
            **vector("p_m", e.p_w),
            **vector("v_m_s", e.v_w),
            candidato=int(self.candidato),
            zupt=int(m["quieto"]),
            giro_puro=int(m["giro_puro"]),
            seguidos=int(r["frontend"]["seguidos"]),
            puntos_3d=int(m["usadas"]),
            rechazados=int(m["reproyeccion"]),
            coste=float(m["coste"]),
            iteraciones=int(m["iteraciones"]),
            keyframe=int(m["keyframe"]),
            marginalizacion=m["marginalizacion"],
            estados_finales=len(v.frames),
            v0_finales=len(v.zupt),
            sigma_v_nueva=v.zupt.get(v.frames[-1].id),
        )
        fila.update(info or {})
        fila.update(
            self.contraste.comparar(gris, r["t_ns"], r["R_w_i"], self, m["quieto"])
        )
        self.filas.append(fila)
        return r
