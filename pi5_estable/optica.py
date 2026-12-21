"""Comprobación de reposo sobre un ancla visual de corta duración."""

import cv2
import numpy as np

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
