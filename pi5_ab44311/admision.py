"""Solo en esta instancia. Aplazar la profundidad conserva la pista y sus medidas."""

import numpy as np

from pi5_rc3.motor import Candidata
from vins.factores import punto_en_camara_j


def revisar(v, pendientes, giro_previo, cuentas):
    if not cuentas["triangulados"]:
        return {}
    activos = [p for p in v.puntos.values() if p.theta is not None and len(p.obs) >= 2]
    if len(activos) != 1 or activos[0].id not in pendientes:
        return {}
    p = activos[0]
    estados = {f.id: f.estado for f in v.frames}
    limite = float(v.cfg_v["rechazo_px"])
    if not (
        np.isfinite(limite)
        and limite > 0
        and np.isfinite(p.theta).all()
        and p.theta[2] > 0
    ):
        raise ValueError("Configuración o triangulación inválida")
    errores = []
    for i, xy in p.obs.items():
        if i == p.ancla:
            continue
        c = punto_en_camara_j(estados[p.ancla], estados[i], p.theta, v.R_i_c, v.p_i_c)[
            "P_cj"
        ]
        if not np.isfinite(c).all() or c[2] <= 0:
            raise ValueError("Proyección no válida en la comprobación previa")
        e = float(v.focal * np.linalg.norm(c[:2] / c[2] - xy))
        if not np.isfinite(e):
            raise ValueError("Residuo no finito")
        errores.append((e, int(i)))
    error, peor = max(errores)
    aplazar = bool(giro_previo and error > limite)
    datos = {
        "pista": int(p.id),
        "ancla": int(p.ancla),
        "observaciones": len(p.obs),
        "profundidad_m": float(1 / p.theta[2]),
        "peor_vista": peor,
        "max_px": error,
        "mediana_px": float(np.median([e for e, i in errores])),
        "sobre_limite": sum(e > limite for e, i in errores),
        "limite_px": limite,
        "giro_previo": int(giro_previo),
        "aplazada": int(aplazar),
    }
    if aplazar:
        # Antes de construir el problema, también antes de marginalizar.
        p.theta = None
        cuentas["triangulados"] -= 1
        cuentas["aplazados"] = 1
    return datos


class Ensayo(Candidata):
    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if getattr(self, "_instalada", None) is v:
            return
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
        if r is not None:
            f = self.filas[-1]
            self.registro[-1].update(
                {
                    k: f.get(k)
                    for k in (
                        "puntos_3d",
                        "seguidos",
                        "rechazados",
                        "coste",
                        "factores_visuales",
                        "marginalizacion",
                        "paralaje_px",
                        "max_dt_s",
                    )
                }
            )
            self.registro[-1].update(self._evento)
            if self._evento.get("aplazada") and (
                f["puntos_3d"] or f["factores_visuales"]
            ):
                raise ValueError("Un punto aplazado entró en el ajuste")
        return r
