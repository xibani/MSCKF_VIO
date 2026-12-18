"""Contraste local del factor de giro en copias independientes. La rama real se conserva."""

import numpy as np

from pi5_ab4431.observador import vector
from pi5_ab44310.punto import copiar
from pi5_ab44311.admision import Ensayo
from pi5_v4.motor import LoteV4
from vins.factores import FactorVelocidadNula


def indices_giro(prob, frames, historial):
    # La clasificación se hace al cerrar la imagen y afecta a la siguiente ventana.
    indices = set()
    quietos = set()
    for f in prob.priores:
        if not isinstance(f, FactorVelocidadNula):
            continue
        i = f.indices[0]
        dato = historial.get(frames[i].t_ns)
        if dato is None or int(dato["giro_puro"]) + int(dato["zupt"]) != 1:
            raise ValueError("No se puede identificar la restricción de velocidad")
        if dato["giro_puro"]:
            indices.add(i)
        else:
            quietos.add(i)
    return indices, quietos


def quitar(prob, indices):
    q = copiar(prob, True)
    q.priores = [
        f
        for f in q.priores
        if not (isinstance(f, FactorVelocidadNula) and f.indices[0] in indices)
    ]
    if len(prob.priores) - len(q.priores) != len(indices):
        raise ValueError("Recuento incoherente de restricciones de giro")
    return q


def comprobar_copia(prob, control):
    for x, y in zip(prob.estados, control.estados, strict=True):
        for k in ("p_w", "v_w", "R_w_i", "b_g", "b_a"):
            if not np.allclose(getattr(x, k), getattr(y, k), rtol=0, atol=1e-10):
                raise ValueError("La copia no reproduce el estado de referencia")
    if not np.allclose(prob.thetas, control.thetas, rtol=0, atol=1e-10):
        raise ValueError("Geometría de control distinta")


class Sonda(Ensayo):
    def __init__(self, *args, **kw):
        self._hist = {}
        self._lectura = {}
        super().__init__(*args, **kw)

    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if getattr(self, "_observado", None) is v.opt:
            return
        self._observado = v.opt
        normal = v.opt.optimizar

        def observar(prob, iteraciones_max=None):
            indices, quietos = indices_giro(prob, v.frames, self._hist)
            medidas = {
                "n_giro_activos": len(indices),
                "n_reposo_activos": len(quietos),
                "imagenes_giro": " ".join(
                    str(self._hist[v.frames[i].t_ns]["imagen"]) for i in sorted(indices)
                ),
            }
            anterior = prob.estados[-2].p_w.copy()
            if indices:
                ctrl = copiar(prob, True)
                alt = quitar(prob, indices)
            info = normal(prob, iteraciones_max=iteraciones_max)
            medidas.update(
                vector("revision_anterior_m", prob.estados[-2].p_w - anterior)
            )
            if indices:
                for q in (ctrl, alt):
                    LoteV4(self.cfgs["vins"], self.K[0, 0]).optimizar(
                        q, iteraciones_max=iteraciones_max
                    )
                comprobar_copia(prob, ctrl)
                dif = prob.estados[-1].p_w - alt.estados[-1].p_w
                dv = prob.estados[-1].v_w - alt.estados[-1].v_w
                if not np.isfinite([dif, dv]).all():
                    raise ValueError("Contraste local no finito")
                medidas.update(
                    vector("efecto_local_mm", dif * 1000),
                    **vector("efecto_local_v_mm_s", dv * 1000),
                    efecto_local_mm=float(np.linalg.norm(dif) * 1000),
                    copia_verificada=1,
                )
            self._lectura = medidas
            return info

        v.opt.optimizar = observar

    def nueva_imagen(self, t, gris):
        self._lectura = {}
        r = super().nueva_imagen(t, gris)
        if r is not None:
            f = self.filas[-1]
            fila = self.registro[-1]
            fila.update(self._lectura)
            fila["imagen"] = len(self.registro)
            for k, val in f.items():
                if k.startswith(("dp_", "dv_", "ba_m_s2_", "bg_rad_s_")) or k in (
                    "dt_s",
                    "iteraciones",
                    "zaru_activas",
                    "factores_v0",
                    "motivo_peso",
                    "paralaje_por_imagen_px",
                    "apoyo_visual",
                    "apoyo_dinamico",
                    "roll_deg",
                    "pitch_deg",
                ):
                    fila[k] = val
            self._hist[fila["imu_ns"]] = fila
        return r
