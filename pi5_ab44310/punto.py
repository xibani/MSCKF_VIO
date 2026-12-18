"""Medir el efecto de una pista 3D sin realimentar su alternativa a la trayectoria."""

from copy import deepcopy

import numpy as np

from pi5_ab4431.observador import vector
from pi5_rc3.motor import Candidata
from pi5_v4.motor import LoteV4
from vins.optimizador import ProblemaLote


def copiar(prob, con_punto):
    # Las preintegraciones nativas incluyen vistas de memoria y una función C.
    # Usar su copia profunda específica antes de cualquier reintegración de LM.
    memo = {id(f.pre): f.pre.copia() for f in prob.factores_imu}
    if con_punto:
        return deepcopy(prob, memo)
    return ProblemaLote(
        prob.estados,
        [],
        deepcopy(prob.factores_imu, memo),
        [],
        None,
        prob.R_i_c.copy(),
        prob.p_i_c.copy(),
        priores=deepcopy(prob.priores),
    )


def geometria(prob, focal):
    p = prob.puntos[0]
    vistas = [(p.ancla, p.xy_ancla)] + [(f.j, f.xy_j) for f in prob.factores_visuales]
    rayos = np.array(
        [prob.estados[j].R_w_i @ prob.R_i_c @ np.r_[xy, 1.0] for j, xy in vistas]
    )
    rayos /= np.linalg.norm(rayos, axis=1)[:, None]
    ang = np.degrees(np.arccos(np.clip((rayos @ rayos.T).min(), -1.0, 1.0)))
    errores = []
    for f in prob.factores_visuales:
        residual, _, _, _, z = f.evaluar(
            prob.estados[p.ancla],
            prob.estados[f.j],
            prob.thetas[0],
            prob.R_i_c,
            prob.p_i_c,
        )
        if z > 0:
            errores.append(float(focal * np.linalg.norm(residual)))
    return {
        "paralaje_grados": float(ang),
        "observaciones": len(vistas),
        "profundidad_ancla_m": float(1.0 / prob.thetas[0, 2]),
        "max_residuo_px": max(errores, default=None),
    }


def aislar(prob, normal, cfg, focal, iteraciones):
    if prob.n_puntos != 1:
        return normal(prob, iteraciones_max=iteraciones), {}
    previo = prob.estados[-2].p_w.copy()
    pred = prob.estados[-1].p_w.copy()
    # Copias hermanas del MISMO estado de entrada. El control de igualdad
    # detecta cualquier diferencia de la copia respecto al optimizador real.
    con = copiar(prob, True)
    sin = copiar(prob, False)
    antes = geometria(con, focal)
    real = normal(prob, iteraciones_max=iteraciones)
    LoteV4(cfg, focal).optimizar(con, iteraciones_max=iteraciones)
    LoteV4(cfg, focal).optimizar(sin, iteraciones_max=iteraciones)
    for x, y in zip(con.estados, prob.estados):
        for k in ("p_w", "v_w", "R_w_i", "b_g", "b_a"):
            if not np.allclose(getattr(x, k), getattr(y, k), atol=1e-10, rtol=0):
                raise ValueError("La copia con punto no reproduce el estado de RC3")
    if not np.allclose(con.thetas, prob.thetas, atol=1e-10, rtol=0):
        raise ValueError("La copia no reproduce la geometría")
    p = prob.estados[-1].p_w
    s = sin.estados[-1].p_w
    if not np.isfinite(s).all():
        raise ValueError("Alternativa no finita")
    info = {"copia_verificada": 1}
    for k, v in (
        ("prediccion", pred - previo),
        ("paso_con", p - previo),
        ("paso_sin", s - previo),
        ("ajuste_con", p - pred),
        ("ajuste_sin", s - pred),
        ("efecto_local", p - s),
    ):
        info.update(vector(k + "_mm", 1000 * v))
        info[k + "_mm"] = float(1000 * np.linalg.norm(v))
    for pref, datos in [("antes", antes), ("despues", geometria(prob, focal))]:
        info.update({pref + "_" + k: v for k, v in datos.items()})
    return real, info


class Sonda(Candidata):
    """Instrumentación local de la instancia de RC3. No modifica clases globales."""

    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if getattr(self, "_observado", None) is v.opt:
            return
        self._observado = v.opt
        normal = v.opt.optimizar

        def medir(prob, iteraciones_max=None):
            informe, self._info = aislar(
                prob, normal, self.cfgs["vins"], self.K[0, 0], iteraciones_max
            )
            if self._info:
                ids = [
                    p.id
                    for p in v.puntos.values()
                    if p.theta is not None and len(p.obs) >= 2
                ]
                if len(ids) != 1:
                    raise ValueError("Identidad del punto ambigua")
                self._info["id_pista"] = int(ids[0])
                self._info["id_ancla"] = int(v.frames[prob.puntos[0].ancla].id)
            return informe

        v.opt.optimizar = medir

    def nueva_imagen(self, t, gris):
        self._info = {}
        r = super().nueva_imagen(t, gris)
        if r is not None:
            f = self.filas[-1]
            self.registro[-1].update(
                {
                    k: f.get(k)
                    for k in (
                        "seguidos",
                        "puntos_3d",
                        "rechazados",
                        "coste",
                        "factores_visuales",
                        "iteraciones",
                        "marginalizacion",
                        "paralaje_px",
                        "max_dt_s",
                    )
                }
            )
            self.registro[-1].update(self._info)
        return r
