"""Un único recorrido con cuatro pasos como máximo. La copia de dos no se propaga."""

import numpy as np

from pi5_ab4431.observador import vector
from pi5_ab44310.punto import copiar
from pi5_ab44311.admision import Ensayo
from pi5_v4.motor import LoteV4


def verificar_historial(dos, cuatro):
    h2, h4 = dos["historial"], cuatro["historial"]
    for info, h, n in ((dos, h2, 2), (cuatro, h4, 4)):
        if not (
            1 <= len(h) <= n + 1
            and len(h) == info["iteraciones"] + 1
            and np.isfinite(h).all()
        ):
            raise ValueError("Historial de LM inválido")
    if len(h4) < len(h2) or not np.allclose(h2, h4[: len(h2)], atol=1e-10, rtol=1e-10):
        raise ValueError("Los pasos comunes de LM no coinciden")
    if dos["motivo"] != "iteraciones_max" and len(h2) != len(h4):
        raise ValueError("Terminación incoherente de LM")


def contrastar(prob, normal, cfg, focal):
    hermano = copiar(prob, True)
    p0 = prob.estados[-2].p_w.copy()
    cuatro = normal(prob, iteraciones_max=4)
    dos = LoteV4(cfg, focal).optimizar(hermano, iteraciones_max=2)
    verificar_historial(dos, cuatro)
    dp = 1000 * (prob.estados[-1].p_w - hermano.estados[-1].p_w)
    dv = 1000 * (prob.estados[-1].v_w - hermano.estados[-1].v_w)
    if not np.isfinite([dp, dv]).all():
        raise ValueError("Estado no finito")
    if cuatro["iteraciones"] == dos["iteraciones"] and not np.allclose(
        [dp, dv], 0, rtol=0, atol=1e-7
    ):
        raise ValueError("Diferencias sin pasos adicionales")
    datos = {
        **vector("delta_local_mm", dp),
        **vector("delta_local_v_mm_s", dv),
        **vector("revision_anterior_m", prob.estados[-2].p_w - p0),
        "delta_local_mm": float(np.linalg.norm(dp)),
        "coste_inicial": float(dos["coste_inicial"]),
        "pasos_extra": cuatro["iteraciones"] - dos["iteraciones"],
    }
    for suf, info in [("2", dos), ("4", cuatro)]:
        datos["iter_" + suf] = info["iteraciones"]
        datos["coste_" + suf] = float(info["coste_final"])
        datos["motivo_" + suf] = info["motivo"]
        datos["reintegraciones_" + suf] = int(info["reintegraciones"])
    return cuatro, datos


class Cuatro(Ensayo):
    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if getattr(self, "_objeto", None) is v.opt:
            return
        self._objeto = v.opt
        normal = v.opt.optimizar

        def observar(prob, iteraciones_max=None):
            if iteraciones_max != 2:
                raise ValueError("Se necesita el perfil de dos iteraciones")
            info, self._costes = contrastar(
                prob, normal, self.cfgs["vins"], self.K[0, 0]
            )
            return info

        v.opt.optimizar = observar

    def nueva_imagen(self, t, gris):
        self._costes = {}
        r = super().nueva_imagen(t, gris)
        if r is not None:
            f = self.filas[-1]
            fila = self.registro[-1]
            fila.update(self._costes)
            fila["imagen"] = len(self.registro)
            for k, val in f.items():
                if k.startswith(("dp_", "dv_", "ba_m_s2_", "bg_rad_s_")) or k in (
                    "dt_s",
                    "iteraciones",
                    "factores_v0",
                    "roll_deg",
                    "pitch_deg",
                ):
                    fila[k] = val
        return r
