"""Conservar la decisión como diagnóstico sin añadir la pseudomedida de giro."""

import numpy as np

from pi5_ab4432.motor import Diagnostico


class SinGiro(Diagnostico):
    def solo_gira(self, R):
        # Incluye el veto de ReposoConfirmado y la geometría original de RC2.
        decision, info = super().solo_gira(R)
        self.sombra = int(decision)
        self.detalle = info or {}
        return False, info

    def nueva_imagen(self, t, gris):
        self.sombra = 0
        self.detalle = {}
        r = super().nueva_imagen(t, gris)
        if r is not None:
            f = self.filas[-1]
            f["giro_sombra"] = self.sombra
            for k, v in self.detalle.items():
                if np.isfinite(v):
                    f["sombra_" + k] = float(v)
            if (
                f["giro_puro"]
                or f.get("zaru_activas", 0)
                or (not f["zupt"] and f["sigma_v_nueva"] is not None)
            ):
                raise ValueError("Se introdujo una restricción ajena al reposo")
        return r
