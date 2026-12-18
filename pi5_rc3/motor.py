"""Mismo estimador de 44.3.7. Quitar el KLT auxiliar de evaluación del rumbo."""

from collections import deque

from pi5_ab4437.combinada import Combinada


class SinContrasteAuxiliar:
    # Este contraste contra el ancla larga solo calcula métricas de reposos.
    # El detector vertical usa su propia instancia de Contraste de bloque corto.
    def comparar(self, *args):
        return {}


class Candidata(Combinada):
    def __init__(self, *args, filas, **kwargs):
        super().__init__(*args, filas=deque(maxlen=2), **kwargs)
        self.contraste = SinContrasteAuxiliar()
        self.registro = filas

    def nueva_imagen(self, t, gris):
        r = super().nueva_imagen(t, gris)
        if r is not None:
            f = self.filas[-1]
            self.registro.append(
                {
                    k: f.get(k)
                    for k in (
                        "sensor_ns",
                        "imu_ns",
                        "zupt",
                        "giro_puro",
                        "giro_atenuado",
                        "keyframe",
                        "zaru_nueva",
                        "peso_giro",
                        "sigma_v_nueva",
                        "zaru_activas",
                        "filtro_zaru",
                        "yaw_deg",
                        "p_m_x",
                        "p_m_y",
                        "p_m_z",
                        "v_m_s_x",
                        "v_m_s_y",
                        "v_m_s_z",
                    )
                }
            )
        return r
