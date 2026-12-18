"""Cambiar solo la sigma de un giro ya registrado en la ventana de esta instancia."""

from pi5_ab4432.motor import Diagnostico

from .peso import ponderar


def ajustar_giro(filtro, filas, sigma):
    f = filas[-1]
    f["giro_atenuado"] = 0
    if not f["giro_puro"]:
        return
    v = filtro.ventana
    frame = v.frames[-1]
    if (
        frame.t_ns != f["imu_ns"]
        or v.zupt.get(frame.id) != sigma
        or f["sigma_v_nueva"] != sigma
    ):
        raise ValueError("El giro no está asociado al estado actual")
    datos = ponderar(f, filas[-2] if len(filas) > 1 else None, sigma)
    nueva = datos["sigma_giro_m_s"]
    if datos["giro_atenuado"]:
        # VINS guarda una única entrada por id. Se sustituye el valor antes del
        # próximo LM. Conservar la clave evita perder el keyframe de giro.
        filtro.corregir_reposo(nueva)
    if v.zupt.get(frame.id) != nueva:
        raise ValueError("No se registró la sigma solicitada")
    f.update(datos, sigma_v_nueva=nueva)


class PesoAdaptativo:
    def nueva_imagen(self, t, gris):
        r = super().nueva_imagen(t, gris)
        if r is not None:
            ajustar_giro(
                self.filtro,
                self.filas,
                self.cfgs["vio"]["giro_puro"]["sigma_velocidad_m_s"],
            )
        return r


class Adaptativo(PesoAdaptativo, Diagnostico):
    """RC2 con giro adaptativo, sin ZARU."""
