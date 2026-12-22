"""Política opcional para pérdidas de textura. No cambia el cálculo de VINS."""

import numpy as np

from pi5_v3.sesion import Vigilancia

# Umbrales de ensayo. No representan una cota del error de posición.
PISTAS_RECUPERACION = 15
IMAGENES_RECUPERACION = 3
INTERVALO_MAX_NS = 150_000_000
AVISO_NS = 1_000_000_000
SIN_XYZ = ("degradado", "sin_apoyo", "recuperando")
CON_XYZ = ("ok", "local")


class Continuidad:
    """Conservar la ventana y el reloj mientras las medidas sean utilizables.

    Una pérdida total o larga deja una marca persistente hasta iniciar otro tramo.
    Volver a seguir puntos recupera el seguimiento local, sin relocalización.
    """

    def __init__(self):
        self.base = Vigilancia()
        self.ultimo_ok = None
        self.anterior = None
        self.buenas = 0
        self.perdida = False
        self.incierto = False
        self.recuperaciones = 0
        self.max_sin_apoyo_ns = 0

    def evaluar(self, r, frontend, forma):
        estado = self.base.evaluar(r)
        if estado not in ("ok", "degradado", "seguimiento_perdido"):
            return estado
        t = int(r["t_ns"])
        salto = self.anterior is not None and t - self.anterior > INTERVALO_MAX_NS
        self.anterior = t
        if estado != "ok":
            self.perdida = True
            self.buenas = 0
        if self.perdida:
            if self.ultimo_ok is not None:
                demora = t - self.ultimo_ok
                self.max_sin_apoyo_ns = max(self.max_sin_apoyo_ns, demora)
                # Cero correspondencias rompe el enlace visual incluso en un corte breve.
                self.incierto |= demora >= AVISO_NS or r["frontend"]["seguidos"] == 0
            n = r["frontend"]["seguidos"]
            if estado != "ok":
                return "sin_apoyo"
            # Los puntos nuevos se añaden detrás de los seguidos en FrontEnd.
            # Exigir cobertura en ambos ejes evita aceptar una única esquina.
            h, w = forma
            puntos = frontend.puntos[:n]
            suficiente = (
                n >= PISTAS_RECUPERACION
                and len(puntos) == n
                and np.all(np.ptp(puntos, axis=0) >= [0.20 * w, 0.20 * h])
            )
            if salto or not suficiente:
                self.buenas = 0
            self.buenas += int(suficiente)
            if self.buenas < IMAGENES_RECUPERACION:
                return "recuperando"
            if self.ultimo_ok is not None:
                self.recuperaciones += 1
            self.perdida = False
            self.buenas = 0
        self.ultimo_ok = t
        return "local" if self.incierto else "ok"
