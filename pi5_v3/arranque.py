"""Arranque en reposo y diagnóstico de las marcas reales de la IMU."""

from pathlib import Path
import numpy as np
from vio.calibracion_imu import corregir_acelerometro
from vio.constantes import G


def adaptador(numero, raiz=Path("/sys/bus/i2c/devices")):
    """No presentar una ruta inexistente como si se hubiera verificado."""
    bus = raiz / f"i2c-{numero}"
    return str(bus.resolve(strict=True)) if bus.exists() else None


class Arranque:
    """Una instancia por tramo. No se toca el arranque visual-inercial."""

    def __init__(self):
        self.pendientes = []

    def entregar(self, pipe, tramo):
        if pipe.arranque_vins != "reposo" or pipe.filtro is not None:
            for m in tramo:
                pipe.nueva_imu(*m)
            return None

        # La última muestra está en t_cámara + t_d. Reservarla para la
        # propagación, pues el pipeline descarta fotos en t <= t_filtro.
        buf = self.pendientes
        buf.extend(tramo)
        dur = pipe.cfgs["vio"]["inicializacion"]["t_reposo_s"]
        if len(buf) < 3 or (buf[-2][0] - buf[0][0]) / 1e9 < dur:
            return None
        limite = buf[-2][0] - round(dur * 1e9)
        k = max(0, int(np.searchsorted([m[0] for m in buf], limite, side="right")) - 1)
        ventana = buf[k:]
        self.pendientes = []
        inicio = None
        for m in ventana:
            pipe.nueva_imu(*m)
            if inicio is None and pipe.filtro is not None:
                inicio = int(pipe.filtro.t_ns)
        if inicio is None:
            # El detector original rechazó el reposo. No conservar el resto
            # de ese intento al iniciar una ventana completamente nueva.
            pipe.reposo.clear()
            return None
        a = np.stack([m[2] for m in ventana if m[0] <= inicio])
        if pipe.calib_acc is not None:
            a = corregir_acelerometro(a, *pipe.calib_acc)
        g = float(np.linalg.norm(a.mean(axis=0)))
        dt = (ventana[-1][0] - inicio) / 1e9
        return dict(
            espera_ms=1000 * dt,
            g_media=g,
            residual_m_s2=g - G,
            z_modelo_mm=500 * (g - G) * dt**2,
            inicio_ns=inicio,
        )


def observar(eventos, registro, estadisticas):
    """Medir antes de interpolar. Un hueco por sí solo no identifica la causa."""
    anterior = None
    registro.writerow(["t_previo_ns", "t_actual_ns", "intervalo_ms"])
    for evento in eventos:
        if evento[0] == "imu":
            t = int(evento[1])
            if anterior is not None:
                d = (t - anterior) / 1e6
                estadisticas["hueco_max_ms"] = max(d, estadisticas["hueco_max_ms"])
                if d > 7.5:
                    estadisticas["intervalos_mayores_7_5ms"] += 1
                    registro.writerow([anterior, t, d])
            anterior = t
        yield evento
