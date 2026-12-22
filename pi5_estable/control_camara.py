"""46.2.3. Usar solo desde el hilo propietario de Picamera2."""

from time import perf_counter_ns

from vio.exposicion import Limites, Regulador
from .observacion import luminancia


class ControlCamara:
    def __init__(self, cam, cfg):
        self.cam = cam
        self.aviso = False
        self.orden_id = 0
        self.limites = Limites.desde(cam.camera_controls, cfg)
        self.reg = Regulador(self.limites)

    def inicializar(self, md, exp, gan):
        # Esperar también confirmación de la orden manual de arranque.
        self.reg.pendiente = (exp, gan)
        self.reg.envio = int(md["SensorTimestamp"]) if "SensorTimestamp" in md else None

    def medir(self, gris, md):
        if self.reg.pendiente and self.reg.envio is None:
            self.reg.envio = int(md["SensorTimestamp"])
        inicio = perf_counter_ns()
        y = luminancia(gris)
        # Cola >=235 como indicador conservador, también con Y de rango limitado.
        d = self.reg.paso(int(md["SensorTimestamp"]), md.get("ExposureTime"),
                          md.get("AnalogueGain"), y[2], y[9])
        fallo = ""
        if d.orden is not None:
            t, g = d.orden
            try:
                self.cam.set_controls({"ExposureTime": t, "AnalogueGain": g})
            except (RuntimeError, ValueError, TypeError, OSError, KeyError) as exc:
                fallo = str(exc)
                d = self.reg.suspender("error_control")
            else:
                self.orden_id += 1
        if self.reg.bloqueo and not self.aviso:
            print("Control adaptativo suspendido", d.estado, fallo, flush=True)
            self.aviso = True
        t, g = self.reg.pendiente or (None, None)
        return y, (d.estado, d.error_ev, self.orden_id, t, g,
                   (perf_counter_ns() - inicio) / 1e3, fallo)