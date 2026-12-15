"""Conexión local al visor de apps.visor_web sin modificar el servidor."""

import socket
from time import monotonic_ns
import numpy as np
from apps.pi_vio import orden_reiniciar
from vio import protocolo, vista


class Enlace:
    def __init__(self, cfg, puerto_pose, contadores, vivo=True, video=True):
        self.cfg = cfg["vista"]
        self.pose = ("127.0.0.1", puerto_pose)
        self.imagen = ("127.0.0.1", self.cfg["puerto"])
        self.contadores = contadores
        self.vivo = vivo
        self.video = video
        self.emitidos = self.fotos = self.fallos = 0
        self.ultimo = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Reservar el control ANTES de iniciar la captura. Si otra instancia
        # lo usa, abortamos en vez de mezclar dos estimadores en el visor.
        try:
            self.sock.bind(("127.0.0.1", cfg["control"]["puerto"]))
            self.sock.setblocking(False)
        except OSError:
            self.sock.close()
            raise

    def close(self):
        self.sock.close()

    def enviar(self, paquete, destino):
        try:
            self.sock.sendto(paquete, destino)
            return True
        except OSError:
            self.fallos += 1
            return False

    def nueva_prueba(self):
        return orden_reiniciar(self.sock)

    def limpiar(self):
        # El visor vacía la trayectoria al retroceder el reloj. v1 admite
        # orientación sin posición. t=0 delimita sesión sin añadir un punto.
        self.enviar(protocolo.empaquetar(0, np.eye(3)), self.pose)
        self.ultimo = None

    def publicar(self, tc, gris, pipe, resultado, estado, segmento, ms):
        if estado == "ok":
            r = resultado
            paquete = protocolo.empaquetar_pose(r["t_ns"], r["R_w_i"], r["p_w"])
            self.emitidos += int(self.enviar(paquete, self.pose))
        # Hasta cinco imágenes por segundo por tiempo de sensor. No acumular
        # trabajo en otra cola ni modificar el gris usado por KLT y el mapa.
        if not self.video or (
            self.ultimo is not None and tc - self.ultimo < 199_000_000
        ):
            return
        self.ultimo = tc
        if estado == "ok":
            p = resultado["p_w"]
            fase = "ZUPT" if resultado["msckf"]["quieto"] else "Movimiento"
            texto = f"{fase}  XYZ [m] {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}"
        elif estado == "inicio":
            texto = (
                "Mantener quieta hasta el arranque"
                if pipe.arranque_vins == "reposo"
                else "Mover suavemente para inicializar"
            )
        else:
            texto = "Sin pose valida: " + estado
        edad = (monotonic_ns() - tc - pipe.t_d_ns) / 1e6
        demora = f"edad {edad:.0f} ms" if self.vivo else "reproduccion"
        errores = self.contadores.get("errores_i2c")
        i2c = str(errores.value) if errores is not None else "-"
        lineas = [
            f"VINS V3   tramo {segmento:03}   I2C {i2c}",
            texto,
            f"KLT {len(pipe.frontend.ids)}   calculo {ms:.0f} ms   {demora}",
        ]
        bgr = vista.dibujar_vista(gris, pipe.frontend, lineas, self.cfg)
        jpeg = vista.codificar_jpeg(
            bgr, self.cfg["calidad_jpeg"], protocolo.MAX_BYTES_JPEG
        )
        if jpeg is None:
            self.fallos += 1
        else:
            self.fotos += int(
                self.enviar(protocolo.empaquetar_imagen(tc, jpeg), self.imagen)
            )
