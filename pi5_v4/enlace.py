"""Las poses se envían en el hilo del filtro. El vídeo solo conserva el último trabajo."""

from types import SimpleNamespace
from threading import Condition, Thread
from time import monotonic_ns
from pi5_v3.enlace import Enlace as Base
from vio import protocolo, vista


class Video:
    def __init__(self, emitir):
        self.cv = Condition()
        self.pendiente = None
        self.cerrar = False
        self.omitidos = 0
        self.emitir = emitir
        self.hilo = Thread(target=self.bucle, name="JPEG", daemon=True)
        self.hilo.start()

    def poner(self, tarea):
        with self.cv:
            if self.pendiente is not None:
                self.omitidos += 1
            self.pendiente = tarea
            self.cv.notify()

    def bucle(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.cerrar or self.pendiente is not None)
                if self.pendiente is None:
                    return
                tarea, self.pendiente = self.pendiente, None
            self.emitir(*tarea)

    def close(self):
        with self.cv:
            self.cerrar = True
            self.cv.notify()
        self.hilo.join()


class Enlace(Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tramo_actual = None
        self.worker = Video(self.codificar) if self.video and self.vivo else None

    def close(self):
        if self.worker:
            self.worker.close()
            print(
                "Imágenes de vídeo sustituidas por otras más recientes",
                self.worker.omitidos,
            )
        super().close()

    def limpiar(self):
        self.tramo_actual = None
        super().limpiar()

    def publicar(self, tc, gris, pipe, resultado, estado, segmento, ms):
        self.tramo_actual = segmento
        if estado == "ok":
            r = resultado
            self.emitidos += int(
                self.enviar(
                    protocolo.empaquetar_pose(r["t_ns"], r["R_w_i"], r["p_w"]),
                    self.pose,
                )
            )
        if not self.video or (
            self.ultimo is not None and tc - self.ultimo < 199_000_000
        ):
            return
        self.ultimo = tc
        texto = "Sin pose valida: " + estado
        if estado == "inicio":
            texto = (
                "Mantener quieta"
                if pipe.arranque_vins == "reposo"
                else "Mover suavemente"
            )
        if estado == "ok":
            x, y, z = r["p_w"]
            fase = "ZUPT" if r["msckf"]["quieto"] else "Movimiento"
            texto = f"{fase} XYZ [m] {x:+.3f} {y:+.3f} {z:+.3f}"
        edad = (monotonic_ns() - tc - pipe.t_d_ns) / 1e6
        demora = f"edad {edad:.0f} ms" if self.vivo else "reproduccion"
        contador = self.contadores.get("errores_i2c")
        errores = contador.value if contador else "-"
        lineas = [
            f"VINS V4  tramo {segmento:03}  I2C {errores}",
            texto,
            f"KLT {len(pipe.frontend.ids)}  calculo {ms:.0f} ms  {demora}",
        ]
        # La cámara ya entrega una copia del plano Y. Copiar las colas de
        # píxeles impide que KLT modifique las pistas durante el dibujo.
        n = self.cfg["cola_pista"]
        pistas = {
            i: Pista(p.uv[-n:], p.longitud()) for i, p in pipe.frontend.activas.items()
        }
        tarea = (segmento, tc, gris, SimpleNamespace(activas=pistas), lineas)
        if getattr(self, "worker", None):
            self.worker.poner(tarea)
        else:
            self.codificar(*tarea)

    def codificar(self, segmento, tc, gris, frontend, lineas):
        try:
            bgr = vista.dibujar_vista(gris, frontend, lineas, self.cfg)
            jpeg = vista.codificar_jpeg(
                bgr, self.cfg["calidad_jpeg"], protocolo.MAX_BYTES_JPEG
            )
            if jpeg is None:
                self.fallos += 1
            elif segmento == self.tramo_actual:
                self.fotos += int(
                    self.enviar(protocolo.empaquetar_imagen(tc, jpeg), self.imagen)
                )
        except Exception as exc:
            self.fallos += 1
            if self.fallos < 4:
                print("Error de vídeo", exc, flush=True)


class Pista:
    def __init__(self, uv, n):
        self.uv = uv
        self.n = n

    def longitud(self):
        return self.n
