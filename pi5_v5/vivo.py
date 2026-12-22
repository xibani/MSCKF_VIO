"""Adquisición de V5. Un lector IMU y un único propietario de Picamera2."""

import multiprocessing as mp
import os
import signal
from contextlib import closing, contextmanager
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

from captura import camara, mpu6050, proceso_imu
from captura.reloj import ahora_ns
from vio.config import cargar_config


class Parada:
    """La señal solo deja una marca. Terminar fuera de escrituras y cerrojos."""

    motivo = None

    def solicitar(self, numero, marco):
        self.motivo = signal.Signals(numero).name

    @contextmanager
    def instalar(self):
        anteriores = {}
        try:
            for numero in (signal.SIGINT, signal.SIGTERM):
                anteriores[numero] = signal.signal(numero, self.solicitar)
            yield
        finally:
            for numero, manejador in anteriores.items():
                signal.signal(numero, manejador)


def _muestras(bus, cfg, ajustes, parar, errores, contador):
    # La espera original solo vuelve si hay dato. Consultar también la parada
    # cuando INT_STATUS nunca se activa o hay errores I2C consecutivos.
    direccion = cfg["direccion"]
    while not parar.is_set():
        try:
            estado = bus.read_byte_data(direccion, mpu6050.REG_INT_STATUS)
            if not (estado & mpu6050.INT_DATA_RDY):
                continue
            t = ahora_ns()
            bloque = mpu6050.leer_bloque(bus, direccion)
        except OSError:
            contador["errores_i2c"] += 1
            errores.value = contador["errores_i2c"]
            continue
        yield (
            t,
            *mpu6050.convertir_bloque(
                bloque, ajustes["escala_acc"], ajustes["escala_gir"]
            ),
        )


def _lector(cfg, cola, listo, parar, perdidas, errores):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Al salir ya no hay consumidor. No esperar al vaciado de la tubería.
    cola.cancel_join_thread()
    from smbus2 import SMBus

    try:
        os.sched_setaffinity(0, {cfg["nucleo_cpu"]})
    except OSError:
        print("Aviso de afinidad de la IMU", flush=True)
    with SMBus(cfg["bus_i2c"]) as bus:
        ajustes = mpu6050.configurar(bus, cfg)
        contador = {"errores_i2c": 0}
        listo.set()
        muestras = _muestras(bus, cfg, ajustes, parar, errores, contador)
        proceso_imu.bucle_cola(muestras, cola, parar, perdidas, errores, contador)


def _comprobar_imu(proceso):
    if not proceso.is_alive():
        raise RuntimeError(f"El lector IMU terminó con código {proceso.exitcode}")


@contextmanager
def _imu(cfg, ejecucion, contadores, parada):
    ctx = mp.get_context("spawn")
    cola = ctx.Queue(maxsize=ejecucion["cola_imu_max"])
    listo, parar = ctx.Event(), ctx.Event()
    perdidas = contadores["perdidas"] = ctx.Value("q", 0)
    errores = contadores["errores_i2c"] = ctx.Value("q", 0)
    proceso = ctx.Process(
        target=_lector, args=(cfg, cola, listo, parar, perdidas, errores)
    )
    try:
        proceso.start()
        limite = monotonic() + ejecucion["timeout_imu_s"]
        while not parada.motivo and not listo.wait(0.05):
            _comprobar_imu(proceso)
            if monotonic() >= limite:
                raise TimeoutError("La IMU no confirmó el arranque")
        yield proceso, cola
    finally:
        parar.set()
        cola.close()
        if proceso.pid is not None:
            proceso.join(timeout=5)
            if proceso.is_alive():
                raise RuntimeError(
                    "La IMU no confirmó el cierre. No iniciar otro lector."
                )
        proceso.close()


def _recibir(cam, operacion, fase, fin, timeout=3.0):
    """Una sola petición. Las esperas cortas consultan el mismo trabajo."""
    trabajo = operacion(wait=False)
    limite = monotonic() + timeout
    while not fin.is_set():
        restante = limite - monotonic()
        if restante <= 0:
            break
        try:
            return trabajo.get_result(timeout=min(0.1, restante))
        except TimeoutError:
            continue
    # Si hay una petición pendiente, stop() puede quedar detrás de ella.
    # close() detiene primero la previsualización y libera la cámara.
    cancelar = getattr(cam, "cancel_all_and_flush", None)
    if cancelar is not None:
        cancelar()
    if not fin.is_set():
        raise TimeoutError(f"Cámara sin respuesta durante {fase} ({timeout:g} s)")
    return None


def _imagenes(cfg, fin):
    from picamera2 import Picamera2

    # Mismo modo que captura.camara.abrir, con cierre también si configure falla.
    with closing(Picamera2()) as cam:
        periodo = camara.periodo_us(cfg["fps"])
        tamano = (cfg["ancho"], cfg["alto"])
        cam.configure(
            cam.create_video_configuration(
                main={"size": tamano, "format": "YUV420"},
                sensor={"output_size": tamano, "bit_depth": cfg["profundidad_bits"]},
                buffer_count=cfg["buffers"],
                controls={"FrameDurationLimits": (periodo, periodo)},
            )
        )
        cam.start()
        if fin.wait(cfg["t_ajuste_ae_s"]):
            return
        md = _recibir(cam, cam.capture_metadata, "exposición automática", fin)
        if md is None:
            return
        exp, gan, _ = camara.exposicion_fija(
            md["ExposureTime"],
            md["AnalogueGain"],
            cfg["exposicion_max_us"],
            cfg["ganancia_max"],
        )
        fabrica = cfg.get("crear_control")
        control = fabrica(cam, cfg) if fabrica else None
        if control is not None:
            limites = control.limites
            exp = min(limites.t_max, max(limites.t_min, exp))
            gan = min(limites.g_max, max(limites.g_min, gan))
        cam.set_controls(
            camara.controles_manuales(
                cam.camera_controls, exp, gan, md.get("ColourGains")
            )
        )
        if fin.wait(cfg["t_aplicar_s"]):
            return
        md = _recibir(cam, cam.capture_metadata, "exposición fija", fin)
        if md is None:
            return
        if control is None:
            print(
                f"Exposición fija: {md['ExposureTime']} us, ganancia {md['AnalogueGain']:.2f}",
                flush=True,
            )
        else:
            print("Exposición inicial (us)", md.get("ExposureTime"),
                  "ganancia", md.get("AnalogueGain"), flush=True)
        observar = cfg.get("registrar_fotometria", False) or control is not None
        if control is not None:
            control.inicializar(md, exp, gan)
        if observar:
            controles = dict(cam.camera_controls)
        while not fin.is_set():
            # Picamera2 entrega píxeles y metadatos de la misma petición y
            # libera el búfer incluso si el consumidor deja de pedir imágenes.
            dato = _recibir(cam, cam.capture_arrays, "imagen", fin)
            if dato is None:
                return
            (yuv,), md = dato
            imagen = md["SensorTimestamp"], camara.plano_y(yuv, *tamano)
            if observar:
                if control is None:
                    yield (*imagen, dict(md), controles)
                else:
                    yield (*imagen, dict(md), controles, control.medir(imagen[1], md))
                controles = None
            else:
                yield imagen


def _producir(cfg, cola, lotes, fin, errores):
    try:
        try:
            os.sched_setaffinity(
                0, set(cargar_config("grabacion")["nucleos_principal"])
            )
        except OSError:
            print("Aviso de afinidad de la cámara", flush=True)
        with closing(_imagenes(cfg, fin)) as imagenes:
            for imagen in imagenes:
                bloque = []
                while not fin.is_set():
                    try:
                        bloque.append(("imu", *cola.get_nowait()))
                    except Empty:
                        break
                if fin.is_set():
                    return
                bloque.append(("imagen", *imagen))
                lotes.put_nowait(bloque)
    except Full:
        errores.append(RuntimeError("Cola de imágenes llena. Captura interrumpida."))
    except BaseException as exc:  # noqa: BLE001 - se propaga al consumidor
        errores.append(exc)
    finally:
        fin.set()


def eventos_en_vivo(imu, cam, vio, contadores, parada):
    """La IMU se cierra desde el consumidor, aunque falle el hilo de cámara."""
    with _imu(imu, vio["ejecucion"], contadores, parada) as (proceso, cola):
        if parada.motivo:
            return
        fin, errores, lotes = Event(), [], Queue(240)
        hilo = Thread(
            target=_producir,
            args=(cam, cola, lotes, fin, errores),
            name="Cámara V5",
            daemon=True,
        )
        hilo.start()
        try:
            while not parada.motivo:
                _comprobar_imu(proceso)
                if fin.is_set():
                    if errores:
                        raise errores.pop()
                    raise RuntimeError("Fin inesperado de cámara")
                try:
                    bloque = lotes.get(timeout=0.1)
                except Empty:
                    continue
                yield from bloque
        finally:
            fin.set()
            hilo.join(timeout=5)
            if hilo.is_alive():
                raise RuntimeError(
                    "Cierre de cámara sin confirmar. No iniciar otro lector."
                )
            if errores:
                raise errores.pop()
