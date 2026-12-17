"""Regresiones de ejecución manual. No se toca la cámara, I2C ni systemd."""

import json
import multiprocessing as mp
import signal
import sys
from concurrent.futures import Future
from contextlib import closing, contextmanager
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from captura import proceso_imu, reloj
from vio.calibracion_imu import cargar_calibracion_imu
from vio.config import cargar_config
from vio.constantes import G

from . import __main__ as app
from . import vivo
from .archivo import reproducir
from .validar import comprobar, validar


class Trabajo(Future):
    """Contrato de Picamera2.Job."""

    get_result = Future.result


def listo(valor):
    trabajo = Trabajo()
    trabajo.set_result(valor)
    return trabajo


@pytest.fixture
def camara(monkeypatch):
    cfg = cargar_config("camara")
    cfg.update(t_ajuste_ae_s=0, t_aplicar_s=0)
    cam = Mock(camera_controls={"AeEnable": True})
    cam.capture_metadata.return_value = listo({"ExposureTime": 2000, "AnalogueGain": 2})
    plano = np.full((720, 672), 12, np.uint8)
    cam.capture_arrays.return_value = listo(([plano], {"SensorTimestamp": 123}))
    modulo = SimpleNamespace(Picamera2=Mock(return_value=cam))
    monkeypatch.setitem(sys.modules, "picamera2", modulo)
    return cam, cfg, plano


def test_camara_una_apertura_y_plano_independiente(camara):
    cam, cfg, yuv = camara
    with closing(vivo._imagenes(cfg, Event())) as fotos:
        t, gris = next(fotos)
    yuv.fill(0)
    assert t == 123 and gris.shape == (480, 640) and gris.min() == 12
    assert cam.capture_metadata.call_count == 2
    cam.capture_arrays.assert_called_once_with(wait=False)
    cam.start.assert_called_once()
    cam.close.assert_called_once()
    assert cam.create_video_configuration.call_args.kwargs["controls"][
        "FrameDurationLimits"
    ] == (50000, 50000)


@pytest.mark.parametrize(
    "fase", ["configure", "start", "capture_metadata", "capture_arrays"]
)
def test_cierre_si_falla_camara(camara, fase):
    cam, cfg, _ = camara
    getattr(cam, fase).side_effect = OSError("origen")
    with pytest.raises(OSError, match="origen"):
        next(vivo._imagenes(cfg, Event()))
    cam.close.assert_called_once()


def test_timeout_sin_segunda_peticion(camara):
    cam, _, _ = camara
    cam.capture_metadata.return_value = Trabajo()
    with pytest.raises(TimeoutError, match="automática"):
        vivo._recibir(cam, cam.capture_metadata, "automática", Event(), timeout=0.01)
    cam.capture_metadata.assert_called_once_with(wait=False)
    cam.cancel_all_and_flush.assert_called_once()


def test_parada_durante_exposicion(camara, monkeypatch):
    cam, cfg, _ = camara
    parada = vivo.Parada()
    salido = Event()

    @contextmanager
    def imu(*args):
        try:
            yield Mock(is_alive=lambda: True), Queue()
        finally:
            salido.set()

    monkeypatch.setattr(vivo, "_imu", imu)

    def sin_imagen(wait):
        parada.solicitar(signal.SIGINT, None)
        return Trabajo()

    cam.capture_metadata.side_effect = sin_imagen
    assert list(vivo.eventos_en_vivo({}, cfg, {"ejecucion": {}}, {}, parada)) == []
    cam.capture_metadata.assert_called_once()
    cam.cancel_all_and_flush.assert_called_once()
    cam.close.assert_called_once()
    assert salido.is_set()


@pytest.mark.parametrize("fallo", [True, False])
def test_parar_incluso_sin_muestra_imu(fallo):
    parar = Event()
    bus = Mock()

    def leer(*args):
        parar.set()
        if fallo:
            raise OSError("I2C")
        return 0

    bus.read_byte_data.side_effect = leer
    errores = SimpleNamespace(value=0)
    assert (
        list(
            vivo._muestras(
                bus, {"direccion": 104}, {}, parar, errores, {"errores_i2c": 0}
            )
        )
        == []
    )
    assert errores.value == int(fallo)


def _hijo_simulado(cfg, cola, listo, parar, *contadores):
    # Usar el lector real con una IMU sin datos. La parada ha de ser cooperativa.
    class Bus:
        def __init__(self, numero):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read_byte_data(self, *args):
            return 0

    sys.modules["smbus2"] = SimpleNamespace(SMBus=Bus)
    vivo.mpu6050.configurar = lambda *a: {}
    vivo._lector(cfg, cola, listo, parar, *contadores)


def test_spawn_y_cierre_imu(monkeypatch):
    previos = {p.pid for p in mp.active_children()}
    monkeypatch.setattr(vivo, "_lector", _hijo_simulado)
    with vivo._imu(
        cargar_config("imu"), cargar_config("vio")["ejecucion"], {}, vivo.Parada()
    ) as (p, _):
        assert p.is_alive()
    assert {p.pid for p in mp.active_children()} == previos


def test_lector_muerto():
    with pytest.raises(RuntimeError, match="código 4"):
        vivo._comprobar_imu(SimpleNamespace(is_alive=lambda: False, exitcode=4))


def test_senales_se_restauran():
    anterior = signal.getsignal(signal.SIGTERM)
    parada = vivo.Parada()
    with parada.instalar():
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert parada.motivo == "SIGTERM"
    assert signal.getsignal(signal.SIGTERM) == anterior


def test_no_borrar_visor_antes_de_imagen(monkeypatch):
    cfg = cargar_config("vio")
    cfg["control"]["puerto"] = 0
    with closing(app.Enlace(cfg, 5005, {}, True, False)) as enlace:
        enviar = Mock(return_value=True)
        monkeypatch.setattr(enlace, "enviar", enviar)
        enlace.limpiar()
        enviar.assert_not_called()
        for t in (1, 2):
            enlace.publicar(t, None, None, None, "inicio", 0, 0)
        enviar.assert_called_once()
        enlace.limpiar()
        enlace.publicar(3, None, None, None, "inicio", 1, 0)
        assert enviar.call_count == 2


def test_visor_identifica_proceso(monkeypatch):
    cfg = cargar_config("vio")
    cfg["control"]["puerto"] = 0
    with closing(app.Enlace(cfg, 5005, {}, False, True)) as enlace:
        codificar = Mock()
        monkeypatch.setattr(app.EnlaceV4, "codificar", codificar)
        pipe = SimpleNamespace(
            t_d_ns=0,
            arranque_vins="reposo",
            frontend=SimpleNamespace(activas={}, ids=[]),
        )
        enlace.publicar(5, None, pipe, None, "inicio", 2, 0)
        assert codificar.call_args.args[-1][0].startswith(
            f"V5 PID {app.os.getpid()}  tramo 002"
        )


@pytest.fixture
def manual(tmp_path, monkeypatch):
    monkeypatch.setattr(reloj, "desfase_boottime_ns", lambda: 0)
    monkeypatch.setattr(proceso_imu, "otros_lectores_imu", lambda mods: [])
    cfg = cargar_config("vio")
    cfg["control"]["puerto"] = 0
    monkeypatch.setattr(
        app, "cargar_config", lambda n: cfg if n == "vio" else cargar_config(n)
    )
    monkeypatch.setattr(app.Enlace, "enviar", lambda *a: True)
    ruta = tmp_path / "sesion"

    def ejecutar(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "pi5_v5",
                "--inicio",
                "reposo",
                "--ligero",
                "--sin-mapa",
                "--sin-video",
                "--salida",
                str(ruta),
                *args,
            ],
        )
        app.main()

    return ruta, ejecutar


def simulacion(*args):
    sesgo, escala = cargar_calibracion_imu(
        ruta=Path(__file__).with_name("imu_piloto.yaml")
    )
    gris = np.random.default_rng(42).integers(0, 256, (480, 640), np.uint8)
    for i in range(601):
        yield "imu", i * 5000000, np.zeros(3), sesgo + escala * np.array([0, 0, G])
        if i >= 500 and i % 10 == 0:
            yield "imagen", i * 5000000 - 20000000, gris


def test_manual_sin_originales(manual, monkeypatch):
    ruta, ejecutar = manual
    monkeypatch.setattr(app, "eventos_en_vivo", simulacion)
    ejecutar("--vivo")
    assert not list(ruta.glob("entrada*"))
    info = json.loads((ruta / "resumen.json").read_text())
    assert info["imagenes_sincronizadas"] == 6 and info["poses"] > 0
    assert info["estados"].get("reinicios", 0) == 0
    assert info["visor"]["poses_enviadas"] == info["poses"]


def test_grabar_y_reproducir_sin_segunda_decimacion(manual, monkeypatch):
    ruta, ejecutar = manual
    monkeypatch.setattr(app, "eventos_en_vivo", simulacion)
    ejecutar("--vivo", "--guardar", "--limite", "6")
    entrada = ruta / "entrada.ab43"
    datos = list(reproducir(entrada))
    assert sum(e[0] == "imagen" for e in datos) == 6
    assert sum(e[0] == "imu" for e in datos) == 601
    control = ruta.parent / "control"
    monkeypatch.setattr(
        sys,
        "argv",
        ["pi5_v5", "--ligero", "--ab43", str(entrada), "--salida", str(control)],
    )
    app.main()
    assert comprobar(ruta, control) == 1


def test_error_de_captura_conserva_diagnostico(manual, monkeypatch):
    ruta, ejecutar = manual

    def falla(*args):
        yield from simulacion()
        raise TimeoutError("exposición")

    monkeypatch.setattr(app, "eventos_en_vivo", falla)
    with pytest.raises(TimeoutError, match="exposición"):
        ejecutar("--vivo", "--guardar", "--limite", "20")
    assert (ruta / "entrada.ab43.parcial").is_file() and not (
        ruta / "entrada.ab43"
    ).exists()
    registro = json.loads((ruta / "ejecucion.json").read_text())
    assert registro["archivo_parcial"] and "exposición" in registro["error"]
    with pytest.raises(SystemExit, match="parcial"):
        validar(ruta)


def test_no_pisar_salida(manual, monkeypatch):
    ruta, ejecutar = manual
    ruta.mkdir()
    previo = ruta / "ejecucion.json"
    previo.write_text("anterior")
    monkeypatch.setattr(app, "eventos_en_vivo", simulacion)
    with pytest.raises(FileExistsError):
        ejecutar("--vivo")
    assert previo.read_text() == "anterior"


def test_rechazar_otro_lector(manual, monkeypatch):
    ruta, ejecutar = manual
    monkeypatch.setattr(proceso_imu, "otros_lectores_imu", lambda mods: [(1, "pi5_v4")])
    with pytest.raises(SystemExit):
        ejecutar("--vivo")
    assert not ruta.exists()


def test_no_sustituir_cero437_por_la_propia_captura(tmp_path):
    (tmp_path / "entrada.ab43").touch()
    (tmp_path / "ejecucion.json").touch()
    with pytest.raises(SystemExit, match="cero437"):
        validar(tmp_path, True)


def test_interrupcion_sin_limite(manual, monkeypatch):
    ruta, ejecutar = manual

    def interrumpir(*args):
        yield from simulacion()
        args[-1].solicitar(signal.SIGINT, None)

    monkeypatch.setattr(app, "eventos_en_vivo", interrumpir)
    ejecutar("--vivo")
    assert json.loads((ruta / "ejecucion.json").read_text())["fin"] == "SIGINT"
    assert not list(ruta.glob("entrada*"))


def test_comprobar_ab43_usa_10hz(manual, monkeypatch):
    ruta, ejecutar = manual
    perfil = Mock(return_value=True)
    monkeypatch.setattr(app, "comprobar", perfil)
    ejecutar("--ab43", "sin_abrir.ab43", "--comprobar")
    assert perfil.call_args.args[4]["fps"] == 10
    assert not ruta.exists()


def test_votos_independientes_tras_reinicio():
    from .reposo import Votos

    a, b = Votos(), Votos()
    assert not a.paso(0, True)
    assert a.paso(100_000_000, True)
    assert not b.paso(200_000_000, True)


def test_archivo_truncado(tmp_path):
    ruta = tmp_path / "entrada.ab43"
    ruta.write_bytes(b"AB43-1\nC" + bytes(10))
    with pytest.raises(ValueError, match="incompleta"):
        list(reproducir(ruta))


def test_vacio_no_pasa_por_tramo(tmp_path):
    ruta = tmp_path / "tramo_000"
    ruta.mkdir()
    (ruta / "vio_trayectoria.csv").touch()
    with pytest.raises(ValueError, match="vacía"):
        comprobar(tmp_path, tmp_path)


def test_muestra_mismos_ejes_y_unidades(monkeypatch):
    cfg = cargar_config("imu")
    ajustes = vivo.mpu6050.ajustes_desde_config(cfg)
    bus = Mock()
    bus.read_byte_data.side_effect = [0, 1]
    bloque = [1, 2, 0, 0, 32, 0, 0, 0, 0, 4, 255, 0, 0, 3]
    bus.read_i2c_block_data.return_value = bloque
    monkeypatch.setattr(vivo, "ahora_ns", lambda: 123)
    it = vivo._muestras(bus, cfg, ajustes, Event(), Mock(), {"errores_i2c": 0})
    t, w, a, temp = next(it)
    assert t == 123 and (w, a, temp) == vivo.mpu6050.convertir_bloque(
        bloque, ajustes["escala_acc"], ajustes["escala_gir"]
    )
    it.close()


def test_cola_llena_se_notifica(monkeypatch):
    def fotos(*args):
        yield (1, None)
        yield (2, None)

    monkeypatch.setattr(vivo, "_imagenes", fotos)
    monkeypatch.setattr(vivo.os, "sched_setaffinity", lambda *a: None)
    errores, fin = [], Event()
    vivo._producir({}, Queue(), Queue(1), fin, errores)
    assert fin.is_set() and len(errores) == 1 and "llena" in str(errores[0])


@pytest.mark.parametrize("perdidas", [0, 1])
def test_separar_i2c_y_cola(manual, monkeypatch, perdidas):
    ruta, ejecutar = manual

    def sensor(imu, cam, vio, contadores, parada):
        contadores.update(
            errores_i2c=SimpleNamespace(value=2),
            perdidas=SimpleNamespace(value=perdidas),
        )
        yield from simulacion()

    monkeypatch.setattr(app, "eventos_en_vivo", sensor)
    if perdidas:
        with pytest.raises(SystemExit, match="Pérdida"):
            ejecutar("--vivo", "--guardar", "--limite", "6")
    else:
        ejecutar("--vivo", "--guardar", "--limite", "6")
    assert (ruta / "entrada.ab43.parcial").exists() == bool(perdidas)
    assert (
        json.loads((ruta / "ejecucion.json").read_text())["contadores"]["errores_i2c"]
        == 2
    )
