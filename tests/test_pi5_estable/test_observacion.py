"""Contratos de observación y publicación. No abren cámara ni sockets externos."""

import csv
import json
import sys
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from apps import visor_web
from pi5_estable import __main__ as app
from pi5_estable.observacion import luminancia, riesgo
from pi5_v5 import vivo
from vio import protocolo

from .escenas import secuencia
from .test_continuidad import comprobador


def test_luz_y_riesgo():
    for nivel in (0, 16, 120, 235, 255):
        y = luminancia(np.full((480, 640), nivel, np.uint8))
        assert tuple(y[:6]) == (nivel,) * 5 + (0,)
        assert y[6:] == (nivel <= 4, nivel >= 251, nivel <= 16, nivel >= 235)
    giros = [(0, np.array([0., 1., 0.])), (10_000_000, np.ones(3))]
    assert riesgo(giros, 5_000_000, 3000, 621) == pytest.approx((5, 1, 1.863))
    assert riesgo(giros, 8_000_000, 3000, 621)[2] is None
    assert riesgo(giros, 5_000_000, None, 621)[2] is None
    assert riesgo(giros, -1, 3000, 621) == (None, None, None)


def test_enlace_parcial_y_perdida_total():
    v, paso = comprobador()
    assert paso(30) == "ok"
    assert paso(5) == "sin_apoyo"
    assert [paso(30) for _ in range(3)] == ["recuperando", "recuperando", "ok"]
    assert not v.incierto
    assert paso(0) == "sin_apoyo"
    assert [paso(30) for _ in range(3)] == ["recuperando", "recuperando", "local"]
    assert v.incierto and paso(40) == "local"


def test_web_no_mezcla_posiciones():
    estado = visor_web.EstadoCompartido()
    paquetes = iter([
        protocolo.empaquetar_pose(1, np.eye(3), np.zeros(3)),
        protocolo.empaquetar_pose(2, np.eye(3), np.ones(3), local=True),
    ])

    def recibir(n):
        b = next(paquetes, None)
        if b is None:
            raise OSError()
        return b, ("127.0.0.1", 5000)

    visor_web.bucle_udp(SimpleNamespace(recvfrom=recibir), estado, Event())
    assert estado.version == 7 and estado.p == [1, 1, 1]
    assert estado.trayectoria == [[0, 0, 0]]
    assert estado.invalidos == 0


def test_camara_mismos_controles(monkeypatch):
    cfg = dict(app.cargar_config("camara"), t_ajuste_ae_s=0, t_aplicar_s=0)
    md = {"ExposureTime": 2984, "AnalogueGain": 12., "SensorTimestamp": 100}
    controles = {"AeEnable": (False, True, True), "ExposureTime": (1, 50000, 1000)}
    ordenes = []
    yuv = np.zeros((720, 640), np.uint8)

    def trabajo(x):
        return SimpleNamespace(get_result=lambda timeout: x)

    cam = SimpleNamespace(
        create_video_configuration=lambda **kw: kw, configure=lambda c: None,
        start=lambda: None, close=lambda: None, set_controls=ordenes.append,
        camera_controls=controles, capture_metadata=lambda wait: trabajo(md),
        capture_arrays=lambda wait: trabajo(((yuv,), md)),
    )
    monkeypatch.setitem(sys.modules, "picamera2", SimpleNamespace(Picamera2=lambda: cam))
    for activo in (False, True):
        gen = vivo._imagenes(dict(cfg, registrar_fotometria=activo), Event())
        try:
            a, b = next(gen), next(gen)
            assert a[0] == 100 and a[1].shape == (480, 640)
            if activo:
                assert a[2:] == (md, controles) and b[3] is None
            else:
                assert len(a) == 2
        finally:
            gen.close()
    assert len(ordenes) == 2 and ordenes[0] == ordenes[1]


def test_equivalencia_fotometria(tmp_path):
    cv2.setNumThreads(1)
    *_, tam, crear = app.preparar()
    base, obs = tmp_path / "base", tmp_path / "obs"

    def capturas():
        primero = True
        for e in secuencia(True):
            if e[0] == "imu":
                yield e
                continue
            _, t, gris = e
            for dt in (0, 50_000_000):
                md = {"ExposureTime": 2984, "AnalogueGain": 12, "SensorTimestamp": t + dt}
                yield "imagen", t + dt, gris, md, {"AeEnable": [0, 1, 1]} if primero else None
                primero = False

    def registrar_estados(estados):
        def fabrica():
            motor = crear()
            original = motor.nueva_imagen

            def paso(t, gris):
                r = original(t, gris)
                if r is not None:
                    e = motor.filtro.ventana.estado
                    estados.append((r["t_ns"], *(v.tobytes() for v in
                                    (e.R_w_i, e.p_w, e.v_w, e.b_g, e.b_a))))
                return r

            motor.nueva_imagen = paso
            return motor
        return fabrica

    sin, con = [], []
    cv2.setRNGSeed(123)
    a = app.procesar(secuencia(True), registrar_estados(sin), tam, base)
    cv2.setRNGSeed(123)
    b = app.procesar(capturas(), registrar_estados(con), tam, obs, fotometria=True)
    assert sin and sin == con
    assert a["poses"] == b["poses"] > 0 and a["estados"] == b["estados"]
    ruta = "tramo_000/vio_trayectoria.csv"
    assert (base / ruta).read_bytes() == (obs / ruta).read_bytes()
    assert not (base / "fotometria.csv").exists()
    assert json.loads((obs / "controles_camara.json").read_text())["AeEnable"] == [0, 1, 1]

    def filas(nombre):
        with (obs / nombre).open() as f:
            return list(csv.DictReader(f))

    fotos = filas("fotometria.csv")
    assert len(fotos) == 2 * b["imagenes_sincronizadas"]
    assert all(int(x["sensor_ns"]) == json.loads(x["metadatos_json"])["SensorTimestamp"]
               for x in fotos)
    apoyo = filas("apoyo.csv")
    assert any(int(x["factores_actual_lm"]) > 0 for x in apoyo)
    assert all(int(x["factores_actual_lm"]) <= int(x["factores_ventana_lm"]) for x in apoyo)