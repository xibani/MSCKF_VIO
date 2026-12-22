"""Recorrido por la adquisición real con Picamera2 simulada y UDP local desactivado."""

import csv
import json
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from pi5_estable import __main__ as app
from pi5_estable.control_camara import ControlCamara
from pi5_estable.observacion import registrar
from pi5_v5 import vivo
from vio.exposicion import Limites


@pytest.mark.parametrize("modos", [False, True])
@pytest.mark.parametrize("fallo", [False, True])
def test_adaptador(monkeypatch, tmp_path, modos, fallo):
    cfg = dict(app.cargar_config("camara"), t_ajuste_ae_s=0, t_aplicar_s=0,
               crear_control=ControlCamara, registrar_fotometria=True)
    controles = {"ExposureTime": (100, 2500, 1000), "AnalogueGain": (1, 8, 1)}
    if modos:
        controles.update(ExposureTimeMode=(0, 1, 0), AnalogueGainMode=(0, 1, 0))
    else:
        controles["AeEnable"] = (False, True, True)
    md = {"ExposureTime": 5000, "AnalogueGain": 6., "SensorTimestamp": 0}
    ordenes = []
    cerrada = []
    pendientes = {}
    yuv = np.full((720, 640), 205, np.uint8)

    def trabajo(x):
        return SimpleNamespace(get_result=lambda timeout: x)

    def ordenar(c):
        ordenes.append(c)
        if len(ordenes) == 1:
            md.update(c)
        elif fallo:
            raise RuntimeError("rechazo simulado")
        else:
            pendientes[md["SensorTimestamp"] + 150_000_000] = c

    def captura(wait):
        md["SensorTimestamp"] += 50_000_000
        md.update(pendientes.pop(md["SensorTimestamp"], {}))
        return trabajo(((yuv,), md))

    cam = SimpleNamespace(
        create_video_configuration=lambda **kw: kw, configure=lambda c: None,
        start=lambda: None, close=lambda: cerrada.append(True), set_controls=ordenar,
        camera_controls=controles, capture_metadata=lambda wait: trabajo(md),
        capture_arrays=captura,
    )
    monkeypatch.setitem(sys.modules, "picamera2", SimpleNamespace(Picamera2=lambda: cam))
    gen = vivo._imagenes(cfg, Event())
    try:
        eventos = [("imagen", *next(gen)) for _ in range(25)]
    finally:
        gen.close()
    assert cerrada == [True]
    assert ordenes[0]["ExposureTime"] == 2500 and ordenes[0]["AnalogueGain"] == 8
    assert len(ordenes) >= 2
    for orden in ordenes[1:]:
        assert set(orden) == {"ExposureTime", "AnalogueGain"}
        assert 100 <= orden["ExposureTime"] <= 2500
        assert 1 <= orden["AnalogueGain"] <= 8
    with (tmp_path / "foto.csv").open("w+", newline="") as f:
        salida = list(registrar(eventos, f, tmp_path, 11372641, np.eye(3)))
        f.seek(0)
        filas = list(csv.DictReader(f))
    assert len(filas) == len(salida) == 25
    assert all(len(e) == 3 and e[2] is original[2] for e, original in zip(salida, eventos))
    for f, e in zip(filas, salida):
        assert int(f["sensor_ns"]) == e[1] == json.loads(f["metadatos_json"])["SensorTimestamp"]
        assert int(f["y50"]) == 205 and int(f["objetivo_imu_ns"]) == e[1] + 11372641
    if fallo:
        assert len(ordenes) == 2 and filas[-1]["control_estado"] == "error_control"
    else:
        assert len(ordenes) > 2
        solicitud = next(f for f in filas if f["control_estado"] == "solicitud")
        assert float(solicitud["objetivo_ganancia"]) < float(solicitud["ganancia_analogica"])
        assert any(f["control_estado"] == "espera" for f in filas)


def test_interseccion():
    cfg = {"exposicion_max_us": 9000, "ganancia_max": 15}
    c = {"ExposureTime": (30, 50000, 0), "AnalogueGain": (1, 64, 1)}
    assert Limites.desde(c, cfg) == Limites(30, 3000, 1, 12)
    c["AnalogueGain"] = (13, 16, 13)
    with pytest.raises(ValueError):
        Limites.desde(c, cfg)


@pytest.mark.parametrize("continuidad", [False, True])
def test_cli_adaptativa(tmp_path, monkeypatch, continuidad):
    import signal
    from .escenas import secuencia

    monkeypatch.chdir(tmp_path)
    argv = ["pi5_estable", "--exposicion", "adaptativa"]
    monkeypatch.setattr(sys, "argv", argv + (["--continuidad"] if continuidad else []))
    monkeypatch.setattr(app, "otros_lectores_imu", lambda mods: [])
    monkeypatch.setattr(app, "desfase_boottime_ns", lambda: 0)
    monkeypatch.setattr(app.Visor, "enviar", lambda *a: True)
    obtener = app.cargar_config

    def cargar(nombre):
        cfg = obtener(nombre)
        if nombre == "vio":
            cfg["control"]["puerto"] = 0
        return cfg

    def fuente(imu, cam, vio, contadores, parada):
        contadores.update(perdidas=SimpleNamespace(value=0), errores_i2c=SimpleNamespace(value=0))
        controles = {"ExposureTime": (100, 50000, 0), "AnalogueGain": (1, 16, 1)}
        medidas = {"ExposureTime": 1000, "AnalogueGain": 2.}
        sensor = SimpleNamespace(camera_controls=controles, set_controls=medidas.update)
        control = cam["crear_control"](sensor, cam)
        for evento in secuencia(True):
            if evento[1] > 4_000_000_000:
                break
            if evento[0] == "imu":
                yield evento
                continue
            _, t, gris = evento
            for dt in (0, 50_000_000):
                md = dict(medidas, SensorTimestamp=t + dt)
                yield "imagen", t + dt, gris, md, controles, control.medir(gris, md)
                controles = None
        parada.solicitar(signal.SIGINT, None)

    monkeypatch.setattr(app, "cargar_config", cargar)
    monkeypatch.setattr(app, "eventos_en_vivo", fuente)
    app.main()
    ruta = next((tmp_path / "datos").glob("estable_*"))
    resumen = json.loads((ruta / "resumen.json").read_text())
    assert resumen["exposicion"] == "adaptativa" and resumen["continuidad"] == continuidad
    assert resumen["poses"] > 0 and not resumen["estados"].get("reinicios")
    with (ruta / "fotometria.csv").open() as f:
        filas = list(csv.DictReader(f))
    assert len(filas) == 2 * resumen["imagenes_sincronizadas"]
    assert any(f["control_estado"] == "solicitud" for f in filas)