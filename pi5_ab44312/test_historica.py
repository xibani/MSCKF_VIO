import json
from zipfile import ZipFile

import pytest

from pi5_ab4432.motor import Diagnostico
from pi5_ab4434.comparacion import APOYOS
from pi5_ab4436.escena import secuencia
from pi5_rc3.comun import diagnostico, huella, reproducir
from pi5_v5.archivo import grabar

from . import __main__ as app


def caso():
    return [
        {"sensor_ns": 2, "imu_ns": 3, "puntos_3d": 0, "giro_puro": 1},
        {
            "sensor_ns": 4,
            "imu_ns": 5,
            "puntos_3d": 1,
            "id_unico": 50,
            "existia": 1,
            "giro_puro": 0,
        },
    ]


RELOJ = [(2, 3), (4, 5)]


def test_establecida():
    m, e = app.evaluar(caso(), {}, {}, RELOJ)
    assert e[0]["motivo"] == "ya_triangulada" and not m["aplazamientos"]


def test_admitida():
    f = caso()
    f[1].update(existia=0, pista=50, max_px=4.0, limite_px=4.0)
    assert app.evaluar(f, {}, {}, RELOJ)[1][0]["motivo"] == "residuo_admitido"


def test_intervencion():
    f = caso()
    f[1] = {
        "sensor_ns": 4,
        "imu_ns": 5,
        "puntos_3d": 0,
        "factores_visuales": 0,
        "aplazada": 1,
        "max_px": 5,
        "limite_px": 4,
        "pista": 50,
    }
    m, _e = app.evaluar(f, {"poses": 6}, {"poses": 5}, RELOJ)
    assert m["aplazamientos"] == 1 and m["diferencias"] == ["poses"]
    f[1]["factores_visuales"] = 1
    with pytest.raises(ValueError, match="incoherente"):
        app.evaluar(f, {}, {}, RELOJ)


def test_control_incompleto():
    f = caso()
    with pytest.raises(ValueError, match="Desalineación"):
        app.evaluar(f, {}, {}, RELOJ[::-1])
    del f[1]["id_unico"]
    with pytest.raises(ValueError, match="identidad"):
        app.evaluar(f, {}, {}, RELOJ)


def test_no_pisar(tmp_path):
    z = tmp_path / "otro.zip"
    z.write_bytes(b"previo")
    with pytest.raises(FileExistsError):
        app.analizar(tmp_path, z)
    assert z.read_bytes() == b"previo"


def test_integracion(tmp_path, monkeypatch):
    ruta = tmp_path / "datos"
    ruta.mkdir()
    with (ruta / "entrada.ab43").open("xb") as f:
        for _ in grabar(secuencia(True), f):
            pass
    d = ruta / ("cero437_" + app.HUELLA[:10])
    _, base = reproducir(ruta, d, Diagnostico)
    out = tmp_path / "rc3"
    res, x = reproducir(ruta, out)
    ini = base[0]["sensor_ns"]
    monkeypatch.setitem(APOYOS, ini, ("TEST", ()))
    esperado = diagnostico(out, res, x)
    perfil = {
        str(ini): {
            "esperado": esperado,
            "prueba": "TEST",
            "referencia_sha256": huella(d / app.TRAY),
            "calibracion_sha256": app.HUELLA,
        }
    }
    p = tmp_path / "controles.json"
    p.write_text(json.dumps(perfil))
    monkeypatch.setattr(app.verificar, "__file__", str(tmp_path / "verificar.py"))
    z = tmp_path / "test.zip"
    m = app.analizar(ruta, z)
    assert not m["aplazamientos"] and not m["diferencias"]
    with ZipFile(z) as doc:
        assert doc.testzip() is None
        assert doc.read(app.TRAY) == (out / app.TRAY).read_bytes()
        assert "pistas.csv" in doc.namelist()
    perfil[str(ini)]["referencia_sha256"] = "0" * 64
    p.write_text(json.dumps(perfil))
    with pytest.raises(ValueError, match="banco"):
        app.analizar(ruta, tmp_path / "otra.zip")
