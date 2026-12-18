import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from captura import proceso_imu, reloj
from pi5_ab4431.__main__ import HUELLA
from pi5_ab4436.escena import secuencia
from pi5_ab4437.combinada import Combinada
from pi5_v5.archivo import grabar
from pi5_v5.test_manual import simulacion
from vio.config import cargar_config

from . import __main__ as app
from .comun import diagnostico, exigir, firma, reproducir
from .validar import validar
from .verificar import verificar


@pytest.mark.parametrize("mover", [False, True])
def test_paridad_de_modelos(tmp_path, mover):
    with (tmp_path / "entrada.ab43").open("xb") as f:
        for _ in grabar(secuencia(mover), f):
            pass
    a, b = tmp_path / "control", tmp_path / "candidata"
    ref, x = reproducir(tmp_path, a, Combinada)
    res, y = reproducir(tmp_path, b)
    assert diagnostico(a, ref, x) == diagnostico(b, res, y)
    assert sum(f["zaru_nueva"] for f in y) > 0
    assert any(f["giro_puro"] for f in y)
    assert any(f["giro_atenuado"] for f in y) == mover
    assert [f["peso_giro"] for f in y] == [f.get("peso_giro") for f in x]


def test_firma_decisiones():
    f = {
        "sensor_ns": 5,
        "imu_ns": 8,
        "zupt": 0,
        "giro_puro": 0,
        "giro_atenuado": 0,
        "keyframe": 0,
        "zaru_nueva": 0,
    }
    assert firma([f]) != firma([{**f, "keyframe": 1}])
    with pytest.raises(ValueError):
        exigir({"poses": 1}, {"poses": 2})


def test_perfiles():
    perfiles = json.loads(Path(__file__).with_name("controles.json").read_text())
    assert {v["prueba"] for v in perfiles.values()} == {"P07", "P08", "P09"}
    for v in perfiles.values():
        assert v["calibracion_sha256"] == HUELLA
        a = v["esperado"]
        assert a["imagenes"] == 1200 and len(a["trayectoria_sha256"]) == 64
        assert len(a["decisiones_sha256"]) == 64


def test_rechazar_parcial(tmp_path):
    (tmp_path / "entrada.ab43").touch()
    (tmp_path / "entrada.ab43.parcial").touch()
    with pytest.raises(ValueError):
        verificar(tmp_path, tmp_path / "resultado.zip")
    assert not (tmp_path / "resultado.zip").exists()


@pytest.fixture
def vivo(tmp_path, monkeypatch):
    cfg = cargar_config("vio")
    cfg["control"]["puerto"] = 0
    monkeypatch.setattr(
        app, "cargar_config", lambda n: cfg if n == "vio" else cargar_config(n)
    )
    monkeypatch.setattr(app.Enlace, "enviar", lambda *a: True)
    monkeypatch.setattr(proceso_imu, "otros_lectores_imu", lambda mods: [])
    monkeypatch.setattr(reloj, "desfase_boottime_ns", lambda: 0)
    monkeypatch.setattr(app, "eventos_en_vivo", simulacion)
    ruta = tmp_path / "p10"

    def ejecutar():
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "pi5_rc3",
                "--vivo",
                "--limite",
                "6",
                "--sin-video",
                "--guardar",
                "--salida",
                str(ruta),
            ],
        )
        app.main()

    return ruta, ejecutar


def test_grabacion_reproduccion_y_control(vivo, tmp_path):
    d, lanzar = vivo
    lanzar()
    archivo = d / "entrada.ab43"
    assert archivo.exists()
    previo = archivo.stat().st_size
    for rc2 in (False, True):
        z = tmp_path / f"{rc2}.zip"
        info = validar(d, z, rc2)
        assert info["vivo"]["imagenes_sincronizadas"] == 6
        if not rc2:
            assert info["coincide"] and info["estados_identicos"]
        with ZipFile(z) as doc:
            assert doc.testzip() is None
            assert not any(n.endswith(".ab43") for n in doc.namelist())
        with pytest.raises(FileExistsError):
            validar(d, z, rc2)
    assert archivo.stat().st_size == previo


def test_rechazar_segunda_instancia(vivo, monkeypatch):
    d, lanzar = vivo

    def otros(mods):
        assert "pi5_v5" in mods and "pi5_rc3" in mods
        return [(100, "pi5_v5")]

    monkeypatch.setattr(proceso_imu, "otros_lectores_imu", otros)
    with pytest.raises(SystemExit):
        lanzar()
    assert not d.exists()


def test_no_pisar(vivo):
    d, lanzar = vivo
    d.mkdir()
    with pytest.raises(SystemExit):
        lanzar()
    assert not list(d.iterdir())


def test_error_de_cola(vivo, monkeypatch):
    d, lanzar = vivo

    def fuente(imu, cam, vio, contadores, parada):
        contadores.update(
            errores_i2c=SimpleNamespace(value=0), perdidas=SimpleNamespace(value=1)
        )
        yield from simulacion()

    monkeypatch.setattr(app, "eventos_en_vivo", fuente)
    with pytest.raises(SystemExit, match="Pérdida"):
        lanzar()
    assert (d / "entrada.ab43.parcial").exists()
    assert not (d / "entrada.ab43").exists()


def test_interrupcion(vivo, monkeypatch):
    d, lanzar = vivo

    def cortar(*args):
        for e in simulacion():
            yield e
            if e[0] == "imagen":
                args[-1].solicitar(signal.SIGINT, None)
                return

    monkeypatch.setattr(app, "eventos_en_vivo", cortar)
    with pytest.raises(SystemExit):
        lanzar()
    assert (d / "entrada.ab43.parcial").exists()
    assert json.loads((d / "ejecucion.json").read_text())["fin"] == "SIGINT"


def test_rechazar_cambio_de_decisiones(vivo, tmp_path):
    d, lanzar = vivo
    lanzar()
    p = d / "decisiones.csv"
    import csv

    with p.open() as f:
        datos = list(csv.DictReader(f))
    datos[-1]["keyframe"] = str(1 - int(datos[-1]["keyframe"]))
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=datos[0])
        w.writeheader()
        w.writerows(datos)
    with pytest.raises(ValueError, match="decisiones_sha256"):
        validar(d, tmp_path / "mala.zip")
    with ZipFile(tmp_path / "mala.zip") as z:
        assert not json.loads(z.read("informe.json"))["coincide"]


def test_equivalencia_historica_y_diagnostico(tmp_path, monkeypatch):
    from pi5_ab4432.comun import TRAY
    from pi5_ab4434.comparacion import APOYOS
    from pi5_rc3 import verificar as modulo

    from .comun import huella

    ruta = tmp_path / "datos"
    ruta.mkdir()
    with (ruta / "entrada.ab43").open("xb") as f:
        for _ in grabar(secuencia(True), f):
            pass
    from pi5_ab4432.motor import Diagnostico

    d = ruta / ("cero437_" + HUELLA[:10])
    _, base = reproducir(ruta, d, Diagnostico)
    out = tmp_path / "original"
    res, x = reproducir(ruta, out, Combinada)
    ini = base[0]["sensor_ns"]
    monkeypatch.setitem(APOYOS, ini, ("TEST", ()))
    esperado = diagnostico(out, res, x)
    perfil = {
        str(ini): {
            "esperado": esperado,
            "prueba": "TEST",
            "referencia_sha256": huella(d / TRAY),
            "calibracion_sha256": HUELLA,
        }
    }
    p = tmp_path / "controles.json"
    p.write_text(json.dumps(perfil))
    monkeypatch.setattr(modulo, "__file__", str(tmp_path / "verificar.py"))
    assert verificar(ruta, tmp_path / "bien.zip")["coincide"]
    esperado["trayectoria_sha256"] = "0" * 64
    p.write_text(json.dumps(perfil))
    with pytest.raises(ValueError, match="trayectoria_sha256"):
        verificar(ruta, tmp_path / "distinta.zip")
    with ZipFile(tmp_path / "distinta.zip") as z:
        assert not json.loads(z.read("informe.json"))["coincide"]
