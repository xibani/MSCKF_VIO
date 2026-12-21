"""Comprobación de arranque y cierre con una fuente sintética, sin sensores."""

import json
import signal
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pi5_estable import __main__ as app
from vio.constantes import G


@pytest.mark.parametrize("continuidad", [False, True])
def test_sesion_libre(tmp_path, monkeypatch, capsys, continuidad):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["pi5_estable"] + (["--continuidad"] if continuidad else [])
    )
    monkeypatch.setattr(app, "otros_lectores_imu", lambda mods: [])
    monkeypatch.setattr(app, "desfase_boottime_ns", lambda: 0)
    cargar = app.cargar_config

    def cfg(n):
        c = cargar(n)
        if n == "vio":
            c["control"]["puerto"] = 0
        return c

    monkeypatch.setattr(app, "cargar_config", cfg)
    monkeypatch.setattr(app.Visor, "enviar", lambda *a: True)
    cerrado = []

    def imagenes(imu, cam, vio, contadores, parada):
        b, s = app.cargar_calibracion_imu(
            ruta=app.Path(app.rc2.__file__).with_name("imu_piloto.yaml")
        )
        gris = app.cv2.resize(
            np.random.default_rng(349).integers(0, 256, (60, 80), np.uint8), (640, 480)
        )
        contadores.update(
            perdidas=SimpleNamespace(value=0), errores_i2c=SimpleNamespace(value=0)
        )
        try:
            for i in range(1001 if continuidad else 721):
                yield "imu", i * 5000000, np.zeros(3), b + s * np.array([0.0, 0.0, G])
                if i >= 500 and i % 10 == 0:
                    imagen = (
                        np.zeros_like(gris) if continuidad and 630 <= i < 850 else gris
                    )
                    yield "imagen", i * 5000000 - 20000000, imagen
            parada.solicitar(signal.SIGINT, None)
        finally:
            cerrado.append(True)

    monkeypatch.setattr(app, "eventos_en_vivo", imagenes)
    app.main()
    ruta = next((tmp_path / "datos").glob("estable_*"))
    r = json.loads((ruta / "resumen.json").read_text())
    assert r["continuidad"] == continuidad
    if continuidad:
        assert r["recuperaciones"] == 1 and r["poses_locales"] > 0
        assert r["visor"]["orientaciones_sin_xyz"] >= 11
    assert r["cierre"] == "SIGINT" and cerrado == [True]
    assert r["poses"] > 0 and r["visor"]["poses_enviadas"] == r["poses"]
    assert r["visor"]["imagenes_enviadas"] > 0 and not r["visor"]["fallos_locales"]
    assert (
        not list(ruta.glob("entrada*"))
        and (ruta / "tramo_000/vio_trayectoria.csv").exists()
    )
    assert "Seguimiento activo" in capsys.readouterr().out


def test_lector_activo(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pi5_estable"])
    monkeypatch.setattr(app, "otros_lectores_imu", lambda mods: [(45, "pi5_v5")])
    monkeypatch.setattr(
        app, "eventos_en_vivo", lambda *args: pytest.fail("No debe abrir la cámara")
    )
    with pytest.raises(SystemExit, match="2"):
        app.main()


def test_salida_existente(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pi5_estable", "--salida", str(tmp_path)])
    monkeypatch.setattr(app, "preparar", lambda: pytest.fail("No debe iniciar"))
    with pytest.raises(SystemExit, match="2"):
        app.main()


def test_calibracion_distinta(monkeypatch):
    monkeypatch.setattr(app, "HUELLA", "0" * 64)
    with pytest.raises(ValueError, match="calibración"):
        app.preparar()
