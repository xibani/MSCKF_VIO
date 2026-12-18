"""Contrastes sintéticos sin equipo físico."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from pi5_ab4436.escena import secuencia
from pi5_ab44310.test_punto import lote
from pi5_ab44311.admision import Ensayo
from pi5_rc3.comun import diagnostico, reproducir
from pi5_v4.motor import LoteV4
from pi5_v5.archivo import grabar
from vio.config import cargar_config

from . import __main__ as app
from .iteraciones import contrastar, verificar_historial


@pytest.mark.parametrize(
    "h", [[2.0, 0.4], [2.0, float("nan")], [2.0, 1.0, 0.5, 0.4, 0.3, 0.2]]
)
def test_historial_divergente(h):
    a = {"historial": [2.0, 1.0], "iteraciones": 1, "motivo": "iteraciones_max"}
    b = {"historial": h, "iteraciones": len(h) - 1}
    with pytest.raises(ValueError):
        verificar_historial(a, b)


def test_control_parada():
    a = {"historial": [2.0, 1.0], "iteraciones": 1, "motivo": "paso_o_bajada_pequenos"}
    verificar_historial(a, a)
    with pytest.raises(ValueError, match="Terminación"):
        verificar_historial(a, {"historial": [2.0, 1.0, 0.5], "iteraciones": 2})


def test_propaga_cuatro():
    cfg = cargar_config("vins")
    p, q, dos = lote(), lote(), lote()
    LoteV4(cfg, 620).optimizar(q, iteraciones_max=4)
    LoteV4(cfg, 620).optimizar(dos, iteraciones_max=2)
    info, r = contrastar(p, LoteV4(cfg, 620).optimizar, cfg, 620)
    assert r["iter_4"] == info["iteraciones"] <= 4
    np.testing.assert_array_equal(p.thetas, q.thetas)
    np.testing.assert_array_equal(p.estados[-1].p_w, q.estados[-1].p_w)
    assert r["delta_local_mm"] == pytest.approx(
        1000 * np.linalg.norm(q.estados[-1].p_w - dos.estados[-1].p_w)
    )


def test_apoyos():
    f = [
        {
            "estado": "ok",
            "imu_ns": i * 1000000000,
            "p_m_x": 0.0,
            "p_m_y": y,
            "p_m_z": 0.0,
            "zupt": 1,
        }
        for i, y in enumerate([0, 0, 0.60, 0, 0, 0.61, 0])
    ]
    ap = [(i, i + 1) for i in range(7)]
    a = app.medir(f, ap)
    assert a["comparables"] and a["mae_mm"] == pytest.approx(5.0)
    f[2]["zupt"] = 0
    assert not app.medir(f, ap)["comparables"]
    f[3]["estado"] = "degradado"
    assert not app.medir(f, ap)["comparables"]


def test_reloj():
    with pytest.raises(ValueError, match="temporal"):
        app.resumen([{"imu_ns": 1, "sensor_ns": 5}], [{"imu_ns": 1, "sensor_ns": 6}])


def test_salida_existente(tmp_path):
    z = tmp_path / "ejemplo.zip"
    z.write_bytes(b"previo")
    with pytest.raises(FileExistsError):
        app.analizar(tmp_path, z)
    assert z.read_bytes() == b"previo"


def test_reproduccion(tmp_path, monkeypatch):
    with (tmp_path / "entrada.ab43").open("xb") as f:
        for _ in grabar(secuencia(True), f):
            pass
    original = tmp_path / "dos"
    res, x = reproducir(tmp_path, original, Ensayo)
    info = diagnostico(original, res, x)
    raw = (original / app.TRAY).read_bytes()
    for n in ("tramo_000", "estado.csv", "decisiones.csv"):
        (original / n).rename(tmp_path / n)
    monkeypatch.setattr(app, "registro", lambda d: ({}, res))
    monkeypatch.setattr(app, "P10", {k: info[k] for k in app.P10})
    monkeypatch.setattr(
        app, "APOYOS", [(i, i + 1) for i in [3, 20, 39, 42, 45, 48, 51]]
    )
    z = tmp_path / "validado.zip"
    m = app.analizar(tmp_path, z)
    assert m["comparacion_local"]["con_pasos_extra"] > 0
    assert m["comparacion_local"]["ventanas"] == len(x) - 1
    assert raw == (tmp_path / app.TRAY).read_bytes()
    with ZipFile(z) as doc:
        assert doc.testzip() is None
        assert doc.read(app.TRAY) != raw
        assert json.loads(doc.read("informe.json"))["cuatro"] == m["cuatro"]
        assert len(app.filas_csv(doc.read("iteraciones.csv"))) == len(x) - 1
