"""Prueba de regresión basada en el intervalo observado en la Pi."""

import csv
import io
import numpy as np
import pytest
from vio.pipeline import PipelineVio
from vio.config import cargar_config
from .arranque import Arranque, adaptador, observar


def pipeline():
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = dict(tipo="vins", inicializacion_vins="reposo")
    return PipelineVio(
        np.diag([620.0, 620.0, 1.0]), np.zeros(5), np.eye(3), np.zeros(3), 0, cfg
    )


def muestras():
    return [
        (i * 5000000, np.zeros(3), np.array([0.0, 0.0, 10.043853703]))
        for i in range(532)
    ]


@pytest.mark.parametrize("partido", [True, False])
def test_z(partido):
    p, a, datos = pipeline(), Arranque(), muestras()
    if partido:
        assert a.entregar(p, datos[:300]) is None
        datos = datos[300:]
    info = a.entregar(p, datos)
    assert info["espera_ms"] == pytest.approx(5.0)
    r = p.nueva_imagen(datos[-1][0], np.zeros((480, 640), np.uint8))
    assert 1000 * r["p_w"][2] == pytest.approx(info["z_modelo_mm"], abs=1e-8)
    assert abs(r["p_w"][2]) < 1e-5


def test_rechazar_giro():
    p, a, datos = pipeline(), Arranque(), muestras()
    for i, (_, w, _) in enumerate(datos):
        w[0] = i % 2
    assert a.entregar(p, datos) is None
    assert p.filtro is None and not p.reposo


def test_sysfs(tmp_path):
    assert adaptador(1, tmp_path) is None
    fisico = tmp_path / "1f00074000.i2c"
    fisico.mkdir()
    (tmp_path / "i2c-1").symlink_to(fisico)
    assert adaptador(1, tmp_path) == str(fisico)


def test_huecos():
    estado = dict(hueco_max_ms=0.0, intervalos_mayores_7_5ms=0)
    f = io.StringIO()
    eventos = [("imu", 0), ("imagen", 1), ("imu", 5000000), ("imu", 15000000)]
    assert list(observar(eventos, csv.writer(f), estado)) == eventos
    assert estado == dict(hueco_max_ms=10.0, intervalos_mayores_7_5ms=1)
    assert len(f.getvalue().splitlines()) == 2
