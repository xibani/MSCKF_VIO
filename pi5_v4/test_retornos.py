"""Pruebas del análisis de retornos. No requieren el visor."""

import numpy as np
from scipy.spatial.transform import Rotation
from .retornos import leer, apoyos, ciclos


def serie(valores):
    x = np.repeat(valores, 40)
    return (
        np.arange(len(x)) / 10,
        np.column_stack((x, 0 * x, 0 * x)),
        Rotation.identity(len(x)),
    )


def test_ida_sola():
    assert not ciclos(apoyos(*serie([0, 0.6])), 0.6)


def test_dos_ciclos():
    a, b = ciclos(apoyos(*serie([0, 0.6, 0.02, 0.62, 0.04])), 0.6)
    np.testing.assert_allclose(
        [a["cierre_mm"], b["cierre_mm"], b["acumulado_mm"]], [20, 20, 40]
    )


def test_signo_y_eje():
    t, p, r = serie([0, 0.60, 0])
    p[-40:, 2] = -0.04
    (a,) = ciclos(apoyos(t, p, r), 0.60)
    np.testing.assert_allclose([a["dz_mm"], a["cierre_mm"]], [-40, 40])


def test_sin_movimiento():
    assert not ciclos(apoyos(*serie([0, 0, 0])), 0.6)


def test_no_mezclar_paradas_intermedias():
    (a,) = ciclos(apoyos(*serie([0, 0.3, 0.6, 0.3, 0])), 0.6)
    assert a["ida_cm"] == 60 and a["vuelta_cm"] == 60


def test_csv_parcial(tmp_path):
    ruta = tmp_path / "t.csv"
    ruta.write_text("#t_ns\n1,0,0,0,1,0,0,0,1,0,0,0,1\n2,0,0")
    assert len(leer(ruta)[0]) == 1
