"""Pruebas con recorridos horizontales y con referencia girada."""

from zipfile import ZipFile
import numpy as np
from scipy.spatial.transform import Rotation
from .diagnostico_ab import descomponer, examinar, exportar


def test_transversal():
    x = descomponer(
        np.zeros(3), np.array([0, 0.6, 0.01]), np.array([-0.02, 0.001, -0.003])
    )
    np.testing.assert_allclose(x, [1, 20, -3])


def apoyo(i, x):
    return i, i + 1, np.array([x, 0.0, 0.0]), Rotation.identity()


def test_seis_sin_b():
    tabla, c = examinar(
        [apoyo(i, x) for i, x in enumerate([0, 0.3, 0, 0.4, 0.25, 0.02])], 0.6
    )
    assert not c
    assert [r[1] for r in tabla] == list("A?A??A")


def test_dos_ciclos():
    _, c = examinar(
        [apoyo(i, x) for i, x in enumerate([0, 0.60, 0.01, 0.61, 0.03])], 0.60
    )
    np.testing.assert_allclose([r[3] for r in c], [10, 20])


def test_archivo(tmp_path):
    d = tmp_path / "tramo_013"
    d.mkdir()
    (d / "vio_trayectoria.csv").write_text("1,0,0,0,1,0,0,0,1,0,0,0,1\n")
    (tmp_path / "estado.csv").write_text("segmento,imu_ns\n12,1\n13,2\n")
    (tmp_path / "huecos.csv").write_text(
        "t_previo_ns,t_actual_ns,intervalo_ms\n5,10,5\n"
    )
    path = tmp_path / "test.zip"
    exportar(tmp_path, [13], 0.6, path)
    with ZipFile(path) as z:
        assert b"12,1" not in z.read("estado.csv")
        assert b"13,2" in z.read("estado.csv")
        assert b"5,10" not in z.read("huecos.csv")
