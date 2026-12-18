"""Comprobaciones locales con preintegración y cámara simuladas."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pi5_ab4431.__main__ import app
from pi5_ab4432.motor import Diagnostico
from pi5_v5.archivo import grabar
from vins.preintegracion import BG
from vio.constantes import G
from vio.estado import estado_inicial
from vio.msckf import inyectar_imu

from .motor import ejecutar
from .vertical import FactorVertical, Vertical, eje_imu, instalar_vertical


def test_vertical_inclinada_y_jacobiano():
    R = np.array([[1.0, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    n = eje_imu(R)
    np.testing.assert_allclose(n, [0, 0.6, 0.8])
    e = estado_inicial(R, b_g=[0.02, 0.003, 0.001])
    f = FactorVertical(3, [0.01, 0.001, 0.002], 0.0005, n)
    n[:] = 0
    r, (J,) = f.evaluar_bloques([e])
    assert r.shape == (1,) and r[0] == pytest.approx(0.0004)
    h = 1e-7

    def residual(dx):
        return f.evaluar_bloques([inyectar_imu(e, dx)])[0]

    numerico = np.column_stack(
        [(residual(h * u) - residual(-h * u)) / (2 * h) for u in np.eye(15)]
    )
    np.testing.assert_allclose(J, numerico, atol=1e-10)
    np.testing.assert_allclose(f.informacion(), [[4e6]])
    assert np.linalg.matrix_rank(J.T @ f.informacion() @ J) == 1
    assert (J[:, BG] @ np.array([0.1, 0.8, -0.6]))[0] == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize(
    "R", [np.zeros((3, 3)), np.eye(2), np.diag([-1, 1, 1]), np.full((3, 3), np.nan)]
)
def test_orientacion_invalida(R):
    with pytest.raises(ValueError):
        eje_imu(R)


@pytest.mark.parametrize("n", [[0, 0, 0], [1, 1, 1], [0, np.nan, 1], [1, 0]])
def test_eje_invalido(n):
    with pytest.raises(ValueError):
        FactorVertical(0, np.zeros(3), 0.0005, n)


def test_remapeo_al_salir_de_ventana():
    v = SimpleNamespace(
        frames=[SimpleNamespace(id=k) for k in (3, 5, 8)],
        _problema=lambda: (SimpleNamespace(priores=[]), []),
    )
    inputs = instalar_vertical(v)
    inputs[5] = (np.zeros(3), 0.0005, np.array([0.0, 0.0, 1.0]))
    for _ in range(2):
        ps = v._problema()[0].priores
        assert len(ps) == 1 and ps[0].indices == [1]
    v.frames.pop(0)
    assert v._problema()[0].priores[0].indices == [0]
    v.frames.pop(0)
    assert not v._problema()[0].priores and not inputs


def test_vertical_con_sesgo_y_sin_giros(tmp_path):
    from pi5_ab4435.giro import SinGiro

    b, s = app.cargar_calibracion_imu(
        ruta=Path(app.__file__).with_name("imu_piloto.yaml")
    )
    gris = np.random.default_rng(99).integers(0, 256, (480, 640), np.uint8)

    def eventos():
        for i in range(1701):
            t = i * 5000000
            w = np.radians(0.023) if i > 500 else 0.0
            yield "imu", t, np.array([0.0, 0.0, w]), b + s * np.array([0.0, 0.0, G])
            if i >= 500 and i % 20 == 0:
                yield "imagen", t - 20000000, gris

    raw = tmp_path / "entrada.ab43"
    with raw.open("xb") as salida:
        for _ in grabar(eventos(), salida):
            pass
    base, vertical, sin = [], [], []
    for clase, filas in [(Diagnostico, base), (Vertical, vertical), (SinGiro, sin)]:
        res = ejecutar(raw, tmp_path / clase.__name__, filas, clase)
        assert len(res["arranques"]) == 1 and res["imagenes_sincronizadas"] == 61
    assert not any(f["giro_sombra"] for f in sin)
    tray = "tramo_000/vio_trayectoria.csv"
    assert (tmp_path / "Diagnostico" / tray).read_bytes() == (
        tmp_path / "SinGiro" / tray
    ).read_bytes()
    aceptadas = [i for i, f in enumerate(vertical) if f["zaru_nueva"]]
    assert len(aceptadas) >= 2
    i = aceptadas[0]
    assert vertical[i]["zaru_activas"] == 0 and vertical[i + 1]["zaru_activas"] == 1
    assert vertical[i]["eje_imu_z"] == pytest.approx(1.0, abs=1e-5)
    assert vertical[i]["zaru_vertical_rad_s"] == pytest.approx(
        np.radians(0.023), abs=1e-8
    )
    assert abs(vertical[-1]["yaw_deg"]) < abs(base[-1]["yaw_deg"])
    assert [f["zupt"] for f in base] == [f["zupt"] for f in vertical]
