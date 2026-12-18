"""Pruebas deterministas del factor y las condiciones de aplicación."""

import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pi5_ab4431.__main__ import HUELLA, app
from pi5_v5.archivo import grabar
from vio.constantes import G
from vio.estado import estado_inicial
from vio.msckf import inyectar_imu

from .comun import ejecutar_zaru, rumbo
from .zaru import Detector, FactorZaru, filtro_imu, instalar


def test_jacobiano_factor():
    e = estado_inicial(np.eye(3), b_g=np.array([0.002, 0.003, 0.001]))
    f = FactorZaru(2, [0.001, 0.002, -0.001], 0.0005)
    r, (J,) = f.evaluar_bloques([e])
    np.testing.assert_allclose(r, [0.001, 0.001, 0.002])

    def evaluar(dx):
        return f.evaluar_bloques([inyectar_imu(e, dx)])[0]

    h = 1e-7
    numerico = np.column_stack(
        [(evaluar(h * u) - evaluar(-h * u)) / (2 * h) for u in np.eye(15)]
    )
    np.testing.assert_allclose(J, numerico, atol=1e-9)
    np.testing.assert_allclose(f.informacion(), np.eye(3) * 4e6)


@pytest.mark.parametrize("sigma", [0, -0.1, np.inf, np.nan])
def test_sigma(sigma):
    with pytest.raises(ValueError):
        FactorZaru(0, np.zeros(3), sigma)


def test_remapear_sin_duplicar():
    def problema():
        return SimpleNamespace(priores=[]), []

    v = SimpleNamespace(
        frames=[SimpleNamespace(id=i) for i in [3, 5, 6]], _problema=problema
    )
    medidas = instalar(v)
    medidas[5] = (np.zeros(3), 0.001)
    for i in range(2):
        prob, _ = v._problema()
        assert len(prob.priores) == 1 and prob.priores[0].indices == [1]
    v.frames.pop(0)
    assert v._problema()[0].priores[0].indices == [0]
    v.frames.pop(0)
    assert not v._problema()[0].priores and not medidas


def fila(i=0):
    r = {
        "imu_ns": i * 100000000,
        "zupt": 1,
        "giro_puro": 0,
        "dt_s": 0.1,
        "max_dt_s": 0.005,
        "seguidos": 50,
        "std_w_dps": 0.04,
        "std_a": 0.05,
        "residual_g": 0.03,
    }
    for k in "xyz":
        r["v_m_s_" + k] = 0.0
        r["w_rad_s_" + k] = 0.0004
        r["wc_rad_s_" + k] = 0.0004
    return r


@pytest.mark.parametrize(
    "campo,valor,motivo",
    [
        ("zupt", 0, "movimiento"),
        ("giro_puro", 1, "movimiento"),
        ("seguidos", 10, "pistas"),
        ("wc_rad_s_x", 0.01, "giro"),
        ("max_dt_s", 0.016, "hueco"),
        ("dt_s", 0.3, "hueco"),
        ("v_m_s_z", 0.06, "velocidad"),
        ("std_a", 0.4, "vibracion"),
        ("residual_g", 0.4, "vibracion"),
        ("std_w_dps", 0.5, "vibracion"),
    ],
)
def test_vetos(campo, valor, motivo):
    f = fila()
    f[campo] = valor
    assert filtro_imu(f) == motivo


def imagen():
    return cv2.GaussianBlur(
        np.random.default_rng(42).integers(0, 256, (240, 320), np.uint8), (5, 5), 1.0
    )


def camara():
    return SimpleNamespace(
        K=np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1.0]]),
        dist=np.zeros(5),
        R_c_i=np.eye(3),
    )


def test_bloques_sin_solapamiento():
    d = Detector()
    g = imagen()
    p = camara()
    aceptadas = []
    for i in range(45):
        f = fila(i)
        m = d.paso(f, g, np.eye(3), p)
        if m is not None:
            np.testing.assert_allclose(m, np.full(3, 0.0004))
            aceptadas.append((f["zaru_desde_ns"], f["imu_ns"]))
    assert aceptadas == [(0, 2000000000), (2100000000, 4100000000)]


def test_vetar_sin_textura():
    d = Detector()
    img = np.zeros((240, 320), np.uint8)
    d.paso(fila(), img, np.eye(3), camara())
    f = fila(1)
    assert d.paso(f, img, np.eye(3), camara()) is None
    assert f["filtro_zaru"] == "veto_optico"


def test_giro_muy_lento_falso_reposo():
    d = Detector()
    g = imagen()
    vetos = []
    for i in range(40):
        # 0,1 grados por segundo supera el veto óptico acumulado.
        M = cv2.getRotationMatrix2D((160, 120), i * 0.01, 1.0)
        f = fila(i)
        f["wc_rad_s_z"] = np.radians(0.1)
        assert d.paso(f, cv2.warpAffine(g, M, (320, 240)), np.eye(3), camara()) is None
        vetos.append(f["filtro_zaru"])
    assert "veto_optico" in vetos


def test_no_fingir_reposo_final():
    a = [{"t_s": i / 10, "zupt": 0} for i in range(50)]
    assert rumbo(a, a) is None


def test_sesgo_conocido_en_v5(tmp_path, monkeypatch):
    yaml = Path(app.__file__).with_name("imu_piloto.yaml")
    b, s = app.cargar_calibracion_imu(ruta=yaml)
    gris = np.random.default_rng(43).integers(0, 256, (480, 640), np.uint8)

    def eventos():
        for i in range(1701):
            w = np.array([0.0, 0.0, np.radians(0.023) if i > 500 else 0.0])
            yield "imu", i * 5000000, w, b + s * np.array([0.0, 0.0, G])
            if i >= 500 and i % 20 == 0:
                yield "imagen", i * 5000000 - 20000000, gris

    raw = tmp_path / "entrada.ab43"
    with raw.open("xb") as f:
        for _ in grabar(eventos(), f):
            pass
    ref = tmp_path / ("cero437_" + HUELLA[:10])
    monkeypatch.setattr(
        sys,
        "argv",
        ["pi5_v5", "--ab43", str(raw), "--ligero", "--sin-mapa", "--salida", str(ref)],
    )
    app.main()
    tray = ref / "tramo_000/vio_trayectoria.csv"
    previo = tray.read_bytes()
    destino = tmp_path / "prueba.zip"
    m = ejecutar_zaru(tmp_path, destino)
    assert tray.read_bytes() == previo
    assert m["factores_usados"] >= 2
    r = m["rumbo_pareado"]
    assert r["base_dps"] == pytest.approx(0.023, abs=0.0005)
    assert abs(r["zaru_dps"]) < abs(r["base_dps"])
    with zipfile.ZipFile(destino) as z:
        assert "entrada.ab43" not in z.namelist()
        assert json.loads(z.read("resumen.json"))["etapa"] == "44.3.2"
        serie = list(csv.DictReader(io.StringIO(z.read("serie.csv").decode())))
        i = next(i for i, f in enumerate(serie) if f["zaru_nueva"] == "1")
        assert serie[i]["zaru_activas"] == "0" and serie[i + 1]["zaru_activas"] == "1"
        assert serie[i + 14]["zaru_activas"] == "0"
    with pytest.raises(FileExistsError):
        ejecutar_zaru(tmp_path, destino)
