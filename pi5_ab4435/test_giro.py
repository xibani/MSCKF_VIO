"""Giro sintético observado por una cámara calibrada y el estimador nativo."""

from pathlib import Path

import cv2
import numpy as np

from pi5_ab4431.__main__ import app
from pi5_ab4432.motor import Diagnostico
from pi5_ab4434.motor import ejecutar
from pi5_v5.archivo import grabar
from vio.constantes import G

from .giro import SinGiro


def secuencia():
    K, dist, _ = app.cargar_intrinsecos()
    extr = app.cargar_config("camara_imu")
    R = np.array(extr["R_i_c"])
    b, s = app.cargar_calibracion_imu(
        ruta=Path(app.__file__).with_name("imu_piloto.yaml")
    )
    puntos = np.random.default_rng(67).uniform([6, -4, -3], [9, 4, 3], (800, 3))
    ang = prev = 0.0
    for i in range(1501):
        t = i * 5000000
        w = np.radians(5.0) if 680 < i <= 1040 else 0.0
        ang += (prev + w) * 0.0025
        prev = w
        yield "imu", t, np.array([0.0, 0.0, w]), b + s * np.array([0.0, 0.0, G])
        if i >= 500 and i % 20 == 0:
            pose = cv2.Rodrigues(np.array([0.0, 0.0, ang]))[0]
            rays = (puntos @ pose - np.array(extr["p_i_c_m"])) @ R
            uv, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, dist)
            gris = np.zeros((480, 640), np.uint8)
            for x, y in np.rint(uv.reshape(-1, 2) * 16).astype(int):
                cv2.circle(gris, (x, y), 38, 200, -1, cv2.LINE_AA, 4)
            yield "imagen", t - extr["t_d_ns"], cv2.GaussianBlur(gris, (5, 5), 1.0)


def test_rotacion_real_del_modelo(tmp_path):
    ruta = tmp_path / "entrada.ab43"
    with ruta.open("xb") as f:
        for _ in grabar(secuencia(), f):
            pass
    ref, ensayo = [], []
    for clase, filas in [(Diagnostico, ref), (SinGiro, ensayo)]:
        res = ejecutar(ruta, tmp_path / clase.__name__, filas, clase)
        assert len(res["arranques"]) == 1 and res["imagenes_sincronizadas"] == 51
    giros = [f for f in ref if f["giro_puro"]]
    sombra = [f for f in ensayo if f["giro_sombra"]]
    assert giros and sombra and giros[0]["imu_ns"] == sombra[0]["imu_ns"]
    assert all(f["sigma_v_nueva"] == 0.15 for f in giros)
    assert all(not f["giro_puro"] and not f.get("zaru_activas") for f in ensayo)
    assert all(f["sigma_v_nueva"] is None for f in sombra)
    assert any(f["zupt"] for f in ensayo)
    assert all(f["sigma_v_nueva"] == 0.01 for f in ensayo if f["zupt"])
    assert [f["zupt"] for f in ref] == [f["zupt"] for f in ensayo]


def test_veto_si_candidato():
    instancia = object.__new__(SinGiro)
    instancia.candidato = True
    assert instancia.solo_gira(None) == (False, {})
    assert instancia.sombra == 0
