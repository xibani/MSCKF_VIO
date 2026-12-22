"""Pruebas sin sensores, sin red externa y sin servicios."""

import csv
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pi5_estable import __main__ as app
from pi5_estable.continuidad import Continuidad
from vio import protocolo
from vio.pipeline import leer_poses

from .escenas import oscuridad, secuencia


def comprobador():
    v = Continuidad()
    t = 0

    def paso(n, estrecho=False, dt=100, **kw):
        nonlocal t
        t += dt * 1_000_000
        r = {
            "t_ns": t,
            "p_w": np.zeros(3),
            "R_w_i": np.eye(3),
            "v_w": np.zeros(3),
            "msckf": {},
            "frontend": {"seguidos": n},
        }
        r.update(kw)
        xy = np.random.default_rng(42).uniform(0, 5 if estrecho else 420, (n, 2))
        return v.evaluar(r, SimpleNamespace(puntos=xy), (480, 640))

    return v, paso


def test_reaparicion_inestable():
    v, paso = comprobador()
    assert paso(36) == "ok"
    assert all(paso(0) == "sin_apoyo" for _ in range(10))
    assert paso(37, estrecho=True) == "recuperando"
    assert paso(14) == "recuperando"
    assert paso(28) == paso(28) == "recuperando"
    assert paso(32, dt=200) == "recuperando"
    assert paso(3) == "sin_apoyo"
    assert paso(20) == paso(20) == "recuperando"
    assert paso(24) == paso(34) == "local"
    assert v.incierto and v.recuperaciones == 1
    assert not Continuidad().incierto


@pytest.mark.parametrize(
    "valores,fallo",
    [
        ({"p_w": np.full(3, np.nan)}, "no_finito"),
        ({"R_w_i": np.zeros((3, 3))}, "rotacion_invalida"),
        ({"v_w": np.array([9.0, 0.0, 0.0])}, "velocidad_excesiva"),
    ],
)
def test_protecciones(valores, fallo):
    _, paso = comprobador()
    for _ in range(10):
        paso(0)
    assert paso(0, **valores) == fallo


@pytest.mark.parametrize("desde,hasta", [(5.7, 5.9), (5.7, 7.1), (5.0, 8.5)])
def test_oscuridad_en_movimiento(tmp_path, desde, hasta, monkeypatch):
    cv2.setNumThreads(1)
    cfg, _, _, tam, crear = app.preparar()
    cfg["control"]["puerto"] = 0
    paquetes = []
    visor = app.Visor(cfg, 0, {}, vivo=False, video=False)
    visor.continuidad = True

    def enviar(b, d):
        paquetes.append(b)
        return True

    monkeypatch.setattr(visor, "enviar", enviar)
    d = tmp_path / "salida"
    try:
        res = app.procesar(
            oscuridad(desde, hasta), crear, tam, d, continuidad=True, enlace=visor
        )
    finally:
        visor.close()
    with (d / "estado.csv").open() as f:
        filas = list(csv.DictReader(f))
    assert not res["estados"].get("reinicios")
    assert res["recuperaciones"] == 1
    assert max(int(f["segmento"]) for f in filas) == 0
    assert all(None not in f and all(x is not None for x in f.values()) for f in filas)
    t, p, R = leer_poses(d / "tramo_000/vio_trayectoria.csv")
    assert np.isfinite(p).all() and np.isfinite(R).all()
    tl, pl, rl = leer_poses(d / "tramo_000/vio_local.csv")
    assert np.isfinite(pl).all() and np.isfinite(rl).all()
    assert t[-1] < tl[0] and len(tl) == res["poses_locales"]
    assert list(tl) == [
        protocolo.leer_paquete(b)["t_ns"] for b in paquetes if b[0] == 7
    ]
    assert list(t) == [
        protocolo.leer_paquete(b)["t_ns"] for b in paquetes if b[0] == 2
    ]
    t = np.concatenate((t, tl))
    assert len(t) == res["poses"] == visor.emitidos
    assert not np.any((desde * 1e9 <= t) & (t < hasta * 1e9))
    assert t[-1] > hasta * 1e9
    assert res["tramos_origen_incierto"] == [0]
    assert filas[-1]["estado"] == "local"
    if hasta == 7.1:
        assert t[(t >= hasta * 1e9).argmax()] < 8e9
    # Solo la primera orden de borrado lleva t = 0.
    orientaciones = [protocolo.desempaquetar(b)[0] for b in paquetes if b[0] == 1]
    assert orientaciones.count(0) == 1
    assert len(orientaciones) == visor.orientaciones + 1
    assert set(orientaciones[1:]) == {
        int(x["imu_ns"]) for x in filas if x["estado"] in ("sin_apoyo", "recuperando")
    }
    assert set(t).isdisjoint(orientaciones)
    assert all(
        float(x["y_desv"]) < 5
        for x in filas
        if desde * 1e9 <= int(x["imu_ns"]) < hasta * 1e9
    )


@pytest.mark.parametrize(
    "sensor,limite,motivo",
    [("imagen", 0.7, "hueco_camara"), ("imu", 0.05, "hueco_imu")],
)
def test_corte_real(tmp_path, sensor, limite, motivo):
    def cortar():
        for evento in secuencia(False):
            if evento[0] == sensor and 3.1e9 <= evento[1] < (3.1 + limite) * 1e9:
                continue
            if evento[1] > 4.4e9:
                break
            yield evento

    *_, tam, crear = app.preparar()
    d = tmp_path / "vivo"
    res = app.procesar(cortar(), crear, tam, d, continuidad=True)
    assert res["estados"][motivo] == res["estados"]["reinicios"] == 1
    with (d / "estado.csv").open() as f:
        filas = list(csv.reader(f))
    assert all(len(f) == len(filas[0]) for f in filas)
