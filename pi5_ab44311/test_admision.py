"""Pruebas offline de la regla y su integración nativa. Sin acceso a sensores."""

from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from pi5_ab4436.escena import secuencia
from pi5_rc3.comun import diagnostico, reproducir
from pi5_v5.archivo import grabar
from vins.ventana import PuntoVentana
from vio.estado import estado_inicial

from . import __main__ as app
from .admision import revisar


def ventana(error=20.73):
    frames = [SimpleNamespace(id=i, estado=estado_inicial(np.eye(3))) for i in [3, 5]]
    p = PuntoVentana(
        9,
        3,
        np.zeros(2),
        np.array([0.0, 0.0, 1.0]),
        {3: np.zeros(2), 5: np.array([0.0, error / 512])},
    )
    return SimpleNamespace(
        frames=frames,
        puntos={9: p},
        focal=512.0,
        cfg_v={"rechazo_px": 4.0},
        R_i_c=np.eye(3),
        p_i_c=np.zeros(3),
    )


@pytest.mark.parametrize(
    "error,giro,espera",
    [
        (20.73, True, True),
        (20.73, False, False),
        (4.0, True, False),
        (0.376, True, False),
    ],
)
def test_condiciones(error, giro, espera):
    v = ventana(error)
    cuenta = {"triangulados": 1}
    r = revisar(v, {9}, giro, cuenta)
    assert r["max_px"] == pytest.approx(error)
    assert r["aplazada"] == espera
    assert (v.puntos[9].theta is None) == espera
    assert cuenta["triangulados"] == int(not espera)
    assert len(v.puntos[9].obs) == 2
    assert v.puntos[9].obs[5][1] == error / 512


def test_reintentar():
    v = ventana()
    assert revisar(v, {9}, True, {"triangulados": 1})["aplazada"]
    v.puntos[9].theta = np.array([0.0, 0.0, 1.0])
    v.frames[-1].estado.p_w[1] = -20.73 / 512
    assert not revisar(v, {9}, True, {"triangulados": 1})["aplazada"]


def test_no_afectar_establecidos_ni_grupos():
    v = ventana()
    assert not revisar(v, set(), True, {"triangulados": 1})
    v.puntos[10] = PuntoVentana(
        10, 3, np.zeros(2), np.array([0.0, 0.0, 1.0]), v.puntos[9].obs
    )
    assert not revisar(v, {9, 10}, True, {"triangulados": 2})
    assert all(p.theta is not None for p in v.puntos.values())


def test_no_finito():
    with pytest.raises(ValueError, match="finito"):
        revisar(ventana(np.nan), {9}, True, {"triangulados": 1})


def test_no_sobrescribir(tmp_path):
    z = tmp_path / "previo.zip"
    z.write_bytes(b"previo")
    with pytest.raises(FileExistsError):
        app.analizar(tmp_path, z)
    assert z.read_bytes() == b"previo"


def test_reproducir_con_intervencion(tmp_path, monkeypatch):
    from pi5_v3 import geometria

    with (tmp_path / "entrada.ab43").open("xb") as f:
        for _ in grabar(secuencia(True), f):
            pass
    out = tmp_path / "control"
    res, x = reproducir(tmp_path, out)
    info = diagnostico(out, res, x)
    t = next(i + 1 for i, f in enumerate(x[:-1]) if f["giro_puro"])
    for n in ("tramo_000", "estado.csv", "decisiones.csv"):
        (out / n).rename(tmp_path / n)
    monkeypatch.setattr(app, "registro", lambda d: ({}, res))
    monkeypatch.setattr(app, "P10", {k: info[k] for k in app.P10})
    monkeypatch.setattr(app, "OBJETIVO", x[t]["imu_ns"])
    monkeypatch.setattr(app, "APOYOS", [(i, i + 2) for i in range(0, 70, 10)])
    orig = geometria.triangular

    def inyectar(v):
        if v.frames[-1].t_ns != x[t]["imu_ns"]:
            return orig(v)
        assert not any(p.theta is not None for p in v.puntos.values())
        p = next(p for p in v.puntos.values() if len(p.obs) > 1)
        p.theta = np.array([*p.xy_ancla, 1.0])
        p.obs[list(p.obs)[-1]] = p.obs[list(p.obs)[-1]] + np.array([0.04, 0.0])
        return {"triangulados": 1, "detras": 0, "sin_paralaje": 0, "cortas": 0}

    monkeypatch.setattr(geometria, "triangular", inyectar)
    z = tmp_path / "ensayo.zip"
    meta = app.analizar(tmp_path, z)
    assert meta["comparacion"]["primera_imagen_aplazada"] == t + 1
    with ZipFile(z) as doc:
        assert doc.testzip() is None
        fila = app.filas_csv(doc.read("decisiones.csv"))[t]
        assert fila["aplazada"] == "1" and fila["puntos_3d"] == "0"
        assert fila["factores_visuales"] == "0"
        assert doc.read(app.TRAY)
    y = [dict(f) for f in x]
    y[0]["p_m_z"] += 0.01
    with pytest.raises(ValueError, match="previa"):
        app.comparar(x, y)
    y[0]["imu_ns"] += 1
    with pytest.raises(ValueError, match="temporales"):
        app.comparar(x, y)
