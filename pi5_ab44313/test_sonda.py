"""Pruebas offline de los controles y de la atribución por tramos."""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from pi5_ab4436.escena import secuencia
from pi5_ab44310.test_punto import lote
from pi5_ab44311.admision import Ensayo
from pi5_rc3.comun import diagnostico, reproducir
from pi5_v5.archivo import grabar
from vins.factores import FactorVelocidadNula

from . import __main__ as app
from .sonda import comprobar_copia, indices_giro, quitar


def test_separacion_y_aislamiento():
    p = lote()
    p.priores.extend([FactorVelocidadNula(0, 0.01), FactorVelocidadNula(1, 0.15)])
    frames = [SimpleNamespace(t_ns=t) for t in (101, 102)]
    g, z = indices_giro(
        p, frames, {101: {"giro_puro": 0, "zupt": 1}, 102: {"giro_puro": 1, "zupt": 0}}
    )
    assert g == {1} and z == {0}
    q = quitar(p, g)
    assert len(q.priores) == 3 and len(p.priores) == 4
    assert q.priores[-1].indices == [0]
    assert len(q.factores_visuales) == len(p.factores_visuales) == 1
    q.estados[0].p_w[0] += 1
    assert p.estados[0].p_w[0] == 0
    with pytest.raises(ValueError, match="copia"):
        comprobar_copia(p, q)


def test_no_adivinar_por_sigma():
    p = lote()
    p.priores.append(FactorVelocidadNula(0, 0.15))
    with pytest.raises(ValueError, match="identificar"):
        indices_giro(p, [SimpleNamespace(t_ns=7)], {})


def serie():
    f = []
    for i, x in enumerate([0, 0, 0.60, 0, 0, 0.59, 0]):
        r = {
            "estado": "ok",
            "imagen": i + 1,
            "imu_ns": 100000000 * i,
            "dt_s": 0.1,
            "giro_puro": 0,
            "factores_v0": 0,
            "n_giro_activos": 0,
            "n_reposo_activos": 0,
        }
        for k in (
            "p_m",
            "v_m_s",
            "dp_pred_m",
            "dp_ajuste_m",
            "dv_pred_m_s",
            "dv_ajuste_m_s",
        ):
            for a in "xyz":
                r[k + "_" + a] = 0.0
        r["p_m_y"] = x
        if i:
            r["dp_pred_m_y"] = x - f[-1]["p_m_y"] - 0.002
            r["dp_ajuste_m_y"] = 0.002
        f.append(r)
    return f


def test_proyeccion_ida_y_vuelta():
    s = serie()
    app.verificar(s)
    r = app.trayectos(s, [(i, i + 1) for i in range(7)])
    assert [f["distancia_mm"] for f in r] == pytest.approx([600, 600, 590, 590])
    assert [f["ajuste_mm"] for f in r] == pytest.approx([2, -2, 2, -2])


@pytest.mark.parametrize("campo", ["dp_pred_m_z", "dv_ajuste_m_s_y", "dt_s"])
def test_error_de_reconstruccion(campo):
    s = serie()
    s[4][campo] += 0.01
    with pytest.raises(ValueError):
        app.verificar(s)


def test_destino_previo(tmp_path):
    z = tmp_path / "antes.zip"
    z.write_bytes(b"antes")
    with pytest.raises(FileExistsError):
        app.analizar(tmp_path, z)
    assert z.read_bytes() == b"antes"


def test_reproduccion_completa(tmp_path, monkeypatch):
    with (tmp_path / "entrada.ab43").open("xb") as f:
        for _ in grabar(secuencia(True), f):
            pass
    original = tmp_path / "original"
    res, x = reproducir(tmp_path, original, Ensayo)
    info = diagnostico(original, res, x)
    raw = (original / app.TRAY).read_bytes()
    for n in ("tramo_000", "estado.csv", "decisiones.csv"):
        (original / n).rename(tmp_path / n)
    monkeypatch.setattr(app, "registro", lambda d: ({}, res))
    monkeypatch.setattr(app, "P10", {k: info[k] for k in app.P10})
    monkeypatch.setattr(app, "REFERENCIA", info)
    monkeypatch.setattr(
        app, "APOYOS", [(i, i + 1) for i in [3, 36, 39, 42, 45, 48, 51]]
    )
    z = tmp_path / "verificado.zip"
    m = app.analizar(tmp_path, z)
    assert m["copias_verificadas"] > 0
    with ZipFile(z) as doc:
        assert doc.testzip() is None
        assert doc.read(app.TRAY) == raw
        assert json.loads(doc.read("informe.json"))["control_44311"] == info
        assert len(app.filas_csv(doc.read("tramos.csv"))) == 4
        filas = app.filas_csv(doc.read("decisiones.csv"))
        assert any(float(f["efecto_local_mm"] or 0) > 0 for f in filas)
