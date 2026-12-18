"""Pruebas sintéticas de lectura, aislamiento de la ventana y control de integridad."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from pi5_ab4436.escena import secuencia
from pi5_rc3.comun import diagnostico, reproducir
from pi5_rc3.motor import Candidata
from pi5_v4.motor import LoteV4
from pi5_v5.archivo import grabar
from vins.factores import FactorPriorEstado, FactorVisual
from vins.optimizador import ProblemaLote, Punto
from vio.config import cargar_config
from vio.estado import estado_inicial

from . import __main__ as app
from .punto import Sonda, aislar, copiar


def lote():
    a = estado_inicial(np.eye(3))
    b = a.copia()
    b.p_w[0] = 0.1
    pts = [Punto(0, np.zeros(2), np.array([0.0, 0.0, 0.5]))]
    vis = [FactorVisual(0, 1, np.array([-0.05, 0.01]))]
    pr = [FactorPriorEstado(i, e, np.full(15, 0.01)) for i, e in enumerate((a, b))]
    return ProblemaLote([a, b], pts, [], vis, None, np.eye(3), np.zeros(3), priores=pr)


def test_copia_independiente():
    p = lote()
    q = copiar(p, False)
    assert q.n_puntos == 0 and not q.factores_visuales and not q.factores_ancla
    q.estados[0].p_w[0] = 9
    q.priores[0].W[0, 0] = 0
    assert p.estados[0].p_w[0] == 0 and p.priores[0].W[0, 0] > 0
    assert p.n_puntos == 1 and p.factores_visuales


def test_efecto_y_signo():
    cfg = cargar_config("vins")
    p = lote()
    _, r = aislar(p, LoteV4(cfg, 620).optimizar, cfg, 620, 2)
    assert r["copia_verificada"] and r["efecto_local_mm"] > 0
    assert r["paso_sin_mm"] == pytest.approx(100.0)
    assert r["efecto_local_mm_y"] < 0.0
    assert r["antes_observaciones"] == 2
    assert r["antes_max_residuo_px"] == pytest.approx(6.2)
    assert r["efecto_local_mm"] == pytest.approx(
        np.linalg.norm([r["paso_con_mm_" + k] - r["paso_sin_mm_" + k] for k in "xyz"])
    )


def test_rechazar_copia_inconsistente():
    cfg = cargar_config("vins")

    def falso(prob, iteraciones_max):
        prob.estados[0].p_w[0] = 10

    with pytest.raises(ValueError, match="copia"):
        aislar(lote(), falso, cfg, 620, 2)


class UnaPista:
    """Solo en tests. Forzar ventanas con un punto en una escena multivista."""

    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if hasattr(v, "_test_uno"):
            return
        v._test_uno = True
        base = v._triangular_pendientes

        def triangular():
            info = base()
            activos = [
                p for p in v.puntos.values() if p.theta is not None and len(p.obs) >= 2
            ]
            for p in activos[1:]:
                p.theta = None
            return info

        v._triangular_pendientes = triangular


class ControlUna(UnaPista, Candidata):
    pass


class SondaUna(UnaPista, Sonda):
    pass


def test_nativo_control_completo_y_zip(tmp_path, monkeypatch):
    with (tmp_path / "entrada.ab43").open("xb") as f:
        for _ in grabar(secuencia(True), f):
            pass
    original = tmp_path / "original"
    res, x = reproducir(tmp_path, original, ControlUna)
    info = diagnostico(original, res, x)
    t = next(
        i
        for i, f in enumerate(x)
        if int((original / "estado.csv").read_text().splitlines()[i + 1].split(",")[5])
        == 1
    )
    for n in ("tramo_000", "estado.csv", "decisiones.csv"):
        (original / n).rename(tmp_path / n)
    monkeypatch.setattr(app, "registro", lambda d: ({}, res))
    monkeypatch.setattr(app, "P10", {k: info[k] for k in app.P10})
    monkeypatch.setattr(app, "OBJETIVO", x[t]["imu_ns"])
    monkeypatch.setattr(app, "Sonda", SondaUna)
    z = tmp_path / "prueba.zip"
    meta = app.analizar(tmp_path, z)
    assert meta["casos"] >= 1 and meta["objetivo"]["imagen"] == t + 1
    assert meta["control"] == info
    with ZipFile(z) as doc:
        assert doc.testzip() is None
        assert set(doc.namelist()) == {
            "puntos.csv",
            "decisiones.csv",
            "estado.csv",
            "informe.json",
        }
        assert json.loads(doc.read("informe.json"))["objetivo"]["copia_verificada"] == 1


def test_no_modificar_salida(tmp_path):
    z = tmp_path / "existente.zip"
    z.write_bytes(b"previo")
    with pytest.raises(FileExistsError):
        app.analizar(tmp_path, z)
    assert z.read_bytes() == b"previo"


def test_rechazar_otras_referencias(tmp_path, monkeypatch):
    monkeypatch.setattr(
        app,
        "registro",
        lambda d: (
            {},
            {"imagenes_sincronizadas": 600, "poses": 599, "estados": {}, "td_ns": 1},
        ),
    )
    (tmp_path / "tramo_000").mkdir()
    (tmp_path / "tramo_000/vio_trayectoria.csv").write_bytes(b"otra")
    (tmp_path / "decisiones.csv").write_bytes(b"")
    with pytest.raises(ValueError, match="Discrepancias"):
        app.analizar(tmp_path, tmp_path / "z.zip")
    assert not (tmp_path / "z.zip").exists()
