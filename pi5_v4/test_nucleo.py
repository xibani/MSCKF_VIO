"""Equivalencia con la referencia Python antes de activar la V4."""

from threading import Event
from types import SimpleNamespace
import numpy as np
import pytest
from pi5_v3.test_lote import problema, cfg_test, K
from pi5_v3.lote import LotePi
from vins.preintegracion import Preintegracion
from vins.marginalizacion import FactorPriorMarginal
from vio.config import cargar_config
from .nativo import PreRapida, acumular
from .motor import LoteV4, con_cache
from .enlace import Video
from . import servicio


def comparar(a, b):
    for campo in (
        "dR",
        "dv",
        "dp",
        "cov",
        "dt_total",
        "J_R_bg",
        "J_v_bg",
        "J_v_ba",
        "J_p_bg",
        "J_p_ba",
    ):
        np.testing.assert_allclose(
            getattr(a, campo), getattr(b, campo), atol=2e-12, rtol=1e-10, err_msg=campo
        )


@pytest.mark.parametrize("cov", [True, False])
@pytest.mark.parametrize("giro", [0, 1e-9, 0.1, 4.0])
def test_preintegracion(cov, giro):
    rng = np.random.default_rng(42)
    a = Preintegracion(np.zeros(3), np.zeros(3), cargar_config("imu_ruido"), cov)
    b = PreRapida.desde(a)
    for k in range(90):
        m = (
            rng.uniform(0.0003, 0.012),
            giro * rng.normal(size=3),
            rng.normal(size=3) + [0, 0, 9.81],
        )
        a.anadir(*m)
        b.anadir(*m)
    comparar(a, b)
    for pre in (a, b):
        pre.reintegrar(np.full(3, 0.01), np.full(3, 0.12))
    comparar(a, b)
    copia = b.copia()
    copia.anadir(*m)
    comparar(a, b)
    a.anadir(*m)
    comparar(a, copia)


def test_fusion():
    a = Preintegracion(np.zeros(3), np.zeros(3), cargar_config("imu_ruido"))
    b = Preintegracion(np.ones(3) * 0.1, np.ones(3) * 0.02, a.ruido)
    for k in range(14):
        for p in (a, b):
            p.anadir(0.005, np.array([0.0, 0.03, k * 0.01]), np.array([0.01, 2.0, 9.8]))
    x = a.fusionada(b)
    y = PreRapida.desde(a).fusionada(PreRapida.desde(b))
    comparar(x, y)
    assert len(y.medidas) == 28
    for p in (x, y):
        p.anadir(0.003, np.zeros(3), np.ones(3))
    comparar(x, y)


@pytest.mark.parametrize("tipo", ["ninguna", "huber", "cauchy"])
@pytest.mark.parametrize("modo", ["normal", "sin_vision", "detras"])
def test_hessiana(tipo, modo):
    p = problema()
    if modo == "sin_vision":
        p.factores_visuales = []
    if modo == "detras":
        p.thetas[::2, 2] *= -1
    rng = np.random.default_rng(51)
    p.priores.append(
        FactorPriorMarginal(
            [0, 2],
            [p.estados[0], p.estados[2]],
            rng.normal(size=(22, 30)),
            rng.normal(size=22),
        )
    )
    a, b = [c(cfg_test(tipo), K[0, 0]).linealizar(p) for c in (LotePi, LoteV4)]
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-9, atol=1e-6)


def test_cache_no_reutiliza_covarianza_modificada():
    f = problema().factores_imu[0]
    cache = con_cache(f)
    viejo = cache.informacion()
    f.pre.cov *= 2
    np.testing.assert_allclose(cache.informacion(), viejo / 2)


def test_limites():
    with pytest.raises(ValueError):
        acumular(
            dict(H_xl=np.zeros((30, 3))),
            np.array([0]),
            np.array([2]),
            np.array([0]),
            np.zeros((1, 2, 15)),
            np.zeros((1, 2)),
            np.ones(1),
        )


def test_ultimo_video():
    listo, fin = Event(), Event()
    salidas = []

    def lento(i):
        listo.set()
        fin.wait(2)
        salidas.append(i)

    v = Video(lento)
    v.poner((1,))
    assert listo.wait(2)
    v.poner((2,))
    v.poner((3,))
    fin.set()
    v.close()
    assert salidas == [1, 3] and v.omitidos == 1


@pytest.mark.parametrize("fallo", [False, True])
def test_servicio(tmp_path, monkeypatch, fallo):
    sv = servicio.sv
    anterior = tmp_path / "v3.conf"
    anterior.write_text("python -m pi5_v3 --vivo")
    destino = tmp_path / "v4.conf"
    monkeypatch.setattr(sv, "AJUSTE", anterior)
    monkeypatch.setattr(servicio, "DESTINO", destino)
    monkeypatch.setattr(sv, "consultar", lambda *a: str(sv.RAIZ))
    monkeypatch.setattr(servicio.subprocess, "run", lambda *a, **k: None)

    def admin(*args):
        if args[0] == "install":
            destino.write_text(args[-2].read_text())
        if args[0] == "rm":
            destino.unlink()

    monkeypatch.setattr(sv, "admin", admin)
    llamadas = []

    def recargar(m):
        llamadas.append(m)
        if fallo and m == "pi5_v4":
            raise RuntimeError("visor")

    monkeypatch.setattr(servicio, "recargar", recargar)
    if fallo:
        with pytest.raises(RuntimeError):
            servicio.cambiar(True)
    else:
        servicio.cambiar(True)
        assert "-m pi5_v4 " in destino.read_text()
        servicio.cambiar(False)
    assert (
        llamadas == ["pi5_v4", "pi5_v3"] and not destino.exists() and anterior.exists()
    )
