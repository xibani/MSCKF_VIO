"""Pruebas deterministas del regulador y la cámara sintética."""

from math import log2

import pytest

from pi5_estable.simular_exposicion import asentamiento, simular
from vio.exposicion import Limites, Regulador

L = Limites(100, 3000, 1., 12.)


@pytest.mark.parametrize("ev", [-2, 2, 3])
@pytest.mark.parametrize("retardo", [1, 3, 5, 8])
@pytest.mark.parametrize("gamma", [.45, .55, .8, 1.])
def test_escalon(ev, retardo, gamma):
    filas = list(simular(lambda i: ev if i >= 20 else 0, n=160,
                         retardo=retardo, gamma=gamma))
    dt = asentamiento(filas)
    assert dt is not None
    if abs(ev) == 2 and retardo <= 5:
        assert dt <= 1.5
    assert all(abs(log2(105 / f["y50"])) <= .15 for f in filas[-30:])
    ordenes = [f for f in filas if f["pedido_us"] is not None]
    assert ordenes and ordenes[-1]["i"] < 130
    assert all(b["i"] - a["i"] >= max(4, retardo + 1)
               for a, b in zip(ordenes, ordenes[1:]))
    for f in ordenes:
        assert 100 <= f["pedido_us"] <= 3000
        assert 1 <= f["pedido_g"] <= 12
        assert abs(log2(f["pedido_us"] / f["exp_us"])) <= .505
        assert abs(log2(f["pedido_g"] / f["ganancia"])) <= .505
    assert filas[-1]["estado"] in ("estable", "limite")


def test_rampa_y_ruido():
    f = list(simular(lambda i: -min(2, max(0, (i - 10) / 30)), ruido=1.5))
    assert abs(log2(105 / f[-1]["y50"])) < .15
    assert not any(x["pedido_us"] for x in simular(lambda i: 0, ruido=2))
    assert not any(x["pedido_us"] for x in simular(lambda i: 2 * (i % 2 * 2 - 1)))


def test_limites_y_contraluz():
    f = list(simular(lambda i: -6))
    assert f[-1]["estado"] == "limite" and f[-1]["ganancia"] == 12
    assert f[-1]["y50"] < 60
    reg = Regulador(L)
    for i in range(10):
        assert reg.paso(i * 50_000_000, 900, 2, 30, .30).estado == "contraluz"
    assert L.repartir(300, 12, .4)[0] < 400
    assert L.repartir(100, 1, -.4) == (100, 1)
    assert L.repartir(3000, 12, .4) == (3000, 12)


def test_orden_ignorada_y_confirmacion_parcial():
    f = list(simular(lambda i: -2, ignorar=True))
    assert sum(x["pedido_us"] is not None for x in f) == 1
    assert f[-1]["estado"] == "sin_confirmacion"
    f = list(simular(lambda i: -2, retardo=2, desfase_g=3, inicio=(3000, 2)))
    assert f[1]["pedido_g"] > 2 and f[6]["estado"] == "confirmando"
    assert abs(log2(105 / f[-1]["y50"])) < .15


def test_metadatos_y_reloj():
    f = list(simular(lambda i: 0, ausentes=range(5)))
    assert f[-1]["estado"] == "metadatos_invalidos"
    r = Regulador(L)
    assert r.paso(1, None, 2, 15, 0).estado == "sin_medida"
    assert r.paso(2, 1000, 2, 105, 0).estado == "estable"
    assert r.paso(2, 1000, 2, 105, 0).estado == "reloj_invalido"
    with pytest.raises(ValueError):
        Limites(3001, 3000, 1, 12)