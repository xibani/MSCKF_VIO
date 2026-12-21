"""Protección de triangulación de CAMPO."""

from types import SimpleNamespace

import numpy as np
import pytest

from pi5_estable.triangulacion import revisar
from vins.ventana import PuntoVentana
from vio.estado import estado_inicial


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
