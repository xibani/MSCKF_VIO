from types import SimpleNamespace

import numpy as np
import pytest

from pi5_ab4431.observador import vector

from .adaptativo import ajustar_giro
from .peso import ponderar


def par(v=0.3, v0=0.2, dv=0.1):
    return [
        {"imu_ns": 0, **vector("v_m_s", [v0, 0, 0])},
        {
            "imu_ns": 100000000,
            "dt_s": 0.1,
            "max_dt_s": 0.005,
            "comunes": 50,
            "paralaje_px": 3.0,
            "separacion_frames": 1,
            "giro_puro": 1,
            "zupt": 0,
            "sigma_v_nueva": 0.15,
            **vector("v_m_s", [v, 0, 0]),
            **vector("dv_pred_m_s", [dv, 0, 0]),
        },
    ]


@pytest.mark.parametrize("rapidez", [0.0, 0.04, 0.075, 0.15, 0.3, 0.45, 0.6, 1.5])
def test_sigma_equivale_al_peso(rapidez):
    a, f = par(rapidez)
    r = ponderar(f, a, 0.15)
    assert r["peso_giro"] == pytest.approx(
        max(0.1, 1 / (1 + max(0.0, rapidez / 0.15 - 0.5) ** 2))
    )
    assert (0.15 / r["sigma_giro_m_s"]) ** 2 == pytest.approx(r["peso_giro"])


@pytest.mark.parametrize(
    "k,v",
    [
        ("comunes", 14),
        ("max_dt_s", 0.015),
        ("imu_ns", 999),
        ("dt_s", 0.2),
        ("paralaje_px", None),
        ("paralaje_px", np.nan),
        ("paralaje_px", 0.2),
        ("separacion_frames", 0),
        ("separacion_frames", 10),
    ],
)
def test_no_atenuar_sin_soporte(k, v):
    a, f = par()
    f[k] = v
    r = ponderar(f, a, 0.15)
    assert r["peso_giro"] == 1 and r["sigma_giro_m_s"] == 0.15


def test_sin_historial():
    _, f = par()
    assert ponderar(f, None, 0.15)["peso_giro"] == 1


def test_no_usar_velocidad_aislada():
    a, f = par(0.3, -0.25, -0.1)
    assert ponderar(f, a, 0.15)["peso_giro"] == 1
    a["v_m_s_x"] = 0.2
    assert ponderar(f, a, 0.15)["peso_giro"] < 1
    a["v_m_s_x"] = 0
    f["dv_pred_m_s_x"] = 0.12
    assert ponderar(f, a, 0.15)["peso_giro"] < 1


def test_invarianza_y_ausencia_de_futuro():
    a, f = par(0.18, 0.1, 0.04)
    r = ponderar(f, a, 0.15)
    for fila in (a, f):
        for k in ("v_m_s", "dv_pred_m_s"):
            if k + "_x" in fila:
                fila[k + "_y"], fila[k + "_x"] = -fila[k + "_x"], 0.0
    f.update(t05_rc2_s=42.0, p_m_y=100.0, sentido="ida", distancia_cm=90)
    assert ponderar(f, a, 0.15) == r


@pytest.mark.parametrize("sigma", [0, -1, np.nan, np.inf])
def test_sigma_invalida(sigma):
    a, f = par()
    with pytest.raises(ValueError):
        ponderar(f, a, sigma)


def test_dato_inercial_no_finito():
    a, f = par(dv=np.nan)
    with pytest.raises(ValueError):
        ponderar(f, a, 0.15)


def test_zupt_intacta():
    a, f = par()
    f.update(zupt=1, giro_puro=0, sigma_v_nueva=0.01)
    ajustar_giro(None, [a, f], 0.15)
    assert f["sigma_v_nueva"] == 0.01 and not f["giro_atenuado"]


def test_una_sola_entrada_en_la_ventana():
    a, f = par()
    v = SimpleNamespace(
        zupt={1: 0.01, 5: 0.15}, frames=[SimpleNamespace(id=5, t_ns=f["imu_ns"])]
    )
    filtro = SimpleNamespace(
        ventana=v, corregir_reposo=lambda sigma: v.zupt.update({5: sigma})
    )
    ajustar_giro(filtro, [a, f], 0.15)
    assert v.zupt == {1: 0.01, 5: f["sigma_giro_m_s"]}
    assert f["sigma_v_nueva"] > 0.15 and f["giro_atenuado"]
    with pytest.raises(ValueError):
        ajustar_giro(filtro, [a, f], 0.15)
