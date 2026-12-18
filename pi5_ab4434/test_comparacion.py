from copy import deepcopy

import pytest

from pi5_ab4432.comun import publicar
from pi5_ab4433.test_escala import construir

from .comparacion import anterior, evaluar, previas, validar_serie
from .ensayo import ensayo


def caso():
    c = construir(2674267675000)
    c["relojes"] = [(f["sensor_ns"], f["imu_ns"]) for f in c["serie"]]
    for f in c["serie"]:
        f.update(yaw_deg=0.0, giro_puro=0, giro_sombra=0, zaru_nueva=0)
    return c


def test_cuatro_ciclos_y_deltas():
    c = caso()
    vertical = deepcopy(c["serie"])
    for f in vertical:
        if f["t_s"] > 56:
            f["p_m_z"] += 0.03
        del f["dp_pred_m_x"]
    ramas = {"RC2": c["serie"], "ZARU": deepcopy(c["serie"]), "VERTICAL": vertical}
    meta, t = evaluar(c, ramas, "VERTICAL")
    assert len(t["ciclos.csv"]) == 12 and len(t["recorridos.csv"]) == 24
    assert t["ciclos.csv"][10]["delta_cierre_mm"] > 0
    assert all(r["delta_cierre_mm"] == 0 for r in t["ciclos.csv"][4:8])
    assert meta["rumbo_final"]["VERTICAL"] is None
    assert all(r["delta_error_absoluto_mm"] == 0 for r in t["recorridos.csv"][8:])


def test_sin_previos():
    c = caso()
    deltas = previas(c, None, False)
    assert list(deltas) == ["RC2"]
    for f in c["serie"]:
        del f["giro_puro"]
    deltas["SIN_GIRO"] = deepcopy(c["serie"])
    _, t = evaluar(c, deltas, "SIN_GIRO")
    assert not t["reposos_pareados.csv"]
    assert t["recorridos.csv"][-1]["giro_sombra_central"] == 0


@pytest.mark.parametrize("clave", ["imu_ns", "sensor_ns", "estado", "yaw_deg", "t_s"])
def test_validar_relojes_y_finitud(clave):
    c = caso()
    validar_serie(c, c["serie"])
    c["serie"][4][clave] = float("nan")
    with pytest.raises(ValueError):
        validar_serie(c, c["serie"])


def test_no_mezclar_archivos(tmp_path):
    p = tmp_path / "P09_4433.zip"
    publicar(p, {"etapa": "44.3.3", "referencia_sha256": "otra"}, {})
    with pytest.raises(ValueError, match="referencia"):
        anterior(p, caso(), True)


def test_no_sobrescribir_salida(tmp_path):
    p = tmp_path / "previo.zip"
    p.write_bytes(b"guardar")
    with pytest.raises(FileExistsError):
        ensayo(tmp_path, p, True)
    assert p.read_bytes() == b"guardar"


def test_rechazar_parcial(tmp_path):
    (tmp_path / "entrada.ab43").touch()
    (tmp_path / "entrada.ab43.parcial").touch()
    with pytest.raises(ValueError, match="completa"):
        ensayo(tmp_path, tmp_path / "resultado.zip", False)
    assert not (tmp_path / "resultado.zip").exists()


@pytest.mark.parametrize("fallo", [None, "ancla", "optica"])
def test_reposos_en_tiempos_comunes(fallo):
    from pi5_ab4432.test_zaru import fila

    from .comparacion import reposos_pareados

    a = []
    for i in range(31):
        f = fila(i)
        f.update(
            t_s=i / 10,
            ancla_ns=100,
            yaw_deg=(179.95 + 0.01 * i + 180) % 360 - 180,
            dyaw_pred_deg=0.01,
            dyaw_ajuste_deg=0.0,
            wc_vertical_dps=0.1,
            puntos_3d=0,
            factores_visuales=0,
            pistas_opticas=30,
            error_optico_px=0.1,
            yaw_optico_deg=0.001 * i,
            giro_puro=0,
        )
        for k in "xyz":
            f["bg_rad_s_" + k] = f["ba_m_s2_" + k] = 0.0
        a.append(f)
    b = deepcopy(a)
    for i, f in enumerate(b):
        f["yaw_deg"] = 0.002 * i
    if fallo == "ancla":
        b[-1]["ancla_ns"] = 101
    if fallo == "optica":
        for f in b[:10]:
            f["pistas_opticas"] = 0
    (par,) = reposos_pareados({"RC2": a, "VERTICAL": b})
    if fallo:
        assert not par["valido"]
    else:
        assert par["RC2_dis_dps"] == pytest.approx(0.09)
        assert par["VERTICAL_dis_dps"] == pytest.approx(0.01)
