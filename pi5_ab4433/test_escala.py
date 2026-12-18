"""Trayectorias inventadas con verdad conocida, sin sensores ni servicios."""

import json
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
import pytest
from pi5_ab4432.comun import HUELLA, publicar

from .__main__ import analizar, leer_variante
from .escala import APOYOS, centros, comparar, descomponer, serie


def construir(inicio):
    _, ventanas = APOYOS[inicio]
    tt = np.arange(1200) * 0.1
    # El desplazamiento no coincide con ningún eje. Posiciones en metros.
    t = np.array(ventanas) + 1.0
    avance = np.interp(tt, t, np.arange(9) % 2 * 0.60)
    datos = []
    for j, u in enumerate(tt):
        f = {
            "estado": "ok",
            "sensor_ns": inicio + j * 100000000,
            "imu_ns": inicio + j * 100000000 + 11,
            "t_s": u,
            "p_m_x": 0.6 * avance[j],
            "p_m_y": 0.8 * avance[j],
            "p_m_z": 0.0,
            "zupt": 0,
            "seguidos": 45,
            "puntos_3d": 32,
            "dt_s": 0.1,
        }
        for k in "xyz":
            v = f["p_m_" + k] - datos[-1]["p_m_" + k] if j else 0
            f["dp_pred_m_" + k] = 0.9 * v
            f["dp_ajuste_m_" + k] = 0.1 * v
        datos.append(f)
    return {
        "inicio": inicio,
        "serie": datos,
        "huecos": [],
        "sha": "aaa",
        "res": {"td_ns": 11, "imagenes_sincronizadas": 1200},
    }


@pytest.mark.parametrize("origen", list(APOYOS))
def test_ventanas_y_proyeccion(origen):
    c = construir(origen)
    tt = np.array(APOYOS[origen][1]) + 1.0
    # Crear mesetas de 2,2 s centradas en los apoyos.
    for i, f in enumerate(c["serie"]):
        x = np.interp(
            f["t_s"],
            np.column_stack((tt - 1.1, tt + 1.1)).ravel(),
            np.repeat(np.arange(9) % 2 * 0.6, 2),
        )
        f["p_m_x"], f["p_m_y"] = 0.6 * x, 0.8 * x
        for k in "xyz":
            v = f["p_m_" + k] - c["serie"][i - 1]["p_m_" + k] if i else 0
            f["dp_pred_m_" + k] = 0.9 * v
            f["dp_ajuste_m_" + k] = 0.1 * v
    meta, cc, rr = comparar(c, {"RC2": c["serie"]})
    assert len(cc) == 4 and len(rr) == 8
    for r in rr:
        assert r["distancia_cm"] == pytest.approx(60)
        assert r["pred_acum_mm"] == pytest.approx(540)
        assert r["ajuste_acum_mm"] == pytest.approx(60)
    assert meta["resultados"]["RC2"]["peor_mm"] == pytest.approx(0)


def test_tiempos_fijos_y_cierre_3d():
    c = construir(2674267675000)
    b = deepcopy(c["serie"])
    for f in b:
        if f["t_s"] > 56:
            f["p_m_z"] += 0.04
        f.pop("dp_pred_m_x")
    _, cc, rr = comparar(c, {"RC2": c["serie"], "ZARU": b})
    assert len(cc) == 8 and len(rr) == 16
    assert cc[6]["cierre_mm"] >= 40 and cc[6]["delta_cierre_mm"] > 0
    assert cc[6]["vuelta_cm"] == cc[2]["vuelta_cm"]
    assert rr[4]["t05_rc2_s"] == rr[12]["t05_rc2_s"]


def test_rechazar_otra_sesion():
    with pytest.raises(ValueError, match="P07"):
        comparar({"inicio": 1}, {})


def test_apoyo_vacio():
    with pytest.raises(ValueError, match="apoyo"):
        centros(np.arange(10), np.zeros((10, 3)), [0])


def test_rechazo_timestamp_invertido():
    c = construir(766611270000)
    with pytest.raises(ValueError):
        serie(c["serie"][::-1])


def test_no_sumar_a_traves_de_un_hueco():
    c = construir(766611270000)
    c["serie"][210]["estado"] = "degradado"
    filas, t, p = serie(c["serie"])
    r = descomponer(filas, t, p, 15, 26, np.array([1.0, 0.0]))
    assert r["descomposicion"] == "discontinua"


def test_rechazar_suma_incorrecta():
    c = construir(766611270000)
    c["serie"][230]["dp_ajuste_m_x"] += 0.01
    with pytest.raises(ValueError, match="reconstruyen"):
        comparar(c, {"RC2": c["serie"]})


def test_rechazar_zip_ajeno(tmp_path):
    p = tmp_path / "otro.zip"
    publicar(
        p, {"etapa": "44.3.2", "variante": "ZARU", "referencia_sha256": "otra"}, {}
    )
    with pytest.raises(ValueError, match="referencia"):
        leer_variante(p, construir(766611270000))


def test_diagnostico_zip_sin_ab43(tmp_path):
    c = construir(2674267675000)
    resumen = {
        "estados": {"ok": 1200},
        "poses": 1200,
        "arranques": [{}],
        "td_ns": 11,
        "imagenes_sincronizadas": 1200,
    }
    p = tmp_path / "original.zip"
    with ZipFile(p, "x") as z:
        z.writestr("resumen.json", json.dumps(resumen))
        z.writestr(
            "ejecucion.json",
            json.dumps({"fin": "normal", "calibracion_sha256": HUELLA}),
        )
        z.writestr(
            "estado.csv",
            "sensor_ns,imu_ns,estado,quieto,seguidos,puntos_ventana\n"
            + "".join(
                f"{r['sensor_ns']},{r['imu_ns']},ok,0,50,45\n" for r in c["serie"]
            ),
        )
        z.writestr(
            "tramo_000/vio_trayectoria.csv",
            "#t_ns,p_x,p_y,p_z,r00,r10\n"
            + "".join(
                f"{r['imu_ns']},{r['p_m_x']},{r['p_m_y']},0,1,0\n" for r in c["serie"]
            ),
        )
        z.writestr("huecos.csv", "t_previo_ns,t_actual_ns,intervalo_ms\n")
    salida = tmp_path / "resultado.zip"
    res = analizar(p, salida, solo_csv=True)
    assert not res["trayectoria_verificada"]
    with ZipFile(salida) as z:
        assert len(z.read("recorridos.csv").splitlines()) == 9
        assert "entrada.ab43" not in z.namelist()
