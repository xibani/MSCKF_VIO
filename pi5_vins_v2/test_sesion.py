"""Pruebas reproducibles sin cámara ni bus I²C."""

import csv
import numpy as np
import pytest
from vio.config import cargar_config
from vio.pipeline import leer_poses, PipelineVio
from apps.pi_vio import eventos_grabacion
from herramientas.comparar_trayectoria import alinear
from tests.test_vins_estimador import grabacion_corta, K
from .sesion import sincronizar, procesar, Vigilancia


def m(t):
    return "imu", t, np.full(3, t), np.full(3, 2 * t)


def foto(t):
    return "imagen", t, np.zeros((2, 3), np.uint8)


@pytest.mark.parametrize("td", [-2, 0, 2])
@pytest.mark.parametrize("adelanto", [True, False])
def test_interpolar(td, adelanto):
    eventos = (
        [m(0)]
        + ([m(10), foto(5)] if adelanto else [foto(5), m(10)])
        + [foto(12), m(20)]
    )
    pares = list(sincronizar(eventos, td, (3, 2)))
    assert len(pares) == 2
    for tipo, t, (tramo, _) in pares:
        assert tipo == "par"
        k, w, a = tramo[-1]
        assert k == t + td
        np.testing.assert_allclose(w, k)
        np.testing.assert_allclose(a, 2 * k)
    assert sum(k == 10 for _, _, (tramo, _) in pares for k, *_ in tramo) == 1


def test_hueco():
    eventos = [m(1), foto(2), m(100), foto(100)]
    assert [e[0] for e in sincronizar(eventos, 0, (3, 2), 20)] == [
        "omitir",
        "corte",
        "par",
    ]


def test_extremos():
    eventos = [foto(1), m(2), foto(3)]
    assert [e[2] for e in sincronizar(eventos, 0, (3, 2))] == [
        "sin_imu_previa",
        "sin_imu_posterior",
    ]


@pytest.mark.parametrize(
    "eventos",
    [
        [m(2), m(2)],
        [foto(2), foto(1)],
        [("imagen", 3, None)],
        [("imu", 2, [0, np.nan, 0], [1, 2, 3])],
    ],
)
def test_datos_invalidos(eventos):
    with pytest.raises(ValueError):
        list(sincronizar(eventos, 0, (3, 2)))


def test_vigilancia():
    v = Vigilancia()
    r = dict(
        p_w=np.zeros(3),
        v_w=np.zeros(3),
        R_w_i=np.eye(3),
        frontend={"seguidos": 0},
        msckf={},
    )
    assert [v.evaluar(r) for _ in range(5)] == ["degradado"] * 4 + [
        "seguimiento_perdido"
    ]
    r["frontend"]["seguidos"] = 30
    assert v.evaluar(r) == "ok"
    r["R_w_i"][0, 0] = -1
    assert v.evaluar(r) == "rotacion_invalida"
    r["p_w"][0] = np.inf
    assert v.evaluar(r) == "no_finito"


def test_secuencia(grabacion_corta, tmp_path):
    carpeta, s = grabacion_corta
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = dict(tipo="vins", inicializacion_vins="reposo")

    def crear():
        return PipelineVio(K, np.zeros(5), s["R_c_i"], s["t_c_i"], 0, cfg)

    d = tmp_path / "prueba"
    info = procesar(eventos_grabacion(carpeta, 0), crear, (640, 480), d)
    assert info["poses"] > 60 and not info["estados"].get("reinicios")
    t, p, R = leer_poses(d / "tramo_000/vio_trayectoria.csv")
    verdad, _ = alinear(t, p, R, *leer_poses(carpeta / "verdad.csv"))
    rmse = np.sqrt(np.mean(np.sum((p - verdad) ** 2, axis=1)))
    print("RMSE [m]", rmse, info)
    assert rmse < 0.1
    with (d / "estado.csv").open() as f:
        assert (
            max(int(row["grises"]) for row in csv.DictReader(f))
            <= cfg["vins"]["ventana"]["tamano"] + 1
        )


def test_cola():
    from .__main__ import desacoplar, seleccionar

    def origen():
        for j in range(6):
            yield m(j)
            yield foto(j)

    salida = list(seleccionar(desacoplar(origen()), 2))
    assert [t for tipo, t, *_ in salida if tipo == "imagen"] == [0, 2, 4]
    assert sum(e[0] == "imu" for e in salida) == 6


def test_error_captura():
    from .__main__ import desacoplar

    def fuente():
        yield m(0)
        raise OSError("I2C")

    with pytest.raises(OSError, match="I2C"):
        list(desacoplar(fuente()))


def test_reinicio_real(grabacion_corta, tmp_path):
    carpeta, s = grabacion_corta
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = dict(tipo="vins", inicializacion_vins="reposo")

    def crear():
        return PipelineVio(K, np.zeros(5), s["R_c_i"], s["t_c_i"], 0, cfg)

    def dos_tramos():
        for salto in (0, 4_000_000_000):
            for tipo, t, *datos in eventos_grabacion(carpeta, 0):
                if t > 2_850_000_000:
                    break
                yield tipo, t + salto, *datos

    d = tmp_path / "doble"
    info = procesar(dos_tramos(), crear, (640, 480), d)
    assert info["estados"]["reinicios"] == 1
    assert len(list(d.glob("tramo_*/vio_trayectoria.csv"))) == 2
    assert len(info["arranques"]) == 2
    assert all(0 < a["espera_ms"] <= 5.01 for a in info["arranques"])
