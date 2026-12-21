"""Comparación con CAMPO instalado. Las demás pruebas son independientes."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from pi5_estable import __main__ as estable
from vio.pipeline import leer_poses

from .escenas import oscuridad, secuencia, techo


def ejecutar(app, eventos, ruta):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(123)
    _, _, _, tamano, crear = app.preparar()
    instantaneas = []

    def observar():
        motor = crear()
        imagen = motor.nueva_imagen

        def paso(t, gris):
            r = imagen(t, gris)
            if r is not None:
                f = motor.filas[-1]
                decisiones = tuple(
                    f.get(k)
                    for k in (
                        "imu_ns",
                        "seguidos",
                        "puntos_3d",
                        "keyframe",
                        "marginalizacion",
                        "zupt",
                        "giro_puro",
                        "giro_atenuado",
                        "peso_giro",
                        "zaru_nueva",
                        "zaru_activas",
                        "filtro_zaru",
                        "sigma_v_nueva",
                        "coste",
                    )
                )
                instantaneas.append(
                    (
                        decisiones,
                        motor._evento.copy(),
                        *(r[k].tobytes() for k in ("p_w", "R_w_i", "v_w")),
                    )
                )
            return r

        motor.nueva_imagen = paso
        return motor

    kwargs = {} if app is estable else {"mapa": False, "rapido": True}
    resumen = app.procesar(eventos(), observar, tamano, ruta, **kwargs)
    tramos = {
        p.parent.name: p.read_bytes() for p in ruta.glob("tramo_*/vio_trayectoria.csv")
    }
    with (ruta / "estado.csv").open() as f:
        estados = [(x["imu_ns"], x["segmento"], x["estado"]) for x in csv.DictReader(f)]
    assert instantaneas and tramos
    return (resumen["poses"], resumen["estados"], tramos, estados, instantaneas)


@pytest.mark.parametrize(
    "eventos",
    [lambda: secuencia(False), lambda: secuencia(True), techo, oscuridad],
    ids=["giro", "giro_y_salida", "techo", "perdida"],
)
def test_equivalencia(eventos, tmp_path):
    if not (Path(__file__).resolve().parents[2] / "pi5_campo").is_dir():
        pytest.skip("Comparación opcional con la instalación original de CAMPO")
    from pi5_campo import __main__ as campo

    original = ejecutar(campo, eventos, tmp_path / "campo")
    nueva = ejecutar(estable, eventos, tmp_path / "estable")
    assert original == nueva
    if eventos is oscuridad:
        assert nueva[1]["seguimiento_perdido"] >= 1
    elif eventos is techo:
        assert not nueva[1].get("reinicios")
        _, p, R = leer_poses(tmp_path / "estable/tramo_000/vio_trayectoria.csv")
        assert np.linalg.norm(p[-1] - p[0]) < 0.005
        assert np.linalg.norm(R[-1] - R[0]) < 0.01
        assert np.max(np.abs(R[:, 2, 0])) > 0.99
    else:
        assert any(x[0][9] for x in nueva[-1])
        assert any(x[0][6] for x in nueva[-1])


def test_equivalencia_aplazamiento(tmp_path, monkeypatch):
    """Forzar una única profundidad con residuo elevado tras un giro real simulado."""
    if not (Path(__file__).resolve().parents[2] / "pi5_campo").is_dir():
        pytest.skip("Comparación opcional con CAMPO")
    from pi5_campo import __main__ as campo
    from pi5_v3 import geometria

    def eventos():
        return secuencia(True)

    control = ejecutar(campo, eventos, tmp_path / "control")[-1]
    instante = next(control[i + 1][0][0] for i, x in enumerate(control[:-1]) if x[0][6])
    original = geometria.triangular

    def inyectar(v):
        if v.frames[-1].t_ns != instante:
            return original(v)
        assert not any(p.theta is not None for p in v.puntos.values())
        p = next(p for p in v.puntos.values() if len(p.obs) > 1)
        p.theta = np.array([*p.xy_ancla, 1.0])
        i = list(p.obs)[-1]
        p.obs[i] = p.obs[i] + np.array([0.04, 0.0])
        return {"triangulados": 1, "detras": 0, "sin_paralaje": 0, "cortas": 0}

    monkeypatch.setattr(geometria, "triangular", inyectar)
    ref = ejecutar(campo, eventos, tmp_path / "campo")
    nueva = ejecutar(estable, eventos, tmp_path / "estable")
    assert ref == nueva
    assert any(x[1].get("aplazada") for x in nueva[-1])
