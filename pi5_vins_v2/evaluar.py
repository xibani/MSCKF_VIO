"""Evalúa una sola referencia local. No concatenar tramos tras una pérdida."""

from pathlib import Path
import argparse
import numpy as np
from vio.pipeline import leer_poses
from vio.config import cargar_config
from vio.lazo import error_escala, metricas_lazo


def evaluar(ruta, distancia=None, lazo=False):
    t, p, R = leer_poses(ruta)
    if (
        len(t) < 2
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(p).all()
        or not np.isfinite(R).all()
    ):
        raise ValueError("Hacen falta al menos dos poses finitas ordenadas")
    cfg = cargar_config("vio")["prueba"]
    m = metricas_lazo((t - t[0]) / 1e9, p, cfg["paso_min_m"], cfg["recorrido_min_m"])
    print(
        ruta.name,
        len(t),
        "poses. Duración [s]",
        round(m["duracion_s"], 2),
        "recorrido [m]",
        round(m["recorrido_m"], 3),
        "separación máxima [m]",
        round(m["alejamiento_max_m"], 3),
    )
    if distancia is not None:
        if not np.isfinite(distancia) or distancia <= 0:
            raise ValueError("La distancia entre extremos debe ser positiva")
        estimada, error = error_escala(p, distancia)
        print(
            f"Distancia entre extremos {estimada:.3f} m. Error de escala {error:+.2f} %"
        )
        m["escala_pct"] = error
    if lazo:
        print(
            "Cierre [m]",
            round(m["cierre_m"], 3),
            "[%]",
            (
                round(m["cierre_pct"], 2)
                if m["cierre_pct"] is not None
                else "recorrido insuficiente"
            ),
        )
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tramo", type=Path)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument(
        "--recta", type=float, help="Distancia real entre extremos en metros"
    )
    modo.add_argument("--lazo", action="store_true")
    args = parser.parse_args()
    evaluar(args.tramo / "vio_trayectoria.csv", args.recta, args.lazo)
    if (args.tramo / "vio_corregida.csv").exists():
        evaluar(args.tramo / "vio_corregida.csv", args.recta, args.lazo)
