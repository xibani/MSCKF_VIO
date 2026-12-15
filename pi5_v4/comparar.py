"""Compara el visor V3 y V4 con la misma captura sintética, sin sensores ni red."""

import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from importlib import import_module
from time import perf_counter
import cv2
import numpy as np
from apps.pi_vio import eventos_grabacion
from herramientas.grabar_simulacion import guardar_grabacion_sintetica
from herramientas.comparar_trayectoria import alinear
from vio.config import cargar_config
from vio.modelo_camara import cargar_intrinsecos
from vio.pipeline import PipelineVio, leer_poses


def ejecutar(modulo, entrada, out, K, dist, tamano, ext, cada):
    """Incluir dibujo, JPEG y mapas. Sustituir solo el transporte UDP."""
    app = import_module(modulo + ".__main__")
    base = import_module(modulo + ".enlace").Enlace

    class Local(base):
        def __init__(self):
            self.cfg = cfg["vio"]["vista"]
            self.contadores = {}
            self.vivo = False
            self.video = True
            self.pose = self.imagen = None
            self.emitidos = self.fotos = self.fallos = 0
            self.ultimo = None

        def enviar(self, *args):
            return True

        def nueva_prueba(self):
            return False

    cfg = {
        k: cargar_config(k)
        for k in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = dict(tipo="vins", inicializacion_vins="reposo")
    cfg["frontend"]["deteccion"]["max_puntos"] = 80
    cfg["vins"]["ventana"]["iteraciones_max"] = 2
    R = np.array(ext["R_i_c"]).T
    td = int(ext["t_d_ns"])

    clase = app.PipelineV4 if modulo == "pi5_v4" else PipelineVio

    def crear():
        return clase(K, dist, R, -R @ np.asarray(ext["p_i_c_m"]), td, cfg)

    cv2.setRNGSeed(42)
    f = app.seleccionar(eventos_grabacion(entrada, max(0, td) + 50_000_000), cada)
    ini = perf_counter()
    resumen = app.procesar(f, crear, tamano, out, enlace=Local())
    total = perf_counter() - ini
    t, p, Ri = leer_poses(out / "tramo_000" / "vio_trayectoria.csv")
    v, _ = alinear(t, p, Ri, *leer_poses(entrada / "verdad.csv"))
    rmse = float(np.sqrt(np.mean(np.sum((p - v) ** 2, axis=1))))
    with (out / "estado.csv").open() as archivo:
        ms = [
            float(row["ms"])
            for row in csv.DictReader(archivo)
            if row["estado"] == "ok" and int(row["imu_ns"]) >= 3_000_000_000
        ]
    if not ms or resumen["estados"].get("reinicios"):
        raise ValueError("Sin movimiento evaluable o hubo reinicios")
    return (t, p, Ri), dict(
        poses=len(t),
        p50_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        total_s=total,
        rmse_mm=rmse * 1000,
        imagenes=resumen["visor"]["imagenes_enviadas"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeticiones", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--cada", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    from .nativo import cargar

    cargar()
    cv2.setNumThreads(1)
    K, dist, tamano = cargar_intrinsecos()
    ext = cargar_config("camara_imu")
    cfg = cargar_config("simulador")["vio"]
    cfg["trayectoria"]["duracion_s"] = 10.0
    resultados = {m: [] for m in ("pi5_v3", "pi5_v4")}
    ref = None
    with TemporaryDirectory() as tmp:
        entrada = Path(tmp) / "entrada"
        entrada.mkdir()
        guardar_grabacion_sintetica(
            entrada,
            cfg,
            K,
            tamano,
            ext,
            np.random.default_rng(cfg["semilla"]),
            dist=dist,
        )
        for i in range(args.repeticiones):
            for m in list(resultados)[:: 1 if i % 2 == 0 else -1]:
                poses, res = ejecutar(
                    m, entrada, Path(tmp) / f"{m}_{i}", K, dist, tamano, ext, args.cada
                )
                resultados[m].append(res)
                if ref is None:
                    ref = poses
                if not np.array_equal(ref[0], poses[0]):
                    raise ValueError(
                        "Las versiones emiten poses en instantes distintos"
                    )
                res["max_delta_mm"] = float(
                    np.linalg.norm(poses[1] - ref[1], axis=1).max() * 1000
                )
                res["max_delta_R"] = float(np.abs(poses[2] - ref[2]).max())
    resumen = {
        m: {k: float(np.median([r[k] for r in rr])) for k in rr[0]}
        for m, rr in resultados.items()
    }
    for m, rr in resultados.items():
        for k in ("max_delta_mm", "max_delta_R"):
            resumen[m][k] = max(r[k] for r in rr)
    print(json.dumps(resumen, indent=2))
    if resumen["pi5_v4"]["max_delta_mm"] > 1 or resumen["pi5_v4"]["max_delta_R"] > 1e-3:
        raise SystemExit("Revisar diferencia de trayectorias antes de desplegar")


if __name__ == "__main__":
    main()
