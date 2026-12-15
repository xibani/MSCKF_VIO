"""Leer los tiempos del último estado.csv, incluso con VINS aún activo."""

from pathlib import Path
import argparse
import csv
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("carpeta", type=Path, nargs="?")
    args = parser.parse_args()
    ruta = (
        args.carpeta / "estado.csv"
        if args.carpeta
        else max(
            Path("datos").glob("vins_v4_*/estado.csv"),
            key=lambda x: x.stat().st_mtime,
            default=None,
        )
    )
    if ruta is None or not ruta.is_file():
        parser.error("Indica la carpeta que contiene estado.csv")
    print(ruta)
    with ruta.open() as f:
        filas = [
            r
            for r in csv.DictReader(f)
            if r.get("estado") == "ok" and r.get("quieto") in ("0", "1")
        ]
    if not filas:
        parser.error("Todavía no hay poses válidas con tiempos")
    t = np.array([int(r["imu_ns"]) for r in filas], dtype=np.int64)
    mismo = np.array(
        [a["segmento"] == b["segmento"] for a, b in zip(filas, filas[1:])], dtype=bool
    )
    tramos = np.diff(t)[mismo]
    if len(tramos):
        periodo = np.median(tramos) * 1e-6
        print(f"Periodo mediano entre poses {periodo:.2f} ms")
    for nombre, grupo in [
        ("Todas", filas),
        ("Sin ZUPT de reposo", [r for r in filas if r["quieto"] == "0"]),
    ]:
        if not grupo:
            continue
        print(nombre, len(grupo), "poses. Tiempos en ms")
        for k in ("ms", "edad_ms", "imu_ms", "klt_ms", "estimador_mapa_ms", "visor_ms"):
            x = [float(r[k]) for r in grupo if r[k]]
            if x:
                print(
                    f"{k:20} P50 {np.median(x):7.2f}   P95 {np.percentile(x,95):7.2f}"
                )
        if len(tramos):
            print(
                f"Por encima del periodo mediano: {100*np.mean([float(r['ms'])>periodo for r in grupo]):.1f} %"
            )


if __name__ == "__main__":
    main()
