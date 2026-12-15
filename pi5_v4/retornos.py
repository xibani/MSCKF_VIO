"""Diagnóstico pasivo de idas y vueltas A-B-A en los CSV del visor."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def leer(ruta):
    """Descartar una fila aún no terminada por el proceso de captura."""
    with ruta.open() as f:
        lineas = [
            s for s in f if s.endswith("\n") and not s.startswith("#") and s.strip()
        ]
    if not lineas:
        raise ValueError("Aún no hay poses completas")
    filas = list(csv.reader(lineas))
    t = np.array([int(f[0]) for f in filas], dtype=np.int64)
    x = np.asarray([f[1:] for f in filas], dtype=float)
    if x.shape != (len(t), 12) or not np.isfinite(x).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Revisa el formato y los tiempos de vio_trayectoria.csv")
    return (t - t[0]) * 1e-9, x[:, :3], Rotation.from_matrix(x[:, 3:].reshape(-1, 3, 3))


def apoyos(t, p, R):
    """Detectar mesetas estimadas. Exigir estabilidad angular y de posición.

    Ventanas de un segundo, tolerancias de 6 mm y 0,7 grados respecto
    a su centro. No cubrir cortes de más de 250 ms con interpolación.
    """
    if len(t) < 3:
        return []
    ok = np.zeros(len(t), bool)
    for k in range(len(t)):
        i, j = np.searchsorted(t, [t[k] - 0.51, t[k] + 0.51])
        if j - i < 5 or t[j - 1] - t[i] < 0.85 or np.max(np.diff(t[i:j])) > 0.25:
            continue
        if np.max(np.linalg.norm(p[i:j] - p[k], axis=1)) > 0.006:
            continue
        if (R[k].inv() * R[i:j]).magnitude().max() > np.deg2rad(0.7):
            continue
        ok[k] = True
    limites = np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2)
    return [
        (t[i], t[j - 1], np.median(p[i:j], axis=0), R[i:j].mean())
        for i, j in limites
        if t[j - 1] - t[i] >= 0.45
    ]


def ciclos(mesas, referencia):
    """Clasificar por distancia al primer apoyo. Ignorar paradas intermedias.

    Esperar A, B y A en ese orden. Un nuevo tramo siempre vuelve a empezar.
    """
    if not mesas:
        return []
    origen = mesas[0]
    a, b = origen, None
    res = []
    for actual in mesas[1:]:
        d = np.linalg.norm(actual[2] - origen[2])
        if 0.75 * referencia <= d <= 1.25 * referencia:
            b = actual
        elif d <= 0.25 * referencia:
            if b is not None:
                delta = actual[2] - a[2]
                res.append(
                    dict(
                        fin_s=actual[1],
                        ida_cm=100 * np.linalg.norm(b[2] - a[2]),
                        vuelta_cm=100 * np.linalg.norm(actual[2] - b[2]),
                        dx_mm=delta[0] * 1000,
                        dy_mm=delta[1] * 1000,
                        dz_mm=delta[2] * 1000,
                        cierre_mm=1000 * np.linalg.norm(delta),
                        acumulado_mm=d * 1000,
                        giro_grados=np.degrees((a[3].inv() * actual[3]).magnitude()),
                    )
                )
            a, b = actual, None
    return res


def analizar(ruta, distancia):
    t, p, R = leer(ruta)
    print(f"\n{ruta}   {len(t)} poses   {t[-1]:.1f} s")
    print(f"Primera a última pose del CSV: {1000*np.linalg.norm(p[-1]-p[0]):.1f} mm")
    mesas = apoyos(t, p, R)
    filas = ciclos(mesas, distancia)
    print(len(mesas), "reposos estimados,", len(filas), "ciclos completos")
    if filas:
        print(
            "  s fin  ida cm vuelta cm   dX mm   dY mm   dZ mm  ciclo mm  acum mm  giro grados"
        )
        for r in filas:
            print(
                "{fin_s:7.1f} {ida_cm:7.2f} {vuelta_cm:9.2f} {dx_mm:+7.1f} {dy_mm:+7.1f} {dz_mm:+7.1f} {cierre_mm:9.1f} {acumulado_mm:8.1f} {giro_grados:12.2f}".format(
                    **r
                )
            )
    else:
        print("Para detectar A-B-A, deja al menos 4 s de reposo sobre cada marca.")
    return filas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ruta", nargs="?", type=Path, help="Sesión, tramo o CSV")
    parser.add_argument("--metros", type=float, default=0.60)
    parser.add_argument(
        "--ultimos", type=int, default=5, help="Últimos tramos de la sesión"
    )
    args = parser.parse_args()
    if not np.isfinite(args.metros) or args.metros <= 0 or args.ultimos < 1:
        parser.error("Referencia o número de tramos inválido")
    ruta = args.ruta
    if ruta is None:
        csvs = list(Path("datos").glob("vins_*/tramo_*/vio_trayectoria.csv"))
        if not csvs:
            parser.error("Indica la carpeta de la sesión")
        ruta = max(csvs, key=lambda x: x.stat().st_mtime_ns).parent.parent
    if (ruta / "vio_trayectoria.csv").is_file():
        ruta = ruta / "vio_trayectoria.csv"
    archivos = (
        [ruta]
        if ruta.is_file()
        else sorted(
            ruta.glob("tramo_*/vio_trayectoria.csv"),
            key=lambda x: int(x.parent.name.split("_")[-1]),
        )[-args.ultimos :]
    )
    if not archivos:
        parser.error("No hay tramos en esa carpeta")
    for archivo in archivos:
        try:
            analizar(archivo, args.metros)
        except ValueError as exc:
            print(archivo, exc)


if __name__ == "__main__":
    main()
