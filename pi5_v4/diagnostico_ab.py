"""Inspección de apoyos y retornos. Solo lee registros ya escritos por VINS."""

import argparse
import csv
from io import StringIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from .retornos import leer, apoyos


def descomponer(a, b, c):
    """Ejes horizontales de la ida estimada. El signo lateral positivo apunta a la izquierda."""
    ida = b - a
    norma = np.linalg.norm(ida[:2])
    if norma < 1e-6:
        raise ValueError("Ida sin componente horizontal")
    u = ida[:2] / norma
    delta = (c - a) * 1000
    return np.array([u @ delta[:2], u[0] * delta[1] - u[1] * delta[0], delta[2]])


def examinar(mesas, referencia):
    """Replicar los umbrales de retornos.py, mostrando también lo descartado."""
    if not mesas:
        return [], []
    origen = mesas[0][2]
    tabla, vueltas = [], []
    a, b = 0, None
    for i, (ini, fin, p, R) in enumerate(mesas):
        d = np.linalg.norm(p - origen)
        if d <= referencia * 0.25:
            etiqueta = "A"
            if b is not None:
                try:
                    e = descomponer(mesas[a][2], mesas[b][2], p)
                except ValueError:
                    e = np.full(3, np.nan)
                giro = (mesas[a][3].inv() * R).as_euler("ZYX", degrees=True)
                vueltas.append(
                    [a, b, i, *e, np.linalg.norm(p - mesas[a][2]) * 1000, *giro]
                )
            a, b = i, None
        elif 0.75 * referencia <= d <= 1.25 * referencia:
            etiqueta = "B"
            b = i
        else:
            etiqueta = "?"
        tabla.append([i, etiqueta, ini, fin, d * 100, *((p - origen) * 100)])
    return tabla, vueltas


def filas(path):
    # La última línea puede estar incompleta si la sesión sigue activa.
    with path.open() as f:
        yield from csv.DictReader(s for s in f if s.endswith("\n"))


def analizar(ruta, referencia):
    t, p, R = leer(ruta)
    tabla, vueltas = examinar(apoyos(t, p, R), referencia)
    n = int(ruta.parent.name.split("_")[-1])
    texto = [f"Tramo {n:03} | {len(t)} poses | duración {t[-1]:.2f} s"]
    if len(t) > 1:
        dt = np.diff(t)
        texto.append(
            f"Intervalo máximo entre poses {dt.max()*1000:.1f} ms. Saltos > 1,5 veces la mediana: {int((dt>1.5*np.median(dt)).sum())}"
        )
    texto.append(
        f"Distancia máxima a la primera pose {100*np.linalg.norm(p-p[0],axis=1).max():.1f} cm"
    )
    texto.append("N  tipo  desde s  hasta s  dist A cm    X cm    Y cm    Z cm")
    for row in tabla:
        texto.append(
            "{:2d} {:>4} {:8.2f} {:8.2f} {:10.2f} {:+7.2f} {:+7.2f} {:+7.2f}".format(
                *row
            )
        )
    if vueltas:
        texto.append(
            " A  B  A   long mm   lat mm    Z mm cierre mm   yaw deg pitch deg roll deg"
        )
        for row in vueltas:
            texto.append(
                "{:2d} {:2d} {:2d} {:+9.1f} {:+8.1f} {:+7.1f} {:9.1f} {:+9.2f} {:+9.2f} {:+8.2f}".format(
                    *row
                )
            )
    else:
        texto.append(
            "Sin A-B-A reconocido. Revisa las distancias y las etiquetas. No se fuerza el cierre."
        )
    return "\n".join(texto)


def exportar(sesion, numeros, ref, destino):
    # Cada tramo tiene un origen propio. Filtrar el registro global por segmento
    # y los intervalos reales de IMU por la marca corregida del segmento.
    logs = []
    rangos = {}
    with ZipFile(destino, "x", compression=ZIP_DEFLATED) as z:
        for i in numeros:
            nombre = f"tramo_{i:03d}/vio_trayectoria.csv"
            archivo = sesion / nombre
            if not archivo.is_file():
                logs.append(f"No se encontró {nombre}")
                continue
            try:
                logs.append(analizar(archivo, ref))
            except ValueError as exc:
                logs.append(f"{nombre}: {exc}")
            z.write(archivo, nombre)
        if (sesion / "estado.csv").is_file():
            buf = StringIO()
            w = None
            for r in filas(sesion / "estado.csv"):
                if int(r["segmento"]) not in numeros:
                    continue
                if w is None:
                    w = csv.DictWriter(buf, fieldnames=list(r))
                    w.writeheader()
                w.writerow(r)
                t = int(r["imu_ns"])
                rangos.setdefault(r["segmento"], [t, t])[1] = t
            z.writestr("estado.csv", buf.getvalue())
        if (sesion / "huecos.csv").is_file():
            buf = StringIO()
            w = csv.DictWriter(
                buf, fieldnames=["t_previo_ns", "t_actual_ns", "intervalo_ms"]
            )
            w.writeheader()
            for r in filas(sesion / "huecos.csv"):
                if any(
                    int(r["t_actual_ns"]) >= a and int(r["t_previo_ns"]) <= b
                    for a, b in rangos.values()
                ):
                    w.writerow(r)
            z.writestr("huecos.csv", buf.getvalue())
        informe = "\n\n".join(logs)
        z.writestr("diagnostico.txt", informe)
    return informe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sesion", type=Path)
    parser.add_argument("tramos", nargs="+", type=int)
    parser.add_argument("--metros", type=float, default=0.6)
    parser.add_argument("--salida", type=Path, default=Path("diagnostico_ab.zip"))
    args = parser.parse_args()
    if not args.sesion.is_dir() or not 0 < args.metros < np.inf:
        parser.error("Comprueba la sesión y la separación")
    if args.salida.exists():
        parser.error("El ZIP existe. Usa --salida otro.zip")
    print(exportar(args.sesion, sorted(set(args.tramos)), args.metros, args.salida))
    print("Generado", args.salida)
