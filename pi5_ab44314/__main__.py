"""44.3.14 · Ensayo offline de convergencia antes de decidir sobre RC3."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pi5_ab4431.__main__ import tabla
from pi5_ab4432.comun import TRAY, filas_csv
from pi5_ab44310.__main__ import P10
from pi5_ab44311.__main__ import APOYOS, posiciones
from pi5_rc3.comun import (
    archivo,
    comprobar_destino,
    diagnostico,
    exigir,
    firma,
    huella,
    reproducir,
)
from pi5_rc3.validar import registro

from .iteraciones import Cuatro


def medir(filas, apoyos):
    p = posiciones(filas)
    ok = np.array([f["estado"] == "ok" for f in filas])
    t = np.array([int(f["imu_ns"]) for f in filas], dtype=np.int64)
    if not ok.any() or not (np.diff(t) > 0).all():
        raise ValueError("Secuencia de poses incompleta")
    if any(not (0 <= i < j <= len(filas)) for i, j in apoyos):
        raise ValueError("Apoyos fuera de rango")
    if not all(ok[i:j].all() for i, j in apoyos):
        return {"comparables": False}
    med = np.array([np.median(p[i:j], axis=0) for i, j in apoyos])
    pasos = np.linalg.norm(np.diff(med[:, :2], axis=0)[[1, 2, 4, 5]], axis=1)
    cierres = np.linalg.norm(med[[3, 6]] - med[[1, 4]], axis=1)
    giros = np.linalg.norm(med[[1, 4]] - med[[0, 3]], axis=1)
    ini = np.median(p[ok & (t <= t[ok][0] + 3000000000)], axis=0)
    fin = np.median(p[ok & (t >= t[ok][-1] - 3000000000)], axis=0)
    quietos = [sum(int(x["zupt"]) for x in filas[i:j]) for i, j in apoyos]
    return {
        "comparables": quietos == [j - i for i, j in apoyos],
        "zupt": quietos,
        "tramos_mm": pasos.tolist(),
        "mae_mm": float(np.abs(pasos - 600).mean()),
        "giros_mm": giros.tolist(),
        "cierres_mm": cierres.tolist(),
        "global_mm": float(np.linalg.norm(fin - ini)),
    }


def resumen(filas, ref):
    if len(filas) != len(ref) or any(
        int(f[k]) != int(x[k])
        for f, x in zip(filas, ref)
        for k in ("imu_ns", "sensor_ns")
    ):
        raise ValueError("Desalineación temporal")
    if any(
        f.get("iter_4") != f["iteraciones"] or f.get("coste_4") != f["coste"]
        for f in filas[1:]
    ):
        raise ValueError("Falta un ajuste o se propagó una rama incorrecta")
    z = filas[1:]
    return {
        "ventanas": len(z),
        "con_pasos_extra": sum(f["pasos_extra"] > 0 for f in z),
        "motivo_2": dict(Counter(f["motivo_2"] for f in z)),
        "motivo_4": dict(Counter(f["motivo_4"] for f in z)),
        "p95_local_mm": float(np.percentile([f["delta_local_mm"] for f in z], 95)),
        "max_local_mm": max(f["delta_local_mm"] for f in z),
    }


def analizar(ruta, destino):
    comprobar_destino(destino)
    _, vivo = registro(ruta)
    ref = filas_csv((ruta / "decisiones.csv").read_bytes())
    exigir(
        {
            "trayectoria_sha256": huella(ruta / TRAY),
            "decisiones_sha256": firma(ref),
            "imagenes": vivo["imagenes_sincronizadas"],
            "poses": vivo["poses"],
            "estados": vivo["estados"],
            "td_ns": vivo["td_ns"],
        },
        P10,
    )
    base = json.loads(Path(__file__).with_name("base.json").read_text())
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "cuatro"
        res, filas = reproducir(ruta, out, Cuatro)
        info = diagnostico(out, res, filas)
        exigir(info, {k: P10[k] for k in ("td_ns", "imagenes")})
        lm = resumen(filas, ref)
        actual = medir(filas, APOYOS)
        datos = {
            "etapa": "44.3.14",
            "base_44311": base,
            "cuatro": info,
            "medidas": actual,
            "comparacion_local": lm,
        }
        tabla(
            out / "iteraciones.csv",
            [
                {
                    k: f[k]
                    for k in (
                        "imagen",
                        "imu_ns",
                        "iter_2",
                        "iter_4",
                        "motivo_2",
                        "motivo_4",
                        "coste_2",
                        "coste_4",
                        "delta_local_mm",
                        "pasos_extra",
                    )
                }
                for f in filas[1:]
            ],
        )
        archivo(
            destino,
            datos,
            {
                k: out / k
                for k in (
                    "iteraciones.csv",
                    "estado.csv",
                    "decisiones.csv",
                    "huecos.csv",
                    TRAY,
                )
            },
        )
        print(
            "Ventanas con pasos adicionales",
            lm["con_pasos_extra"],
            "de",
            lm["ventanas"],
        )
        print("Referencia 44.3.11", base["medidas"])
        print("Ensayo cuatro", actual)
        return datos


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", required=True, type=Path)
    a = p.parse_args()
    try:
        analizar(a.sesion, a.salida)
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        p.exit(1, f"Sin comparación validada. {exc}\n")
