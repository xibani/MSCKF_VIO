"""Etapa 44.3.1. Diagnóstico offline de una sesión AB43 de V5 o cero437."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

# Mismos límites de paralelismo que al lanzar V5.
for clave in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[clave] = "1"

import cv2
import numpy as np
from pi5_v3.sesion import procesar
from pi5_v5 import __main__ as app
from pi5_v5.archivo import reproducir
from pi5_v5.validar import comprobar

from .observador import Observado
from .resumen import resumir

HUELLA = "acf04b3928f1a49102837ee1de211660ca75513cec43fedd45a5662be2bf68ef"


def json_de(p):
    return json.loads(p.read_text(encoding="utf-8"))


def referencia(ruta):
    if (
        not (ruta / "entrada.ab43").is_file()
        or (ruta / "entrada.ab43.parcial").exists()
    ):
        raise ValueError("Falta entrada.ab43 completa en " + str(ruta))
    ref = ruta / ("cero437_" + HUELLA[:10])
    if not ref.is_dir():
        if (ruta / "base_logs").is_dir() or not (ruta / "ejecucion.json").is_file():
            raise ValueError("Falta la referencia cero437 o una sesión V5 completa")
        ref = ruta
    j = json_de(ref / "resumen.json")
    if j["estados"].get("reinicios", 0) or len(j["arranques"]) != 1 or not j["poses"]:
        raise ValueError("Se requiere una sola trayectoria con arranque válido")
    if ref == ruta:
        f = json_de(ref / "ejecucion.json")
        o = f["opciones"]
        if (
            f.get("fin") != "normal"
            or f.get("error")
            or f.get("archivo_parcial")
            or f["calibracion_sha256"] != HUELLA
            or not o["guardar"]
            or not o["ligero"]
            or o["inicio"] != "reposo"
            or o["limite"] != j["imagenes_sincronizadas"]
            or f["contadores"]["perdidas"]
        ):
            raise ValueError(
                "La referencia no es una captura completa V5 RC2 ligera en reposo"
            )
    return ref, j


def reproducir_v5(entrada, salida, filas):
    # Reutilizar la sesión de RC2 sin mapa, control UDP, servicios ni sensores.
    cv2.setNumThreads(1)
    cfg = {
        n: app.cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = {"tipo": "vins", "inicializacion_vins": "reposo"}
    cfg["frontend"]["deteccion"]["max_puntos"] = 80
    cfg["vins"]["ventana"]["iteraciones_max"] = 2
    K, dist, tamano = app.cargar_intrinsecos()
    ext = app.cargar_config("camara_imu")
    R = np.array(ext["R_i_c"], float).T
    t = -R @ np.array(ext["p_i_c_m"], float)
    td = int(ext["t_d_ns"])
    yaml = Path(app.__file__).with_name("imu_piloto.yaml")
    if hashlib.sha256(yaml.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != HUELLA:
        raise ValueError("La calibración piloto no coincide con la referencia")
    calib = app.cargar_calibracion_imu(ruta=yaml)
    app.cargar()

    def crear():
        return Observado(K, dist, R, t, td, cfg, calib, filas=filas)

    with closing(reproducir(entrada)) as eventos:
        return procesar(
            eventos,
            crear,
            tamano,
            salida,
            rapido=True,
            mapa=False,
            vivo=False,
            enlace=None,
        )


def comprobar_sesion(ref, original, salida, control, filas):
    for k in ("imagenes_sincronizadas", "poses", "estados", "td_ns"):
        if control[k] != original[k]:
            raise ValueError(f"No coincide {k} con la referencia")
    if comprobar(ref, salida) != 1:
        raise ValueError("La grabación no tiene exactamente un tramo")

    def estados(ruta):
        with (ruta / "estado.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    a, b = estados(ref), estados(salida)
    columnas = [
        "sensor_ns",
        "imu_ns",
        "segmento",
        "estado",
        "seguidos",
        "puntos_ventana",
        "iteraciones",
        "quieto",
    ]
    if len(a) != len(b) or any(x[k] != y[k] for x, y in zip(a, b) for k in columnas):
        raise ValueError("Discrepancia en estados o decisiones ZUPT")
    # El estado inicial puede ser degradado. Conservarlo, aunque no genere pose CSV.
    por_t = {int(r["imu_ns"]): r for r in b if r["estado"] in {"ok", "degradado"}}
    if not filas or len(filas) != len(por_t):
        raise ValueError("Faltan datos de la ventana")
    inicio = int(b[0]["sensor_ns"])
    for r in filas:
        original = por_t[r["imu_ns"]]
        r["estado"] = original["estado"]
        r["t_s"] = (r["sensor_ns"] - inicio) * 1e-9
        if r["zupt"] != int(original["quieto"]):
            raise ValueError("El indicador ZUPT no coincide con V5")


def tabla(ruta, filas):
    columnas = list(dict.fromkeys(k for r in filas for k in r)) or [
        "modo",
        "desde_s",
        "hasta_s",
        "n",
    ]
    with ruta.open("x", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def analizar(ruta, destino):
    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}. Indica otro ZIP con --salida.")
    if destino.suffix.lower() != ".zip" or not destino.parent.is_dir():
        raise ValueError("Usa una salida .zip en una carpeta existente")
    ref, original = referencia(ruta)
    print("Referencia", ref, flush=True)
    with TemporaryDirectory(dir=destino.parent) as temp:
        raiz = Path(temp)
        salida = raiz / "control"
        filas = []
        control = reproducir_v5(ruta / "entrada.ab43", salida, filas)
        comprobar_sesion(ref, original, salida, control, filas)
        periodos = resumir(filas)
        resumen = {
            "etapa": "44.3.1",
            "sesion": ruta.name,
            "referencia": ref.name,
            "calibracion_sha256": HUELLA,
            "trayectoria_identica": True,
            "trayectoria_sha256": hashlib.sha256(
                (ref / "tramo_000/vio_trayectoria.csv").read_bytes()
            ).hexdigest(),
            "imagenes": control["imagenes_sincronizadas"],
            "poses": control["poses"],
            "td_ns": control["td_ns"],
            "estados": control["estados"],
            "zupt": sum(r["zupt"] for r in filas),
            "giro_puro": sum(r["giro_puro"] for r in filas),
            "reposos": periodos,
        }
        tabla(raiz / "serie.csv", filas)
        tabla(raiz / "reposos.csv", periodos)
        (raiz / "resumen.json").write_text(
            json.dumps(resumen, indent=2, allow_nan=False), encoding="utf-8"
        )
        tmp = raiz / "resultado.zip"
        with ZipFile(tmp, "x", ZIP_DEFLATED) as z:
            for n in ("resumen.json", "serie.csv", "reposos.csv"):
                z.write(raiz / n, n)
            z.write(ref / "huecos.csv", "huecos.csv")
        with ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("No se pudo verificar el ZIP")
        # Publicar solo tras comparar la trayectoria. Nunca sustituir un ZIP anterior.
        with tmp.open("rb") as src, destino.open("xb") as dst:
            try:
                shutil.copyfileobj(src, dst)
                dst.flush()
            except BaseException:
                destino.unlink(missing_ok=True)
                raise
    print("Trayectoria idéntica y estados verificados.", control["poses"], "poses")
    for s in periodos:
        opt = s.get("pendiente_optica_dps")
        print(
            f"{s['modo']} {s['desde_s']:.2f}–{s['hasta_s']:.2f} s | VINS {s['pendiente_vins_dps']:+.5f} °/s | óptica",
            "sin cobertura" if opt is None else f"{opt:+.5f} °/s",
        )
        print(
            f"  Predicción {s['pendiente_pred_dps']:+.5f} °/s | ajuste {s['pendiente_ajuste_dps']:+.5f} °/s | contraste {s['n_opticas']}/{s['n']}"
        )
    if not periodos:
        print("Sin reposos continuos de 2 s. Se conserva la serie por imagen.")
    print("Diagnóstico", destino)
    return resumen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "sesion", type=Path, help="Carpeta que contiene entrada.ab43 y la referencia"
    )
    p.add_argument("--salida", type=Path, help="ZIP nuevo, opcional")
    a = p.parse_args()
    destino = a.salida or a.sesion.with_name(
        "diagnostico_4431_" + a.sesion.name + ".zip"
    )
    try:
        analizar(a.sesion, destino)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Diagnóstico detenido. {exc}\n")


if __name__ == "__main__":
    main()
