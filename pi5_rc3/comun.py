"""Comprobaciones compartidas por el control histórico y la prueba física."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from pi5_ab4431.__main__ import tabla
from pi5_ab4432.comun import TRAY, filas_csv
from pi5_ab4434.motor import ejecutar

from .motor import Candidata

CAMPOS = (
    "sensor_ns",
    "imu_ns",
    "zupt",
    "giro_puro",
    "giro_atenuado",
    "keyframe",
    "zaru_nueva",
)


def firma(filas):
    h = hashlib.sha256()
    for f in filas:
        h.update((",".join(str(int(f[k])) for k in CAMPOS) + "\n").encode())
    return h.hexdigest()


def huella(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def comprobar_destino(p):
    if p.exists():
        raise FileExistsError(f"Ya existe {p}. Elige otro nombre.")
    if not p.parent.is_dir() or p.suffix.lower() != ".zip":
        raise ValueError("Indica un ZIP nuevo dentro de una carpeta existente")


def archivo(destino, datos, archivos):
    comprobar_destino(destino)
    with TemporaryDirectory(dir=destino.parent) as tmp:
        p = Path(tmp) / "resultado.zip"
        with ZipFile(p, "x", ZIP_DEFLATED) as z:
            z.writestr(
                "informe.json",
                json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False),
            )
            for nombre, src in archivos.items():
                z.write(src, nombre)
        with ZipFile(p) as z:
            if z.testzip() is not None:
                raise ValueError("No se pudo validar el ZIP")
        os.link(p, destino)
    print("Diagnóstico", destino, flush=True)


def reproducir(ruta, out, clase=Candidata):
    entrada = ruta / "entrada.ab43"
    if not entrada.is_file() or (ruta / "entrada.ab43.parcial").exists():
        raise ValueError("Se necesita una grabación AB43 completa")
    filas = []
    res = ejecutar(entrada, out, filas, clase)
    if (
        len(res["arranques"]) != 1
        or not res["poses"]
        or res["estados"].get("reinicios")
    ):
        raise ValueError("Reproducción sin un único tramo válido")
    estados = filas_csv((out / "estado.csv").read_bytes())
    if len(estados) != res["imagenes_sincronizadas"]:
        raise ValueError("Registro incompleto")
    estados = [e for e in estados if e["estado"] != "inicio"]
    if len(estados) != len(filas):
        raise ValueError("Imágenes o estados ausentes")
    for e, f in zip(estados, filas):
        if (
            int(e["sensor_ns"]) != f["sensor_ns"]
            or int(e["imu_ns"]) != f["imu_ns"]
            or int(e["quieto"]) != f["zupt"]
            or e["estado"] not in ("ok", "degradado")
        ):
            raise ValueError("Error de sincronización entre estado y estimador")
        f["estado"] = e["estado"]
    tabla(out / "decisiones.csv", filas)
    return res, filas


def diagnostico(out, res, filas):
    return {
        "trayectoria_sha256": huella(out / TRAY),
        "decisiones_sha256": firma(filas),
        "imagenes": res["imagenes_sincronizadas"],
        "poses": res["poses"],
        "estados": res["estados"],
        "td_ns": res["td_ns"],
        "giros": sum(f["giro_puro"] for f in filas),
        "atenuados": sum(f["giro_atenuado"] for f in filas),
        "bloques_verticales": sum(f["zaru_nueva"] for f in filas),
    }


def exigir(real, ref):
    distintos = [k for k, v in ref.items() if real.get(k) != v]
    if distintos:
        raise ValueError("Discrepancias en " + ", ".join(distintos))
