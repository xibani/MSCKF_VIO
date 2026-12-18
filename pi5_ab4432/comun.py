"""Entradas, controles y resultados de las dos etapas. Una grabación por invocación."""

import csv
import hashlib
import io
import itertools
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

# Fijar antes de importar NumPy para reproducir la configuración de V5.
for clave in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[clave] = "1"

import numpy as np
from pi5_ab4431.__main__ import HUELLA, comprobar_sesion, referencia, tabla
from pi5_ab4431.resumen import pendiente, resumir

from .motor import ejecutar
from .zaru import PERFIL

TRAY = "tramo_000/vio_trayectoria.csv"


def filas_csv(datos):
    return list(csv.DictReader(io.StringIO(datos.decode("utf-8-sig"))))


def leer_control(leer):
    """El tiempo cero pertenece a la primera imagen, incluso si es degradada."""
    res = json.loads(leer("resumen.json"))
    if res["estados"].get("reinicios") or len(res["arranques"]) != 1:
        raise ValueError("Se necesita un tramo sin reinicios")
    estados = filas_csv(leer("estado.csv"))
    raw = leer(TRAY)
    poses = filas_csv(raw)
    ok = [e for e in estados if e["estado"] == "ok"]
    if len(ok) != len(poses) or len(ok) != res["poses"] or not ok:
        raise ValueError("Recuento de poses incoherente")
    inicio = int(estados[0]["sensor_ns"])
    serie = []
    for e, p in zip(ok, poses):
        t = int(e["sensor_ns"])
        if int(p["#t_ns"]) != int(e["imu_ns"]) or t + res["td_ns"] != int(e["imu_ns"]):
            raise ValueError("Tiempo de pose incompatible con el estado")
        serie.append(
            dict(
                sensor_ns=t,
                imu_ns=int(e["imu_ns"]),
                t_s=(t - inicio) * 1e-9,
                estado="ok",
                yaw_deg=float(np.degrees(np.arctan2(float(p["r10"]), float(p["r00"])))),
                zupt=int(e["quieto"]),
                seguidos=int(e["seguidos"]),
                puntos_3d=int(e["puntos_ventana"]),
                **{"p_m_" + k: float(p["p_" + k]) for k in "xyz"},
            )
        )
    if any(b["sensor_ns"] <= a["sensor_ns"] for a, b in itertools.pairwise(serie)):
        raise ValueError("Reloj no monótono")
    return {
        "inicio": inicio,
        "serie": serie,
        "res": res,
        "sha": hashlib.sha256(raw).hexdigest(),
        "huecos": filas_csv(leer("huecos.csv")),
    }


def alinear(ref, filas):
    otros = {f["sensor_ns"]: f for f in filas if f["estado"] == "ok"}
    mismos = [(f, otros[f["sensor_ns"]]) for f in ref if f["sensor_ns"] in otros]
    if not mismos or any(a["imu_ns"] != b["imu_ns"] for a, b in mismos):
        raise ValueError("No hay alineación de los relojes de ambas ramas")
    return mismos


def rumbo(ref, filas):
    # La zona de reposo se elige con RC2 y nunca se amplía con los resultados B.
    fin = ref[-1]["t_s"]
    ini = fin
    for f in reversed(ref):
        if not f["zupt"] or ini - f["t_s"] > 0.15 or fin - f["t_s"] > 30:
            break
        ini = f["t_s"]
    if fin - ini < 2:
        return None
    tramo = [r for r in ref if r["t_s"] >= ini]
    pares = alinear(tramo, filas)
    if len(pares) < 0.95 * len(tramo):
        return None
    a, b = zip(*pares)
    t = [r["t_s"] for r in a]

    def tasa(s):
        return pendiente(
            t, np.degrees(np.unwrap(np.radians([r["yaw_deg"] for r in s])))
        )

    return {
        "desde_s": t[0],
        "hasta_s": t[-1],
        "n": len(a),
        "base_dps": tasa(a),
        "zaru_dps": tasa(b),
        "cambio_absoluto_dps": abs(tasa(b)) - abs(tasa(a)),
        "sin_zupt_b": sum(not r["zupt"] for r in b),
    }


def publicar(destino, datos, tablas):
    """Generar, verificar y publicar en el mismo sistema de archivos sin reemplazar."""
    if destino.suffix.lower() != ".zip" or not destino.parent.is_dir():
        raise ValueError("Indica un ZIP nuevo dentro de una carpeta existente")
    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}. Usa otro nombre.")
    with TemporaryDirectory(dir=destino.parent) as tmp:
        raiz = Path(tmp)
        archivo = raiz / "resultado.zip"
        with ZipFile(archivo, "x", ZIP_DEFLATED) as z:
            z.writestr(
                "resumen.json",
                json.dumps(datos, ensure_ascii=False, indent=2, allow_nan=False),
            )
            for nombre, filas in tablas.items():
                if filas:
                    tabla(raiz / nombre, filas)
                    z.write(raiz / nombre, nombre)
        with ZipFile(archivo) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP dañado")
        os.link(archivo, destino)
    print("Diagnóstico", destino, flush=True)


def reproducir_rama(ruta, temporal, zaru):
    ref, base = referencia(ruta)
    control = leer_control(lambda n: (ref / n).read_bytes())
    print("Referencia", ref, flush=True)
    filas = []
    res = ejecutar(ruta / "entrada.ab43", temporal, filas, zaru)
    if (
        res["estados"].get("reinicios")
        or len(res["arranques"]) != 1
        or not res["poses"]
    ):
        raise ValueError(f"Rama no comparable. Estados {res['estados']}")
    if not zaru:
        comprobar_sesion(ref, base, temporal, res, filas)
    else:

        def estados(d):
            return filas_csv((d / "estado.csv").read_bytes())

        a, b = estados(ref), estados(temporal)
        if res["imagenes_sincronizadas"] != base["imagenes_sincronizadas"] or [
            (x["sensor_ns"], x["imu_ns"]) for x in a
        ] != [(x["sensor_ns"], x["imu_ns"]) for x in b]:
            raise ValueError("La variante no reprodujo la misma secuencia")
        por_t = {
            int(r["imu_ns"]): r["estado"]
            for r in b
            if r["estado"] in {"ok", "degradado"}
        }
        if len(por_t) != len(filas):
            raise ValueError("Faltan resultados de la variante")
        for f in filas:
            f["t_s"] = (f["sensor_ns"] - control["inicio"]) * 1e-9
            f["estado"] = por_t[f["imu_ns"]]
    periodos = resumir(filas)
    meta = {
        "sesion": ruta.name,
        "referencia_sha256": control["sha"],
        "inicio_ns": control["inicio"],
        "calibracion_sha256": HUELLA,
        "imagenes": res["imagenes_sincronizadas"],
        "trayectoria_sha256": hashlib.sha256(
            (temporal / TRAY).read_bytes()
        ).hexdigest(),
        "poses": res["poses"],
        "estados": res["estados"],
        "td_ns": res["td_ns"],
        "reposos": periodos,
    }
    return control, filas, meta


def ejecutar_zaru(ruta, destino):
    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}. Usa otro nombre.")
    with TemporaryDirectory() as tmp:
        control, filas, res = reproducir_rama(ruta, Path(tmp) / "zaru", True)
    base = control["serie"]
    pares = alinear(base, filas)
    cambios = [
        np.linalg.norm([b["p_m_" + k] - a["p_m_" + k] for k in "xyz"]) * 1000
        for a, b in pares
    ]
    # Un factor decidido en la última imagen queda pendiente, nunca se cuenta como usado.
    usados = sum(
        a["zaru_nueva"] and b.get("zaru_activas", 0) > 0
        for a, b in itertools.pairwise(filas)
    )
    res.update(
        etapa="44.3.2",
        variante="ZARU",
        perfil=asdict(PERFIL),
        decisiones=dict(Counter(f["filtro_zaru"] for f in filas)),
        factores_usados=usados,
        poses_comunes=len(pares),
        poses_base=len(base),
        max_diferencia_pos_mm=max(cambios),
        cambios_zupt=sum(a["zupt"] != b["zupt"] for a, b in pares),
        rumbo_pareado=rumbo(base, filas),
    )
    print("Factores ZARU utilizados", usados, "| poses comunes", len(pares))
    if not usados:
        print("Sin activaciones efectivas. No se puede atribuir una mejora a ZARU.")
    r = res["rumbo_pareado"]
    if r:
        print(
            f"Reposo final {r['desde_s']:.2f}–{r['hasta_s']:.2f} s | RC2 {r['base_dps']:+.6f} °/s | ZARU {r['zaru_dps']:+.6f} °/s"
        )
    publicar(
        destino,
        res,
        {
            "serie.csv": filas,
            "reposos.csv": res["reposos"],
            "huecos.csv": control["huecos"],
        },
    )
    return res
