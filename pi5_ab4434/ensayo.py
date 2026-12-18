"""Una única reproducción manual por invocación. Ningún acceso en vivo."""

import argparse
import hashlib
import itertools
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from pi5_ab4432.comun import (
    HUELLA,
    TRAY,
    alinear,
    filas_csv,
    leer_control,
    publicar,
    referencia,
    resumir,
)
from pi5_ab4432.zaru import PERFIL

from .comparacion import APOYOS, evaluar, previas, validar_serie
from .motor import ejecutar


def leer_referencia(ruta):
    ref, _ = referencia(ruta)
    c = leer_control(lambda n: (ref / n).read_bytes())
    if c["inicio"] not in APOYOS:
        raise ValueError("Se requiere la grabación original P07, P08 o P09")
    c["relojes"] = [
        (int(f["sensor_ns"]), int(f["imu_ns"]))
        for f in filas_csv((ref / "estado.csv").read_bytes())
    ]
    return c


def reproducir(ruta, clase, c):
    filas = []
    with TemporaryDirectory() as tmp:
        salida = Path(tmp) / "variante"
        res = ejecutar(ruta / "entrada.ab43", salida, filas, clase)
        if (
            len(res["arranques"]) != 1
            or res["estados"].get("reinicios")
            or not res["poses"]
            or res["imagenes_sincronizadas"] != len(c["relojes"])
            or res["td_ns"] != c["res"]["td_ns"]
        ):
            raise ValueError(
                f"Secuencia interrumpida o con reinicios. {res['estados']}"
            )
        estados = filas_csv((salida / "estado.csv").read_bytes())
        sha = hashlib.sha256((salida / TRAY).read_bytes()).hexdigest()
    if len(estados) != len(filas):
        raise ValueError("Faltan estados")
    for f, e in zip(filas, estados):
        if (
            f["imu_ns"] != int(e["imu_ns"])
            or f["sensor_ns"] != int(e["sensor_ns"])
            or f["zupt"] != int(e["quieto"])
        ):
            raise ValueError("Desalineación entre diagnóstico y trayectoria")
        f.update(estado=e["estado"], t_s=(f["sensor_ns"] - c["inicio"]) * 1e-9)
    validar_serie(c, filas)
    if sum(f["estado"] == "ok" for f in filas) != res["poses"]:
        raise ValueError("Recuento de poses incoherente")
    return filas, res, sha


def ensayo(ruta, destino, vertical, previos=None):
    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}. Usa otro nombre.")
    if destino.suffix.lower() != ".zip" or not destino.parent.is_dir():
        raise ValueError("Indica un ZIP nuevo dentro de una carpeta existente")
    if vertical:
        from .vertical import Vertical as clase

        nombre = "VERTICAL"
    else:
        from pi5_ab4435.giro import SinGiro as clase

        nombre = "SIN_GIRO"
    c = leer_referencia(ruta)
    ramas = previas(c, previos, vertical)
    print(APOYOS[c["inicio"]][0], nombre, "· una reproducción offline", flush=True)
    filas, res, sha = reproducir(ruta, clase, c)
    ramas[nombre] = filas
    reposos = resumir(filas)
    meta, tablas = evaluar(c, ramas, nombre)
    pares = alinear(c["serie"], filas)
    meta.update(
        etapa="44.3.4" if vertical else "44.3.5",
        variante=nombre,
        sesion=ruta.name,
        referencia_sha256=c["sha"],
        trayectoria_sha256=sha,
        calibracion_sha256=HUELLA,
        inicio_ns=c["inicio"],
        td_ns=res["td_ns"],
        con_previos=previos is not None,
        imagenes=len(filas),
        poses=res["poses"],
        estados=res["estados"],
        poses_base=len(c["serie"]),
        poses_comunes=len(pares),
        cambios_zupt=sum(a["zupt"] != b["zupt"] for a, b in pares),
        zupt=sum(f["zupt"] for f in filas),
        giro_puro=sum(f["giro_puro"] for f in filas),
        reposos=reposos,
    )
    if vertical:
        usados = sum(
            f["zaru_nueva"] and g.get("zaru_activas", 0) > 0
            for f, g in itertools.pairwise(filas)
        )
        meta.update(
            perfil=asdict(PERFIL),
            decisiones=dict(Counter(f["filtro_zaru"] for f in filas)),
            factores_usados=usados,
            bloques_aceptados=sum(f["zaru_nueva"] for f in filas),
        )
        print(
            "Bloques aceptados", meta["bloques_aceptados"], "· factores usados", usados
        )
        if not usados:
            print("Sin factores efectivos. No se puede evaluar ZARU en esta sesión.")
    else:
        meta["giro_sombra"] = sum(f["giro_sombra"] for f in filas)
        print(
            "Giros detectados sin corregir",
            meta["giro_sombra"],
            "· aplicados",
            meta["giro_puro"],
        )
        if previos is not None:
            base = ramas["RC2"]
            meta["giros_rc2"] = sum(int(f["giro_puro"]) for f in base)
            tablas["giros.csv"] = [
                dict(
                    t_s=f["t_s"],
                    imu_ns=f["imu_ns"],
                    aplicado_rc2=int(a["giro_puro"]),
                    detectado_sin_corregir=f["giro_sombra"],
                    zupt=f["zupt"],
                    **{k: v for k, v in f.items() if k.startswith("sombra_")},
                )
                for a, f in zip(base, filas)
                if a["giro_puro"] or f["giro_sombra"]
            ]
    print(
        "Poses comunes",
        len(pares),
        "de",
        len(c["serie"]),
        "· cambios ZUPT",
        meta["cambios_zupt"],
    )
    for rama, m in meta["resultados"].items():
        par = meta["rumbo_final"][rama]
        adicional = f" · rumbo {par['variante_dps']:+.6f} °/s" if par else ""
        print(
            f"{rama} · cierre medio {m['media_mm']:.2f} mm · error absoluto medio {m['error_absoluto_medio_mm']:.2f} mm"
            + adicional
        )
    if meta["reposos_comunes"]:
        print(
            "Reposos con menor discrepancia óptica",
            meta["reposos_mejoran"],
            "de",
            meta["reposos_comunes"],
        )
    publicar(
        destino,
        meta,
        {
            **tablas,
            "serie.csv": filas,
            "reposos.csv": reposos,
            "huecos.csv": c["huecos"],
        },
    )
    return meta


def cli(vertical):
    p = argparse.ArgumentParser(
        description="44.3.4 · ZARU vertical"
        if vertical
        else "44.3.5 · Sin restricción de giro puro"
    )
    p.add_argument(
        "sesion",
        type=Path,
        help="Carpeta P07, P08 o P09 con entrada.ab43 y la referencia",
    )
    p.add_argument(
        "--previos",
        type=Path,
        help="Carpeta de ZIP 4433 y, para la vertical, 4432 (opcional)",
    )
    p.add_argument("--salida", type=Path, required=True, help="ZIP nuevo")
    a = p.parse_args()
    try:
        ensayo(a.sesion, a.salida, vertical, a.previos)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        p.exit(1, f"Sin comparación válida. {exc}\n")
