"""Reproducir una variante por orden. Las métricas se calculan al terminar."""

import argparse
import itertools
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from pi5_ab4432.comun import HUELLA, alinear, filas_csv, publicar, resumir
from pi5_ab4432.zaru import PERFIL
from pi5_ab4434.comparacion import APOYOS, anterior, evaluar, validar_serie
from pi5_ab4434.ensayo import leer_referencia, reproducir

from .peso import PERFIL_GIRO


def leer_vertical(ruta, c):
    with ZipFile(ruta) as z:
        j = json.loads(z.read("resumen.json"))
        if (
            j.get("etapa") != "44.3.4"
            or j.get("variante") != "VERTICAL"
            or j.get("perfil") != asdict(PERFIL)
            or j.get("referencia_sha256") != c["sha"]
            or j.get("calibracion_sha256") != HUELLA
            or j.get("inicio_ns") != c["inicio"]
            or j.get("td_ns") != c["res"]["td_ns"]
            or j.get("imagenes") != c["res"]["imagenes_sincronizadas"]
        ):
            raise ValueError(
                f"{ruta} no coincide con la referencia o con el perfil vertical"
            )
        filas = filas_csv(z.read("serie.csv"))
    for f in filas:
        for k, v in list(f.items()):
            if v == "":
                del f[k]
            elif k.endswith("_ns"):
                f[k] = int(v)
            elif k not in ("estado", "filtro_zaru", "marginalizacion"):
                f[k] = float(v)
    validar_serie(c, filas)
    if sum(f["estado"] == "ok" for f in filas) != j["poses"]:
        raise ValueError("Recuento de poses verticales incoherente")
    return filas


def controles(c, carpeta, combinada):
    if carpeta is None:
        return {"RC2": c["serie"]}
    prueba = APOYOS[c["inicio"]][0]
    ramas = {"RC2": anterior(carpeta / f"{prueba}_4433.zip", c, True)}
    if combinada:
        ramas["VERTICAL"] = leer_vertical(carpeta / f"{prueba}_4434.zip", c)
    return ramas


def retencion(filas):
    """El indicador keyframe de i+1 corresponde a la imagen i."""
    for f, g in itertools.pairwise(filas):
        if f["giro_puro"] and (not g["keyframe"] or g["marginalizacion"] == "segundo"):
            raise ValueError("Se descartó una imagen con restricción de giro")


def diagnosticar(ramas, nombre, meta, tablas):
    filas = ramas[nombre]
    retencion(filas)
    direct = "VERTICAL" if "VERTICAL" in ramas else "RC2"
    ref = ramas[direct]
    con_serie = "giro_puro" in ref[0]
    giros = [f for f in filas if f["giro_puro"]]
    meta.update(
        comparacion_con=direct,
        giros=len(giros),
        giros_atenuados=sum(f["giro_atenuado"] for f in giros),
        motivos_peso=dict(Counter(f["motivo_peso"] for f in giros)),
        peso_minimo=min((f["peso_giro"] for f in giros), default=None),
        giros_pendientes=int(filas[-1]["giro_puro"]),
        giros_retenidos=sum(f["giro_puro"] for f in filas[:-1]),
    )
    if con_serie:
        meta["cambios_keyframe"] = sum(
            f["keyframe"] != g["keyframe"] for f, g in zip(filas, ref)
        )
        meta["cambios_giro"] = sum(
            f["giro_puro"] != g["giro_puro"] for f, g in zip(filas, ref)
        )
        meta["cambios_zupt_control"] = sum(
            f["zupt"] != g["zupt"] for f, g in zip(filas, ref)
        )
    for archivo, cols, valor, delta in [
        ("ciclos.csv", ("ciclo",), "cierre_mm", "delta_cierre_control_mm"),
        (
            "recorridos.csv",
            ("ciclo", "sentido"),
            "error_mm",
            "delta_error_abs_control_mm",
        ),
    ]:
        datos = tablas[archivo]
        base = {
            tuple(f[k] for k in cols): abs(f[valor])
            for f in datos
            if f["rama"] == direct
        }
        for f in datos:
            if f["rama"] == nombre:
                f[delta] = abs(f[valor]) - base[tuple(f[k] for k in cols)]
    tramos = [q for q in tablas["recorridos.csv"] if q["rama"] == nombre]
    for q in tramos:
        q["atenuados_central"] = sum(
            f["giro_atenuado"]
            for f in filas
            if f["estado"] == "ok" and q["t05_rc2_s"] <= f["t_s"] <= q["t95_rc2_s"]
        )
        q["atenuados_inicio_100ms"] = sum(
            f["giro_atenuado"] for f in filas if abs(f["t_s"] - q["t05_rc2_s"]) <= 0.1
        )
    eventos = []
    for i, f in enumerate(filas):
        if not (f["giro_puro"] or (con_serie and ref[i]["giro_puro"])):
            continue
        q = min(tramos, key=lambda tr: abs(f["t_s"] - tr["t05_rc2_s"]))
        e = {
            k: f.get(k)
            for k in (
                "imu_ns",
                "t_s",
                "estado",
                "giro_puro",
                "giro_atenuado",
                "peso_giro",
                "sigma_base_m_s",
                "sigma_giro_m_s",
                "motivo_peso",
                "rapidez_m_s",
                "anterior_proyectada_m_s",
                "aceleracion_proyectada_m_s2",
                "paralaje_por_imagen_px",
                "apoyo_visual",
                "apoyo_dinamico",
            )
        }
        e.update(
            ciclo_cercano=q["ciclo"],
            sentido_cercano=q["sentido"],
            ms_desde_05_rc2=1000 * (f["t_s"] - q["t05_rc2_s"]),
            retenida=filas[i + 1]["keyframe"] if i + 1 < len(filas) else None,
        )
        if con_serie:
            e.update(
                giro_control=ref[i]["giro_puro"],
                retenida_control=ref[i + 1]["keyframe"] if i + 1 < len(ref) else None,
            )
        eventos.append(e)
    tablas["giros.csv"] = eventos
    rp = [p for p in tablas["reposos_pareados.csv"] if p["valido"]]
    if rp:
        meta["reposos_mejoran_control"] = sum(
            p[nombre + "_dis_dps"] < p[direct + "_dis_dps"] for p in rp
        )


def ensayo(ruta, destino, combinada, previos=None):
    if destino.exists():
        raise FileExistsError(f"Ya existe {destino}. Usa otro nombre.")
    if destino.suffix.lower() != ".zip" or not destino.parent.is_dir():
        raise ValueError("Indica un ZIP nuevo dentro de una carpeta existente")
    if combinada:
        from pi5_ab4437.combinada import Combinada as clase

        nombre = "COMBINADA"
    else:
        from .adaptativo import Adaptativo as clase

        nombre = "ADAPTATIVO"
    c = leer_referencia(ruta)
    ramas = controles(c, previos, combinada)
    print(APOYOS[c["inicio"]][0], nombre, "· una reproducción offline", flush=True)
    filas, res, sha = reproducir(ruta, clase, c)
    ramas[nombre] = filas
    reposos = resumir(filas)
    meta, tablas = evaluar(c, ramas, nombre)
    pares = alinear(c["serie"], filas)
    meta.update(
        etapa="44.3.7" if combinada else "44.3.6",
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
        perfil_giro=asdict(PERFIL_GIRO),
        reposos=reposos,
    )
    diagnosticar(ramas, nombre, meta, tablas)
    if combinada:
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
            "Bloques ZARU aceptados",
            meta["bloques_aceptados"],
            "· factores usados",
            usados,
        )
    print(
        "Giros atenuados",
        meta["giros_atenuados"],
        "de",
        meta["giros"],
        "· retenidos",
        meta["giros_retenidos"],
    )
    print(
        "Poses comunes",
        len(pares),
        "de",
        len(c["serie"]),
        "· cambios ZUPT frente a RC2",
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
            "Reposos con menor discrepancia frente a",
            meta["comparacion_con"],
            meta["reposos_mejoran_control"],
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


def cli(combinada):
    p = argparse.ArgumentParser(
        description="44.3.7 · ZARU vertical y giro adaptativo"
        if combinada
        else "44.3.6 · Giro adaptativo"
    )
    p.add_argument(
        "sesion",
        type=Path,
        help="Carpeta P07, P08 o P09 con entrada.ab43 y la referencia",
    )
    p.add_argument(
        "--previos",
        type=Path,
        help="Carpeta con ZIP 4433 y, para la combinada, 4434 (opcional)",
    )
    p.add_argument("--salida", type=Path, required=True, help="ZIP nuevo")
    a = p.parse_args()
    try:
        ensayo(a.sesion, a.salida, combinada, a.previos)
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        p.exit(1, f"Sin comparación válida. {exc}\n")
