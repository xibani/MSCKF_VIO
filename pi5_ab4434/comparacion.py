"""Emparejar las series por reloj y medir con los apoyos históricos de RC2."""

import json
from zipfile import ZipFile

import numpy as np

from pi5_ab4431.resumen import pendiente, resumir
from pi5_ab4432.comun import HUELLA, filas_csv, rumbo
from pi5_ab4433.escala import APOYOS, comparar


def validar_serie(control, filas):
    seq = control["relojes"]
    if len(filas) != len(seq) or len(seq) != control["res"]["imagenes_sincronizadas"]:
        raise ValueError("Número de imágenes distinto al de RC2")
    for f, (s, t) in zip(filas, seq):
        if (f["sensor_ns"], f["imu_ns"]) != (s, t) or t - s != control["res"]["td_ns"]:
            raise ValueError("Secuencia temporal incompatible con RC2")
        if f["estado"] not in ("degradado", "ok") or f["zupt"] not in (0, 1):
            raise ValueError("Estado incompatible")
        if not np.isclose(f["t_s"], (s - control["inicio"]) * 1e-9, atol=1e-8, rtol=0):
            raise ValueError("Origen de tiempo incorrecto")
        if not np.isfinite(
            [f[k] for k in ("yaw_deg", "p_m_x", "p_m_y", "p_m_z")]
        ).all():
            raise ValueError("Pose no finita")


def anterior(ruta, c, rc2):
    with ZipFile(ruta) as z:
        j = json.loads(z.read("resumen.json"))
        if (
            j["etapa"] != ("44.3.3" if rc2 else "44.3.2")
            or j["referencia_sha256"] != c["sha"]
            or j["inicio_ns"] != c["inicio"]
            or j["calibracion_sha256"] != HUELLA
            or j["td_ns"] != c["res"]["td_ns"]
            or j["imagenes"] != c["res"]["imagenes_sincronizadas"]
        ):
            raise ValueError(f"{ruta} no coincide con la referencia")
        if rc2:
            if (
                j.get("trayectoria_verificada") is not True
                or j["trayectoria_sha256"] != c["sha"]
            ):
                raise ValueError("Falta la verificación de RC2 en el ZIP")
        elif j["variante"] != "ZARU":
            raise ValueError("Se requiere ZARU de tres ejes")
        filas = filas_csv(z.read("serie.csv"))
    for f in filas:
        for k, v in list(f.items()):
            if not v:
                del f[k]
            elif k.endswith("_ns"):
                f[k] = int(v)
            elif k not in ("estado", "filtro_zaru", "marginalizacion"):
                f[k] = float(v)
    validar_serie(c, filas)
    if sum(f["estado"] == "ok" for f in filas) != j["poses"]:
        raise ValueError("Recuento de poses incoherente")
    if rc2:
        ok = [f for f in filas if f["estado"] == "ok"]
        if len(ok) != len(c["serie"]):
            raise ValueError("Faltan poses RC2")
        for a, b in zip(ok, c["serie"]):
            if (
                a["sensor_ns"] != b["sensor_ns"]
                or a["zupt"] != b["zupt"]
                or any(abs(a["p_m_" + k] - b["p_m_" + k]) > 1e-8 for k in "xyz")
            ):
                raise ValueError("La serie de control difiere de la referencia")
    return filas


def previas(control, carpeta, vertical):
    if carpeta is None:
        return {"RC2": control["serie"]}
    prueba = APOYOS[control["inicio"]][0]
    ramas = {"RC2": anterior(carpeta / f"{prueba}_4433.zip", control, True)}
    if vertical:
        ramas["ZARU"] = anterior(carpeta / f"{prueba}_4432.zip", control, False)
    return ramas


def reposos_pareados(ramas):
    """Solo ventanas RC2 completas. Exigir la misma ancla y tiempos ópticos válidos."""
    base = ramas["RC2"]
    if "giro_puro" not in base[0]:
        return []
    filas = []
    for p in resumir(base):
        if p["modo"] != "reposo":
            continue
        ii = [i for i, f in enumerate(base) if p["desde_s"] <= f["t_s"] <= p["hasta_s"]]
        ancla = base[ii[0]]["ancla_ns"]
        r = {
            "desde_s": p["desde_s"],
            "hasta_s": p["hasta_s"],
            "n": len(ii),
            "valido": 0,
        }
        filas.append(r)
        if any(
            not serie[i]["zupt"] or serie[i].get("ancla_ns") != ancla
            for serie in ramas.values()
            for i in ii
        ):
            r["motivo"] = "reposo_o_ancla_distintos"
            continue
        validos = [
            i
            for i in ii
            if all(
                s[i].get("pistas_opticas", 0) >= 15
                and s[i].get("error_optico_px", np.inf) <= 1
                and "yaw_optico_deg" in s[i]
                for s in ramas.values()
            )
        ]
        tt = [base[i]["t_s"] for i in validos]
        r["n_opticas"] = len(tt)
        if len(tt) < 0.8 * len(ii) or np.ptp(tt) < 0.8 * (p["hasta_s"] - p["desde_s"]):
            r["motivo"] = "cobertura_insuficiente"
            continue
        r["valido"] = 1
        for nombre, s in ramas.items():
            for suf, k in (("vins", "yaw_deg"), ("opt", "yaw_optico_deg")):
                y = np.degrees(np.unwrap(np.radians([s[i][k] for i in validos])))
                r[nombre + "_" + suf + "_dps"] = pendiente(tt, y)
            r[nombre + "_dis_dps"] = abs(
                r[nombre + "_vins_dps"] - r[nombre + "_opt_dps"]
            )
    return filas


def evaluar(control, ramas, nombre):
    meta, cc, rr = comparar(control, ramas)
    base = control["serie"]
    for r in rr:
        if r["rama"] == nombre and nombre == "SIN_GIRO":
            r["giro_sombra_central"] = sum(
                f["giro_sombra"]
                for f in ramas[nombre]
                if f["estado"] == "ok" and r["t05_rc2_s"] <= f["t_s"] <= r["t95_rc2_s"]
            )
    for tabla, k, salto in ((cc, "cierre_mm", 4), (rr, "error_mm", 8)):
        for i, r in enumerate(tabla):
            if i >= salto:
                r["delta_" + ("cierre_mm" if salto == 4 else "error_absoluto_mm")] = (
                    abs(r[k]) - abs(tabla[i % salto][k])
                )
    meta["rumbo_final"] = {}
    for rama, serie in ramas.items():
        par = rumbo(base, serie)
        if par:
            par["variante_dps"] = par.pop("zaru_dps")
        meta["rumbo_final"][rama] = par
    rp = reposos_pareados(ramas)
    validos = [r for r in rp if r["valido"]]
    meta["reposos_comunes"] = len(validos)
    meta["reposos_excluidos"] = len(rp) - len(validos)
    if validos:
        meta["discrepancia_mediana_dps"] = {
            k: float(np.median([r[k + "_dis_dps"] for r in validos])) for k in ramas
        }
        meta["reposos_mejoran"] = sum(
            r[nombre + "_dis_dps"] < r["RC2_dis_dps"] for r in validos
        )
    return meta, {"ciclos.csv": cc, "recorridos.csv": rr, "reposos_pareados.csv": rp}
