"""Medidas sobre apoyos fijos. Los 60 cm solo intervienen al evaluar."""

import itertools

import numpy as np

# Primer timestamp de sensor. P07 y P08 usan los apoyos históricos de 43.4.
# En P09 se congelan los de la evaluación 44.3, iguales para todas las variantes.
APOYOS = {
    766611270000: ("P07", (15, 26, 37, 46, 54, 62, 69, 80, 115)),
    3258855784000: ("P08", (9, 21, 35, 48, 60, 70, 82, 94, 117)),
    2674267675000: (
        "P09",
        (
            9.093579,
            16.789301,
            24.285146,
            32.480607,
            40.875953,
            49.571135,
            58.865983,
            65.062550,
            117.0,
        ),
    ),
}


def serie(filas):
    ok = [f for f in filas if f["estado"] == "ok"]
    t = np.array([f["t_s"] for f in ok])
    p = np.array([[f["p_m_" + k] for k in "xyz"] for f in ok])
    if (
        len(t) < 15
        or not np.isfinite(t).all()
        or not np.isfinite(p).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Serie inválida")
    return ok, t, p


def centros(t, p, inicios):
    datos = []
    for a in inicios:
        sel = (t >= a) & (t < a + 2)
        if sel.sum() < 15:
            raise ValueError(f"Faltan poses en el apoyo de {a:.3f} s")
        datos.append(np.median(p[sel], axis=0))
    return np.array(datos)


def cruce(t, u, nivel):
    idx = np.flatnonzero(u >= nivel)
    if not len(idx) or not idx[0]:
        raise ValueError("No se pudo identificar una transición entre dos apoyos")
    i = idx[0]
    return float(np.interp(nivel, u[i - 1 : i + 1], t[i - 1 : i + 1]))


def limites(t, p, inicios, x):
    """Recorrido central del 5 al 95 % en el plano XY, definido solo por RC2."""
    periodos = []
    for j, (a, b) in enumerate(itertools.pairwise(inicios)):
        d = x[j + 1, :2] - x[j, :2]
        if np.linalg.norm(d) < 0.15:
            raise ValueError(f"Desplazamiento insuficiente entre apoyos {j} y {j + 1}")
        sel = (t >= a + 1) & (t <= b + 1)
        u = (p[sel, :2] - x[j, :2]) @ d / (d @ d)
        i, f = (cruce(t[sel], u, z) for z in (0.05, 0.95))
        if f <= i:
            raise ValueError("Cruces incoherentes")
        periodos.append((i, f))
    return periodos


def descomponer(filas, t, p, a, b, direccion):
    """Sumas proyectadas entre dos poses centrales de los apoyos, no medianas."""
    i, j = (int(np.argmin(abs(t - u))) for u in (a + 1, b + 1))
    pasos = filas[i + 1 : j + 1]
    if not pasos or not all("dp_pred_m_x" in f for f in pasos):
        return {}
    # Si hay una pose degradada intermedia no sumar incrementos discontinuos.
    if not np.allclose(
        [f["dt_s"] for f in pasos], np.diff(t[i : j + 1]), rtol=0, atol=1e-8
    ):
        return {"descomposicion": "discontinua"}

    def total(tipo):
        return np.sum(
            [[f["dp_" + tipo + "_m_" + k] for k in "xyz"] for f in pasos], axis=0
        )

    pred, ajuste = total("pred"), total("ajuste")
    if np.linalg.norm(pred + ajuste - (p[j] - p[i])) > 1e-6:
        raise ValueError("La predicción y el ajuste no reconstruyen el desplazamiento")
    return {
        "descomposicion": "verificada",
        "inicio_s": float(t[i]),
        "fin_s": float(t[j]),
        "pred_acum_mm": float(pred[:2] @ direccion * 1000),
        "ajuste_acum_mm": float(ajuste[:2] @ direccion * 1000),
        "avance_acum_mm": float((p[j] - p[i])[:2] @ direccion * 1000),
    }


def medir(filas, ventanas, periodos, ejes, huecos, nombre):
    datos, t, p = serie(filas)
    x = centros(t, p, ventanas)
    pasos = np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1)
    dif = np.diff(x[::2], axis=0) * 1000
    cierres = np.linalg.norm(dif, axis=1)
    glob = np.median(p[t >= t[-1] - 3], axis=0) - np.median(p[t <= t[0] + 3], axis=0)
    ciclos = []
    for i, cierre in enumerate(cierres):
        ciclos.append(
            {
                "rama": nombre,
                "ciclo": i + 1,
                "ida_cm": 100 * pasos[2 * i],
                "vuelta_cm": 100 * pasos[2 * i + 1],
                "cierre_mm": cierre,
                "dx_mm": dif[i, 0],
                "dy_mm": dif[i, 1],
                "dz_mm": dif[i, 2],
            }
        )
    recorridos = []
    for j, (a, b) in enumerate(periodos):
        tramo = [f for f in datos if a <= f["t_s"] <= b]
        if len(tramo) < 3:
            raise ValueError("Cobertura insuficiente en el recorrido")
        lapsos = [v for ts, v in huecos if a <= ts <= b]
        r = {
            "rama": nombre,
            "ciclo": j // 2 + 1,
            "sentido": "vuelta" if j % 2 else "ida",
            "distancia_cm": pasos[j] * 100,
            "error_mm": (pasos[j] - 0.60) * 1000,
            "error_pct": (pasos[j] / 0.60 - 1) * 100,
            "t05_rc2_s": a,
            "t95_rc2_s": b,
            "duracion_central_s": b - a,
            "avance_central_cm_s": float(
                (
                    np.array(
                        [
                            np.interp(b, t, p[:, k]) - np.interp(a, t, p[:, k])
                            for k in range(2)
                        ]
                    )
                    @ ejes[j]
                )
                * 100
                / (b - a)
            ),
            "muestras": len(tramo),
            "min_seguidos": min(f["seguidos"] for f in tramo),
            "sin_3d": sum(f["puntos_3d"] == 0 for f in tramo),
            "zupt_central": sum(f["zupt"] for f in tramo),
            "huecos_mayores_7_5": len(lapsos),
            "mayor_hueco_registrado_ms": max(lapsos, default=None),
        }
        for k in ["candidato", "giro_puro", "zaru_nueva", "rechazados"]:
            if k in tramo[0]:
                r[k + "_central"] = sum(f[k] for f in tramo)
        for k in [
            "factores_visuales",
            "paralaje_px",
            "puntos_3d",
            "intervalos_imu",
            "max_dt_s",
        ]:
            valores = [f[k] for f in tramo if f.get(k) is not None]
            if valores:
                r["mediana_" + k] = float(np.median(valores))
        r.update(descomponer(datos, t, p, ventanas[j], ventanas[j + 1], ejes[j]))
        recorridos.append(r)
    resumen = {
        "media_mm": float(cierres.mean()),
        "mediana_mm": float(np.median(cierres)),
        "peor_mm": float(cierres.max()),
        "peor_ciclo": int(np.argmax(cierres)) + 1,
        "global_mm": float(1000 * np.linalg.norm(glob)),
        "error_absoluto_medio_mm": float(np.abs(pasos - 0.6).mean() * 1000),
        "error_medio_pct": float((pasos.mean() / 0.60 - 1) * 100),
        "zupt_en_movimiento": sum(f["zupt_central"] for f in recorridos),
    }
    return ciclos, recorridos, resumen


def comparar(control, ramas):
    clave = control["inicio"]
    if clave not in APOYOS:
        raise ValueError(
            "La escala requiere la captura original P07, P08 o P09. No se asignarán tiempos ajenos."
        )
    sesion, ventanas = APOYOS[clave]
    _, t, p = serie(control["serie"])
    x = centros(t, p, ventanas)
    periodos = limites(t, p, ventanas, x)
    ejes = np.diff(x[:, :2], axis=0)
    ejes /= np.linalg.norm(ejes, axis=1)[:, None]
    huecos = [
        (
            (int(r["t_actual_ns"]) - clave - int(control["res"]["td_ns"])) * 1e-9,
            float(r["intervalo_ms"]),
        )
        for r in control["huecos"]
    ]
    ciclos, recorridos, res = [], [], {}
    for nombre, filas in ramas.items():
        cc, rr, ss = medir(filas, ventanas, periodos, ejes, huecos, nombre)
        ciclos.extend(cc)
        recorridos.extend(rr)
        res[nombre] = ss
    if "ZARU" in res:
        for i in range(4):
            ciclos[i + 4]["delta_cierre_mm"] = (
                ciclos[i + 4]["cierre_mm"] - ciclos[i]["cierre_mm"]
            )
    return (
        {"prueba": sesion, "apoyos_s": ventanas, "nominal_m": 0.60, "resultados": res},
        ciclos,
        recorridos,
    )
