"""Resumir tramos continuos. Nunca derivar directamente un ángulo de ±180°."""

import numpy as np


def pendiente(t, y):
    tiempos = np.asarray(t, float)
    tiempos = tiempos - tiempos.mean()
    return float(tiempos @ (y - np.mean(y)) / (tiempos @ tiempos))


def intervalo(filas, modo):
    t = np.array([r["t_s"] for r in filas])
    y = np.array([r["yaw_cont_deg"] for r in filas])
    pares = filas[1:]
    dt = np.array([r["dt_s"] for r in pares])
    if not np.allclose(dt, np.diff(t), atol=1e-8, rtol=0):
        raise ValueError("Tiempo IMU incoherente en reposo")
    # La pendiente es lineal en las observaciones para los mismos tiempos.
    # Así se separa la aportación de la predicción de la del ajuste.
    serie_pred = np.cumsum([0.0] + [r["dyaw_pred_deg"] for r in pares])
    serie_ajuste = np.cumsum([0.0] + [r["dyaw_ajuste_deg"] for r in pares])
    pred, ajuste = serie_pred[-1], serie_ajuste[-1]
    if np.max(np.abs(serie_pred + serie_ajuste - (y - y[0]))) > 1e-5:
        raise ValueError("La predicción y el ajuste no reconstruyen el rumbo")
    s = {
        "modo": modo,
        "desde_s": float(t[0]),
        "hasta_s": float(t[-1]),
        "n": len(filas),
        "pendiente_vins_dps": pendiente(t, y),
        "cambio_yaw_deg": float(y[-1] - y[0]),
        "pendiente_pred_dps": pendiente(t, serie_pred),
        "pendiente_ajuste_dps": pendiente(t, serie_ajuste),
        "suma_pred_deg": float(pred),
        "suma_ajuste_deg": float(ajuste),
        "media_wc_vertical_dps": float(
            np.average([r["wc_vertical_dps"] for r in pares], weights=dt)
        ),
        "sin_puntos_3d": sum(r["puntos_3d"] == 0 for r in filas),
        "sin_factores_visuales": sum(r["factores_visuales"] == 0 for r in pares),
    }
    for k in ("bg_rad_s", "ba_m_s2"):
        for eje in "xyz":
            v = k + "_" + eje
            s[v + "_ini"] = filas[0][v]
            s[v + "_fin"] = filas[-1][v]
    # Mantener cobertura y residuos para detectar un contraste visual débil.
    validas = [
        r
        for r in filas
        if r.get("pistas_opticas", 0) >= 15 and r["error_optico_px"] <= 1.0
    ]
    s["n_opticas"] = len(validas)
    if len(validas) >= 0.8 * len(filas) and validas[-1]["t_s"] - validas[0][
        "t_s"
    ] >= 0.8 * np.ptp(t):
        opt = np.degrees(np.unwrap(np.radians([r["yaw_optico_deg"] for r in validas])))
        s.update(
            pendiente_optica_dps=pendiente([r["t_s"] for r in validas], opt),
            residuo_optico_mediana_px=float(
                np.median([r["error_optico_px"] for r in validas])
            ),
        )
    return s


def resumir(filas):
    ys = np.degrees(np.unwrap(np.radians([r["yaw_deg"] for r in filas])))
    for r, y in zip(filas, ys):
        r["yaw_cont_deg"] = float(y)
    bloques = []
    actual = []
    for r in filas:
        if not r["zupt"] or (actual and r["ancla_ns"] != actual[-1]["ancla_ns"]):
            if actual:
                bloques.append(actual)
            actual = []
        if r["zupt"]:
            actual.append(r)
    if actual:
        bloques.append(actual)
    resultados = [
        intervalo(b, "reposo") for b in bloques if b[-1]["t_s"] - b[0]["t_s"] >= 2.0
    ]
    if actual and actual[-1]["t_s"] - actual[0]["t_s"] >= 30:
        resultados.append(
            intervalo(
                [r for r in actual if r["t_s"] >= actual[-1]["t_s"] - 30], "final_30s"
            )
        )
    return resultados
