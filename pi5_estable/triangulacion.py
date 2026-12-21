"""Solo en esta instancia. Aplazar la profundidad conserva la pista y sus medidas."""

import numpy as np

from vins.factores import punto_en_camara_j


def revisar(v, pendientes, giro_previo, cuentas):
    if not cuentas["triangulados"]:
        return {}
    activos = [p for p in v.puntos.values() if p.theta is not None and len(p.obs) >= 2]
    if len(activos) != 1 or activos[0].id not in pendientes:
        return {}
    p = activos[0]
    estados = {f.id: f.estado for f in v.frames}
    limite = float(v.cfg_v["rechazo_px"])
    if not (
        np.isfinite(limite)
        and limite > 0
        and np.isfinite(p.theta).all()
        and p.theta[2] > 0
    ):
        raise ValueError("Configuración o triangulación inválida")
    errores = []
    for i, xy in p.obs.items():
        if i == p.ancla:
            continue
        c = punto_en_camara_j(estados[p.ancla], estados[i], p.theta, v.R_i_c, v.p_i_c)[
            "P_cj"
        ]
        if not np.isfinite(c).all() or c[2] <= 0:
            raise ValueError("Proyección no válida en la comprobación previa")
        e = float(v.focal * np.linalg.norm(c[:2] / c[2] - xy))
        if not np.isfinite(e):
            raise ValueError("Residuo no finito")
        errores.append((e, int(i)))
    error, peor = max(errores)
    aplazar = bool(giro_previo and error > limite)
    datos = {
        "pista": int(p.id),
        "ancla": int(p.ancla),
        "observaciones": len(p.obs),
        "profundidad_m": float(1 / p.theta[2]),
        "peor_vista": peor,
        "max_px": error,
        "mediana_px": float(np.median([e for e, i in errores])),
        "sobre_limite": sum(e > limite for e, i in errores),
        "limite_px": limite,
        "giro_previo": int(giro_previo),
        "aplazada": int(aplazar),
    }
    if aplazar:
        # Antes de construir el problema, también antes de marginalizar.
        p.theta = None
        cuentas["triangulados"] -= 1
        cuentas["aplazados"] = 1
    return datos
