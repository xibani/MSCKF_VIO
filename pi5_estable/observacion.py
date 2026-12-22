"""Observación pasiva a frecuencia de captura. Sin dependencia de Picamera2."""

import csv
import json
import math
from collections import deque
from time import perf_counter_ns

import numpy as np


def luminancia(gris):
    """Percentiles empíricos y colas para los dos rangos habituales del plano Y."""
    y = gris[::8, ::8]
    hist = np.bincount(y.ravel(), minlength=256)
    acum = hist.cumsum()
    q = np.searchsorted(acum, np.ceil(y.size * np.array([.05, .1, .5, .9, .95])))
    return (*q, q[3] - q[1], acum[4] / y.size, 1 - acum[250] / y.size,
            acum[16] / y.size, 1 - acum[234] / y.size)


def riesgo(giros, objetivo, exp_us, focal):
    """Escala angular central aproximada, sin modelar profundidad ni sesgo."""
    for t, w in reversed(giros):
        if t <= objetivo:
            edad = (objetivo - t) / 1e6
            if edad > 7.5 or not np.isfinite(w).all():
                return edad, None, None
            norma = float(np.linalg.norm(w))
            try:
                exp = float(exp_us)
            except (TypeError, ValueError):
                exp = 0.0
            px = focal * norma * exp * 1e-6 if 0 < exp < math.inf else None
            return edad, norma, px
    return None, None, None


def registrar(eventos, archivo, salida, td, K):
    """Consumir el evento ampliado y entregar la interfaz original al selector."""
    log = csv.writer(archivo)
    cabecera = [
        "sensor_ns", "objetivo_imu_ns", "exposicion_us", "ganancia_analogica",
        "ganancia_digital", "duracion_us", "y05", "y10", "y50", "y90", "y95",
        "contraste", "fraccion_le4", "fraccion_ge251", "fraccion_le16",
        "fraccion_ge235", "edad_giro_ms", "giro_rad_s", "riesgo_rot_px",
        "analisis_us", "metadatos_json",
    ]
    adaptativa = None
    giros = deque(maxlen=128)
    focal = max(K[0, 0], K[1, 1])
    for evento in eventos:
        if evento[0] == "imu":
            giros.append((int(evento[1]), evento[2]))
            yield evento
            continue
        _, t, gris, md, controles, *extra = evento
        if adaptativa is None:
            adaptativa = bool(extra)
            if adaptativa:
                cabecera.extend([
                    "control_estado", "error_ev", "orden_id", "objetivo_us",
                    "objetivo_ganancia", "control_us", "fallo_control",
                ])
            log.writerow(cabecera)
        if bool(extra) != adaptativa or len(extra) > 1:
            raise ValueError("Formato de captura inconsistente")
        if controles is not None:
            (salida / "controles_camara.json").write_text(
                json.dumps(controles, indent=2, default=str), encoding="utf-8"
            )
        inicio = perf_counter_ns()
        objetivo = int(t) + td
        exp = md.get("ExposureTime")
        y, detalle = extra[0] if extra else (luminancia(gris), ())
        rot = riesgo(giros, objetivo, exp, focal)
        datos = json.dumps(md, default=str, separators=(",", ":"))
        log.writerow([
            t, objetivo, exp, md.get("AnalogueGain"), md.get("DigitalGain"),
            md.get("FrameDuration"), *y, *rot, (perf_counter_ns() - inicio) / 1e3, datos, *detalle,
        ])
        yield "imagen", t, gris