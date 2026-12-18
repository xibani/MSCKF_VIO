"""Solo AB43. Entrada y opciones de estimación idénticas a 44.3.2."""

import hashlib
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from pi5_ab4431.__main__ import HUELLA, app, procesar, reproducir


def ejecutar(entrada, salida, filas, clase):
    cv2.setNumThreads(1)
    cfg = {
        n: app.cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    if not cfg["vio"]["giro_puro"]["activo"]:
        raise ValueError("La configuración base debe conservar giro_puro activo")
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
        raise ValueError("YAML diferente de la calibración piloto")
    calib = app.cargar_calibracion_imu(ruta=yaml)
    app.cargar()

    def crear():
        return clase(K, dist, R, t, td, cfg, calib, filas=filas)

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
