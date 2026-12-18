"""Escena sintética para tests. Giro en el sitio y salida lateral opcional."""

from pathlib import Path

import cv2
import numpy as np

from pi5_ab4431.__main__ import app
from vio.constantes import G


def secuencia(traslacion):
    K, dist, _ = app.cargar_intrinsecos()
    extr = app.cargar_config("camara_imu")
    R = np.array(extr["R_i_c"])
    b, s = app.cargar_calibracion_imu(
        ruta=Path(app.__file__).with_name("imu_piloto.yaml")
    )
    puntos = np.random.default_rng(67).uniform([6, -4, -3], [9, 4, 3], (800, 3))
    ang = prev = 0.0
    for i in range(2201):
        t = i * 5000000
        w = np.radians(7.0) if 1000 < i <= 1500 else 0.0
        ang += (prev + w) * 0.0025
        prev = w
        pose = cv2.Rodrigues(np.array([0.0, 0.0, ang]))[0]
        u = np.clip((i - 1230) / 200, 0, 1) if traslacion else 0.0
        y = 0.32 * (10 * u**3 - 15 * u**4 + 6 * u**5)
        ay = 0.32 * (60 * u - 180 * u**2 + 120 * u**3)
        yield (
            "imu",
            t,
            np.array([0.0, 0.0, w]),
            b + s * (pose.T @ np.array([0.0, ay, G])),
        )
        if i >= 500 and i % 20 == 0:
            rays = ((puntos - [0, y, 0]) @ pose - np.array(extr["p_i_c_m"])) @ R
            uv, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, dist)
            gris = np.zeros((480, 640), np.uint8)
            for x, v in np.rint(uv.reshape(-1, 2) * 16).astype(int):
                cv2.circle(gris, (x, v), 38, 200, -1, cv2.LINE_AA, 4)
            yield "imagen", t - extr["t_d_ns"], cv2.GaussianBlur(gris, (5, 5), 1.0)
