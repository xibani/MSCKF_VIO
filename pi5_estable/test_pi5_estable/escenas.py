"""Escena sintética para tests. Giro en el sitio y salida lateral opcional."""

from pathlib import Path

import cv2
import numpy as np

from pi5_v5 import __main__ as app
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


def techo():
    """Inclinación de 90 grados y vuelta, IMU ideal, textura fija en el mundo."""
    from scipy.spatial.transform import Rotation

    T = 3.0
    K, dist, _ = app.cargar_intrinsecos()
    extr = app.cargar_config("camara_imu")
    R_ic = np.array(extr["R_i_c"])
    b, s = app.cargar_calibracion_imu(
        ruta=Path(app.__file__).with_name("imu_piloto.yaml")
    )
    rng = np.random.default_rng(68)
    X = rng.normal(size=(5500, 3))
    X *= rng.uniform(1.8, 5.2, (len(X), 1)) / np.linalg.norm(X, axis=1)[:, None]
    brillo = rng.integers(90, 255, len(X))
    for i in range(round(200 * (10 + 2 * T)) + 1):
        tn = i * 5000000
        t = i / 200
        a = np.clip((t - 4) / T, 0, 1)
        d = np.clip((t - 5 - T) / T, 0, 1)
        th = np.pi / 4 * (np.cos(np.pi * a) - np.cos(np.pi * d))
        w = np.pi**2 / (4 * T) * (np.sin(np.pi * d) - np.sin(np.pi * a))
        R = Rotation.from_rotvec([0, th, 0]).as_matrix()
        yield (
            "imu",
            tn,
            np.array([0.0, w, 0.0]),
            b + s * (R.T @ np.array([0.0, 0.0, G])),
        )
        if i >= 500 and i % 20 == 0:
            rays = (X @ R - np.array(extr["p_i_c_m"])) @ R_ic
            z = rays[:, 2]
            mask = (
                (z > 0)
                & (abs(rays[:, 0]) < 0.58 * z)
                & (abs(rays[:, 1]) < 0.46 * z)
                & (brillo > 0)
            )
            g = np.zeros((480, 640), np.uint8)
            if mask.any():
                uv = cv2.projectPoints(rays[mask], np.zeros(3), np.zeros(3), K, dist)[
                    0
                ].reshape(-1, 2)
                for (u, v), c in zip(np.rint(uv * 16).astype(int), brillo[mask]):
                    cv2.circle(g, (u, v), 43, int(c), -1, cv2.LINE_AA, 4)
            yield "imagen", tn - extr["t_d_ns"], cv2.GaussianBlur(g, (5, 5), 1.0)


def oscuridad(inicio=5.7, fin=7.1):
    """Casi negro durante el giro y la salida lateral. IMU sin interrupciones."""
    td = app.cargar_config("camara_imu")["t_d_ns"]
    for evento in secuencia(True):
        if evento[0] == "imagen" and inicio * 1e9 <= evento[1] + td < fin * 1e9:
            yield "imagen", evento[1], 16 + evento[2] // 32
        else:
            yield evento
