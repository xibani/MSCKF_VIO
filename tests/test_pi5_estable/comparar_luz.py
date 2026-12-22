"""Comparación descriptiva de pistas sobre textura plana. Solo escritorio."""

import csv
import sys

import cv2
import numpy as np

from pi5_estable.observacion import luminancia
from vio.config import cargar_config
from vio.exposicion import Limites, Regulador
from vio.frontend import FrontEnd
from vio.modelo_camara import cargar_intrinsecos


def ejecutar(semilla, cambio, adaptar, contraste):
    cv2.setRNGSeed(semilla)
    rng = np.random.default_rng(semilla)
    base = cv2.resize(rng.uniform(1 - contraste, 1 + contraste, (120, 200)), (800, 480))
    cfg = cargar_config("frontend")
    cfg["deteccion"]["max_puntos"] = 80
    K, dist, _ = cargar_intrinsecos()
    fe = FrontEnd(K, dist, cfg)
    reg = Regulador(Limites(100, 3000, 1, 12))
    t, g = 2000, 3.
    cola = {}
    for i in range(100):
        t, g = cola.pop(i, (t, g))
        ev = cambio if i >= 20 else 0
        # Un píxel por captura. El frontend procesa una de cada dos.
        brillo = 89 * (2**ev * t * g / 6000)**.55
        valores = 16 + brillo * base[:, i:i+640]
        gris = np.clip(valores + rng.normal(0, 2, valores.shape), 16, 235).astype(np.uint8)
        y = luminancia(gris)
        ns = i * 50_000_000
        if adaptar:
            d = reg.paso(ns, t, g, y[2], y[9])
            if d.orden:
                cola[i + 3] = d.orden
        if i % 2 == 0:
            s = fe.procesar(gris, ns, np.eye(3))["estadisticas"]
            yield [semilla, cambio, int(adaptar), i, y[2], t, g, s["seguidos"],
                   s["perdidos_klt"], s["rechazados_ransac"], contraste]


def main():
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout)
    out.writerow(["semilla", "cambio_ev", "adaptar", "captura", "y50", "us",
                  "ganancia", "seguidos", "perdidos_klt", "rechazados_ransac", "contraste"])
    for semilla in (46, 47, 48):
        for cambio in (-2, 2):
            for adaptar in (False, True):
                for contraste in (.55, .25):
                    out.writerows(ejecutar(semilla, cambio, adaptar, contraste))


if __name__ == "__main__":
    main()