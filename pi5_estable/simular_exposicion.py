"""Simulación determinista de lazo cerrado a 20 Hz, sin acceso a sensores."""

import csv
from math import log2
from random import Random
import sys

from vio.exposicion import Limites, Perfil, Regulador


def simular(escena, n=120, retardo=3, ruido=0., gamma=.55, ignorar=False,
            inicio=(2000, 3.), semilla=46, desfase_g=0, ausentes=()):
    if retardo < 1 or desfase_g < 0:
        raise ValueError("El retardo debe ser causal")
    rng = Random(semilla)
    reg = Regulador(Limites(100, 3000, 1., 12.))
    t, g = inicio
    cambios = {}
    for i in range(n):
        for nombre, valor in cambios.pop(i, []):
            if nombre == "t":
                t = valor
            else:
                g = valor
        ev = escena(i)
        # Curva sintética de un gris uniforme. No calibra la respuesta del ISP.
        y = 16 + 89 * (2**ev * t * g / 6000.)**gamma + rng.gauss(0, ruido)
        y = round(max(16., min(235., y)))
        ns = i * 50_000_000
        d = reg.paso(ns, None if i in ausentes else t, g, y, float(y >= 235))
        if d.orden and not ignorar:
            a, b = d.orden
            # Cuantización ilustrativa de línea y ganancia.
            a = max(100, min(3000, round(round(a / 33.67) * 33.67)))
            b = round(16 * b) / 16
            cambios.setdefault(i + retardo, []).append(("t", a))
            cambios.setdefault(i + retardo + desfase_g, []).append(("g", b))
        yield dict(i=i, segundos=i / 20, escena_ev=ev, y50=y, exp_us=t, ganancia=g,
                   estado=d.estado, pedido_us=d.orden[0] if d.orden else None,
                   pedido_g=d.orden[1] if d.orden else None)


def asentamiento(filas, desde=20):
    """Desde el escalón hasta el primer bloque de diez capturas dentro de ±0,15 EV."""
    objetivo = Perfil.cargar().objetivo
    for i in range(desde, len(filas) - 9):
        if all(abs(log2(objetivo / f["y50"])) <= .15 for f in filas[i:i+10]):
            return (i - desde) / 20
    return None


def main():
    escritor = None
    for cambio in (-2, 2, 3, -6, 0):
        filas = list(simular(lambda i: cambio if i >= 20 else 0))
        if escritor is None:
            escritor = csv.DictWriter(sys.stdout, ["escalon_ev", *filas[0]])
            escritor.writeheader()
        for f in filas:
            escritor.writerow(dict(escalon_ev=cambio, **f))
        print("Escalón EV", cambio, "asentamiento (s)", asentamiento(filas),
              "órdenes", sum(f["pedido_us"] is not None for f in filas),
              "Y final", filas[-1]["y50"], file=sys.stderr)


if __name__ == "__main__":
    main()