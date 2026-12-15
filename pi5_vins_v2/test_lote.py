"""Contraste numérico contra las ecuaciones escalares del repositorio."""

import numpy as np
import pytest
from tests.test_vins_optimizador import (
    escenario,
    construir_problema,
    perturbar,
    cfg_test,
    K,
)
from .lote import OptimizadorLote, LotePi


def problema():
    rng = np.random.default_rng(16)
    esc = escenario(rng, max_puntos=80)
    return construir_problema(esc, *perturbar(esc, rng))


@pytest.mark.parametrize("perdida", ["ninguna", "huber", "cauchy"])
@pytest.mark.parametrize("modo", ["normal", "sin observaciones", "detras"])
def test_equivalencia(perdida, modo):
    p = problema()
    if modo == "sin observaciones":
        p.factores_visuales = []
    if modo == "detras":
        p.thetas[::2, 2] *= -1
    a, b = [cls(cfg_test(perdida), K[0, 0]) for cls in (OptimizadorLote, LotePi)]
    assert a.evaluar_coste(p) == pytest.approx(b.evaluar_coste(p), rel=1e-10)
    x, y = a.linealizar(p), b.linealizar(p)
    for k in x:
        np.testing.assert_allclose(x[k], y[k], rtol=1e-9, atol=1e-6)
    for i, j in zip(a.resolver_schur(x, 0.001), b.resolver_schur(y, 0.001)):
        np.testing.assert_allclose(i, j, rtol=1e-6, atol=1e-8)


if __name__ == "__main__":
    from time import perf_counter

    p = problema()
    print(len(p.factores_visuales), "observaciones fuera del ancla")
    for cls in (OptimizadorLote, LotePi):
        opt = cls(cfg_test("huber"), K[0, 0])
        tiempos = []
        for _ in range(12):
            t = perf_counter()
            opt.resolver_schur(opt.linealizar(p), 0.001)
            opt.evaluar_coste(p)
            tiempos.append(1000 * (perf_counter() - t))
        print(cls.__name__, "mediana en ms", round(np.median(tiempos[2:]), 2))
