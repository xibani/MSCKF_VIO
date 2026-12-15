"""Pruebas sin sensores, puertos ni cambios en systemd."""

from collections import Counter
import pytest
from . import perfilar as p


def test_reloj(monkeypatch):
    sleeps = []
    monkeypatch.setattr(p, "monotonic_ns", lambda: 1_000_000_000)
    monkeypatch.setattr(p, "sleep", sleeps.append)
    datos = [("imu", 0, 1, 2), ("imagen", 0, 3), ("imagen", 200_000_000, 4)]
    salida = list(p.eventos_reloj(datos, 10_000_000, 900_000_000))
    assert sleeps == pytest.approx([0.11])
    assert [r[1] for r in salida] == [900_000_000, 900_000_000, 1_100_000_000]


def test_acumulacion():
    filas = [dict(ms=60, edad_ms=60 + 10 * i) for i in range(60)]
    r = p.estadisticas(filas, 50)
    assert r["fuera_pct"] == 100
    assert r["espera_final_ms"] == 590
    assert r["cambio_espera_ms"] == 400


def test_pico_aislado():
    filas = [dict(ms=30, edad_ms=30) for _ in range(80)]
    filas[25] = dict(ms=90, edad_ms=90)
    filas[26] = dict(ms=30, edad_ms=70)
    filas[27] = dict(ms=30, edad_ms=50)
    r = p.estadisticas(filas, 50)
    assert r["espera_max_ms"] == 40
    assert r["cambio_espera_ms"] == 0 and r["espera_final_ms"] == 0


def test_contador_no_cambia_resultado(monkeypatch):
    class Motor:
        def evaluar(self, x):
            return 2 * x

    tick = iter([10, 1_000_010])
    monkeypatch.setattr(p, "perf_counter_ns", lambda: next(tick))
    m = Motor()
    t = Counter()
    p.cronometrar(m, "evaluar", t)
    assert m.evaluar(5) == 10 and t["evaluar"] == 1


def test_vacio():
    with pytest.raises(ValueError):
        p.estadisticas([], 50)
