import io
import unittest
import numpy as np
from .__main__ import grabar, leer, instrumentar, empaquetar
from pathlib import Path
import tempfile
import zipfile


class Base:
    uv_anterior = {1: np.zeros(2)}
    frontend = type("F", (), dict(ids=[1], puntos=[np.ones(2)]))
    def esta_quieto(self):
        return self.quieto

    def solo_gira(self, R):
        return True, {}


class Pruebas(unittest.TestCase):
    def test_orden_y_precision(self):
        a = np.arange(6.)/7
        g = np.arange(480*640, dtype=np.uint8).reshape(480,640)
        eventos = [("imu", 12345678901234, a[:3], a[3:]), ("imagen", 100, g)]
        f = io.BytesIO()
        list(grabar(eventos, f))
        f.seek(0)
        for antes, despues in zip(eventos, list(leer(f)), strict=True):
            self.assertEqual(antes[:2], despues[:2])
            for u, v in zip(antes[2:], despues[2:]):
                np.testing.assert_array_equal(u,v)

    def test_corte(self):
        f = io.BytesIO()
        list(grabar([("imagen", 1, np.zeros((480,640),np.uint8))], f))
        with self.assertRaises(ValueError):
            list(leer(io.BytesIO(f.getvalue()[:-1])))

    def test_base(self):
        p = instrumentar(Base, None, "base")()
        p.quieto = True
        self.assertTrue(p.esta_quieto())
        self.assertAlmostEqual(p.flujo, np.sqrt(2))

    def test_sin_reposo(self):
        p = instrumentar(Base, None, "sin_reposo")()
        p.quieto = True
        self.assertFalse(p.esta_quieto())
        self.assertFalse(p.solo_gira(None)[0])
        p.quieto = False
        p.esta_quieto()
        self.assertTrue(p.solo_gira(None)[0])

    def test_sin_giro(self):
        p = instrumentar(Base, None, "sin_giro")()
        p.quieto = False
        p.esta_quieto()
        self.assertFalse(p.solo_gira(None)[0])
        self.assertTrue(p.gira)

    def test_privacidad(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("entrada.ab43","mapa.paquetes","estado.csv"):
                (Path(d)/n).touch()
            empaquetar(Path(d))
            with zipfile.ZipFile(Path(d)/"diagnostico43.zip") as z:
                self.assertEqual(z.namelist(), ["estado.csv"])
