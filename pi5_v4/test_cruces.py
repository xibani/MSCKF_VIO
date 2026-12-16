"""Pruebas sintéticas a 10 Hz, sin cámara ni acceso al bus."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from .cruces import ciclos


def simular(x, eje=0):
    p = np.zeros((len(x), 3))
    p[:, eje] = x
    return list(ciclos(np.arange(len(x))/10, p, Rotation.identity(len(x))))


class TestCruces(unittest.TestCase):
    def test_vertical(self):
        self.assertEqual(simular([0]*30+[.6]*30+[0]*30, 2), [])

    def test_no_fusiona(self):
        a, b = [0]*30, [.6]*30
        filas = simular(a+b+[0]*8+b+a)
        self.assertEqual([f[2] for f in filas], ["solo XYZ"]*2)

    def test_sin_apoyo(self):
        fila, = simular([0]*30+[.6]*3+[0]*30)
        self.assertIsNone(fila[3])

    def test_cierre_con_signo(self):
        fila, = simular([0]*30+[.60]*30+[-.02]*30)
        self.assertEqual(fila[2], "estable")
        np.testing.assert_allclose(fila[3], [-20,0,0])

    def test_incompleto(self):
        self.assertEqual(simular([0]*30+[.60]*30), [])

    def test_histeresis(self):
        fila, = simular([0]*30+[.6]*30+[.31,.29]*15+[0]*30)
        self.assertEqual(fila[0], 1)
