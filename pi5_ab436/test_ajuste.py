"""Pruebas numéricas y de selección de muestras, sin bus I2C."""
import unittest
import numpy as np
from .__main__ import ajustar,calidad,residuos,G


def ejemplo():
    u=np.array([[1,1,0],[-1,-1,0],[1,0,1],[-1,0,-1],[0,1,1],[0,-1,-1]])/np.sqrt(2)
    a=np.vstack((np.eye(3),-np.eye(3),u))*G
    b=np.array([.63,-.04,-.28])
    k=np.array([1.003,.995,1.016])
    return a*k+b,b,k


def bloque():
    return [(i*5000000,[0.,0.,0.],[0.,0.,G],32.) for i in range(400)]


class Pruebas(unittest.TestCase):
    def test_sesgo_escala(self):
        x,b,k=ejemplo()
        np.testing.assert_allclose(ajustar(x),(b,k),atol=1e-6)

    def test_inclinaciones(self):
        x,b,k=ejemplo()
        rng=np.random.default_rng(42)
        u=(x-b)/k+rng.normal(0,.35,x.shape)
        a=u/np.linalg.norm(u,axis=1)[:,None]*G*k+b
        np.testing.assert_allclose(ajustar(a),(b,k),atol=1e-6)

    def test_degenerado(self):
        with self.assertRaises(ValueError):
            ajustar(np.tile([0,0,G],(12,1)))

    def test_sin_rango(self):
        with self.assertRaises(ValueError):
            ajustar(np.tile([[6,6,6],[-6,-6,-6]],(6,1)))

    def test_reposo(self):
        self.assertAlmostEqual(calidad(bloque())['a'][2],G)

    def test_hueco(self):
        x=bloque()
        del x[20:23]
        with self.assertRaises(ValueError):
            calidad(x)

    def test_giro(self):
        f=bloque()
        f[10][1][0]=1.
        with self.assertRaises(ValueError):
            calidad(f)

    def test_residual(self):
        self.assertAlmostEqual(residuos([[0,0,G+.25]],(0,1))[0],.25)
