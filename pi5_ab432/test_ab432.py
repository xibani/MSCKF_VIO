"""Pruebas del veto temporal y de las métricas sin cámara."""
import unittest
import numpy as np
from .__main__ import variante, medir, PULSOS

class Base:
    uv_anterior = {}
    frontend = type('F',(),dict(ids=[],puntos=[]))
    def esta_quieto(self):
        return self.candidato

    def solo_gira(self,R):
        return True, {}

def evaluar(p,t,valor=True):
    p.actual = t
    p.candidato = valor
    return p.esta_quieto()

class TestAB(unittest.TestCase):
    def setUp(self):
        self.p = variante(Base,None,'doble')()

    def test_confirmacion(self):
        self.assertFalse(evaluar(self.p,0))
        self.assertTrue(evaluar(self.p,100000000))

    def test_hueco(self):
        evaluar(self.p,0)
        self.assertFalse(evaluar(self.p,200000000))

    def test_movimiento(self):
        evaluar(self.p,0)
        evaluar(self.p,100000000,False)
        self.assertFalse(evaluar(self.p,200000000))

    def test_no_sustituir_por_giro(self):
        evaluar(self.p,0)
        self.assertFalse(self.p.solo_gira(None)[0])
        evaluar(self.p,1,False)
        self.assertTrue(self.p.solo_gira(None)[0])

    def test_puntual(self):
        p = variante(Base,None,'puntual')()
        for t in PULSOS:
            self.assertFalse(evaluar(p,t))
            self.assertTrue(evaluar(p,t+1))

    def test_distancias_locales(self):
        t = np.arange(1200)/10
        p = np.zeros((1200,3))
        p[:,1] = -0.15
        for s in [26,46,62,80]:
            p[(t>=s)&(t<s+2),1] += .34
        np.testing.assert_allclose(medir(t,p),[[34,34,0]]*4)

    def test_incompleto(self):
        with self.assertRaises(ValueError):
            medir(np.arange(5),np.zeros((5,3)))
