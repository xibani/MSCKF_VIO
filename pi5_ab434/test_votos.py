import unittest
import numpy as np
from .__main__ import Votos,metricas,SESIONES


class TestVotos(unittest.TestCase):
    def votos(self,s):
        v=Votos()
        return [v.paso(i*100000000,bool(int(x))) for i,x in enumerate(s)]

    def test_pulso(self):
        self.assertFalse(any(self.votos('00100')))

    def test_doble(self):
        self.assertEqual(self.votos('110'),[False,True,False])

    def test_intermitente(self):
        self.assertEqual(self.votos('10001'),[False]*4+[True])

    def test_caducado(self):
        self.assertFalse(any(self.votos('100001')))

    def test_hueco(self):
        v=Votos()
        v.paso(0,True)
        self.assertFalse(v.paso(200000000,True))

    def test_reloj(self):
        v=Votos()
        v.paso(100,True)
        self.assertFalse(v.paso(99,True))

    def test_cierres(self):
        t=np.arange(1200)/10
        for _,ventanas,_ in SESIONES.values():
            p=np.zeros((len(t),3))
            for s in ventanas[1::2]:
                p[(t>=s)&(t<s+2),1]=.6
            ciclos,total=metricas(t,p,ventanas)
            np.testing.assert_allclose(ciclos,[[60,60,0]]*4)
            self.assertEqual(total,0)

    def test_corto(self):
        with self.assertRaises(ValueError):
            metricas(np.arange(4),np.zeros((4,3)),[0,2,4])
