import csv
import io
import sys
import unittest
from unittest.mock import patch
from .__main__ import ab, doble, lanzar, instrumentar_v4
from pi5_ab432.__main__ import variante


class Simulado:
    uv_anterior = {}
    frontend = type('F',(),dict(ids=[],puntos=[]))

    def esta_quieto(self):
        return self.candidato

    def solo_gira(self, R):
        return True, {}

    def nueva_imagen(self,t,gris):
        self.candidato = gris
        q = self.esta_quieto()
        g = False if q else self.solo_gira(None)[0]
        return dict(t_ns=t, v_w=[0,0,0], msckf=dict(quieto=q,giro_puro=g))


def serie(clase, eventos):
    p = clase()
    return [(r['quieto'],r['giro_puro']) for r in
            (p.nueva_imagen(t*1000000, bool(x))['msckf'] for t,x in eventos)]


class Pruebas(unittest.TestCase):
    def setUp(self):
        self.tabla = csv.writer(io.StringIO())
        self.clase = doble(Simulado,self.tabla,'capturar')

    def test_pulso(self):
        self.assertEqual(serie(self.clase,[(0,1)]),[(False,False)])

    def test_confirmacion(self):
        self.assertEqual(serie(self.clase,[(0,1),(100,1)])[-1],(True,False))

    def test_hueco(self):
        self.assertEqual(serie(self.clase,[(0,1),(151,1)])[-1],(False,False))

    def test_movimiento(self):
        self.assertEqual(serie(self.clase,[(0,1),(100,0),(200,1)])[1:],[(False,True),(False,False)])

    def test_equivalencia(self):
        anterior = variante(Simulado,self.tabla,'doble')
        eventos = [(i*100,v) for i,v in enumerate([1,1,1,0,1,0,0,1,1,0])]
        self.assertEqual(serie(self.clase,eventos),serie(anterior,eventos))

    def test_aislamiento(self):
        vistos = []
        with patch.object(ab,'main',lambda: vistos.append((ab.instrumentar,sys.argv[1]))):
            lanzar('p08','capturar')
            lanzar('p08','base')
        self.assertEqual(vistos,[(doble,'capturar'),(instrumentar_v4,'base')])
        self.assertIs(ab.instrumentar,instrumentar_v4)
