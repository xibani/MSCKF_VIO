import io
import unittest
import numpy as np
from pi5_ab43.__main__ import grabar
from .__main__ import medir,muestras,G


def flujo(eventos):
    f=io.BytesIO()
    list(grabar(eventos,f))
    f.seek(0)
    return f


class TestIMU(unittest.TestCase):
    def test_sesgo_y_escala(self):
        b=np.array([.6,.1,-.2])
        k=np.array([1.01,.99,1.02])
        a=np.tile([0,0,G],(10,1))*k+b
        r=medir(np.zeros_like(a),a,(b,k))
        self.assertAlmostEqual(r[2],0)
        np.testing.assert_allclose(r[-3:],[0,0,G])

    def test_norma_media(self):
        a=np.array([[1,0,G],[-1,0,G]])
        r=medir(np.zeros_like(a),a,(np.zeros(3),np.ones(3)))
        self.assertAlmostEqual(r[0],G)
        self.assertAlmostEqual(r[3],1)

    def test_lectura(self):
        x=np.ones(3)
        f=flujo([('imu',123,x,2*x),('imagen',125,np.zeros((480,640),np.uint8)),('imu',127,x,3*x)])
        t,w,a=muestras(f)
        np.testing.assert_array_equal(t,[123,127])
        np.testing.assert_array_equal(a[1],3*x)
        np.testing.assert_array_equal(w[0],x)

    def test_repetida(self):
        x=np.ones(3)
        with self.assertRaises(ValueError):
            muestras(flujo([('imu',123,x,x)]*2))

    def test_vacia(self):
        with self.assertRaises(ValueError):
            muestras(flujo([]))
