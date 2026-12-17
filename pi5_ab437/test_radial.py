import unittest
from vio.estado import estado_inicial
from .__main__ import radial, instrumentar, np, G


class Base:
    arranque_vins='reposo'
    def _crear_vins(self,t_ns,w_m,a_m,estado=None):
        return estado


class Tabla(list):
    writerow=list.append


class TestRadial(unittest.TestCase):
    def test_signos(self):
        for d in (.03010405,-.02610256):
            np.testing.assert_allclose(radial([0,0,G+d]),[0,0,d],atol=1e-12)

    def test_inclinacion(self):
        u=np.array([1.,2.,-3.])/np.sqrt(14)
        np.testing.assert_allclose(radial(u*(G+.02)),.02*u)

    def test_equilibrio(self):
        np.testing.assert_allclose(radial([G,0,0]),np.zeros(3))

    def test_invalido(self):
        for x in ([0,0,0],[1,2],[0,0,np.nan]):
            with self.assertRaises(ValueError):
                radial(x)

    def test_ventana_y_control(self):
        estado=estado_inicial(np.eye(3))
        for usar in (True,False):
            tabla=Tabla()
            p=instrumentar(Base,tabla,usar)()
            p.reposo=[(0,None,[0,0,G+.04]),(1,None,[0,0,G+.02])]
            e=p._crear_vins(1,None,p.reposo[-1][2],estado)
            self.assertAlmostEqual(e.b_a[2],.03 if usar else 0)
            self.assertEqual(estado.b_a[2],0)
            self.assertEqual(tabla[0][1],2)

    def test_sin_estado(self):
        with self.assertRaises(RuntimeError):
            instrumentar(Base,Tabla(),True)()._crear_vins(0,None,None)

    def test_preintegracion_real_en_reposo(self):
        from vins.preintegracion import Preintegracion,ruido_desde_config
        from vio.inicializacion import rotacion_desde_gravedad
        from vio.config import cargar_config
        ruido=ruido_desde_config(cargar_config('vins')['preintegracion'])
        for d in (.03010405,-.02610256):
            a=np.array([.1,-.2,1.])
            a=a/np.linalg.norm(a)*(G+d)
            for usar in (True,False):
                e=estado_inicial(rotacion_desde_gravedad(a))
                if usar:
                    e.b_a=radial(a)
                pre=Preintegracion(e.b_g,e.b_a,ruido)
                for _ in range(200):
                    pre.anadir(.005,np.zeros(3),a)
                pred=pre.predecir(e)
                np.testing.assert_allclose(pred.v_w,[0,0,0 if usar else d],atol=1e-9)
                np.testing.assert_allclose(pred.p_w,[0,0,0 if usar else d/2],atol=1e-9)
