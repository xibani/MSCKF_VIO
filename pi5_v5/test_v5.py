import io
from pathlib import Path
import hashlib
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
import numpy as np
from .reposo import ReposoConfirmado,Votos
from .archivo import leer,grabar
from .validar import comprobar
from . import servicio as s


class Base:
    def nueva_imagen(self,t,gris):
        self.q=gris
        quieto=self.esta_quieto()
        return quieto,False if quieto else self.solo_gira(None)[0]

    def esta_quieto(self):
        return self.q

    def solo_gira(self,R):
        return True,{}


class Simulado(ReposoConfirmado,Base):
    pass


class Pruebas(unittest.TestCase):
    def test_aislado(self):
        self.assertEqual(Simulado().nueva_imagen(0,True),(False,False))

    def test_giro(self):
        self.assertEqual(Simulado().nueva_imagen(0,False),(False,True))

    def test_votos(self):
        p=Simulado()
        r=[p.nueva_imagen(i*100000000,x)[0] for i,x in enumerate([1,0,0,0,1,1])]
        self.assertEqual(r,[False,False,False,False,True,True])

    def test_hueco(self):
        v=Votos()
        v.paso(0,True)
        self.assertFalse(v.paso(150000001,True))

    def test_caducado(self):
        v=Votos()
        for i in range(5):
            v.paso(i*100000000,i==0)
        self.assertFalse(v.paso(500000000,True))

    def test_calibracion(self):
        f=Path(__file__).with_name('imu_piloto.yaml')
        # Git puede convertir finales de línea en Windows.
        self.assertEqual(hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()[:10],'acf04b3928')

    def test_archivo(self):
        f=io.BytesIO()
        img=np.arange(480*640,dtype=np.uint8).reshape(480,640)
        list(grabar([('imu',1,np.ones(3),np.zeros(3)),('imagen',2,img)],f))
        f.seek(0)
        a,b=list(leer(f))
        self.assertEqual(a[:2],('imu',1))
        np.testing.assert_array_equal(img,b[2])

    def test_csv(self):
        with TemporaryDirectory() as d:
            a,b=[Path(d)/i for i in ('a','b')]
            for ruta in (a,b):
                (ruta/'tramo_000').mkdir(parents=True)
                (ruta/'tramo_000/vio_trayectoria.csv').write_text('1,2,3\n')
            self.assertEqual(comprobar(a,b),1)
            (b/'tramo_000/vio_trayectoria.csv').write_text('1,2,4\n')
            with self.assertRaises(ValueError):
                comprobar(a,b)

    def test_reversion_simulada(self):
        with TemporaryDirectory() as d:
            previo=Path(d)/'v4.conf'
            previo.write_text(s.v4.MARCA)
            with patch.object(s.v4,'DESTINO',previo),patch.object(s,'DESTINO',Path(d)/'v5.conf'), \
                 patch.object(s,'comando',return_value='python -m pi5_v4 --vivo'), \
                 patch.object(s.sv,'consultar',return_value=str(s.sv.RAIZ)), \
                 patch.object(s.subprocess,'run'),patch.object(s.sv,'admin') as admin, \
                 patch.object(s.v4,'recargar',side_effect=[RuntimeError(),None]) as rec:
                with self.assertRaises(RuntimeError):
                    s.cambiar(True)
                self.assertEqual([x.args[0] for x in rec.call_args_list],['pi5_v5','pi5_v4'])
                self.assertEqual(admin.call_args.args,('rm','--',s.DESTINO))

    def test_exportar(self):
        import zipfile
        from .exportar import exportar
        with TemporaryDirectory() as d:
            ruta=Path(d)
            for n in ('estado.csv','ejecucion.json','resumen.json','huecos.csv','entrada.ab43'):
                (ruta/n).touch()
            with zipfile.ZipFile(exportar(ruta)) as z:
                self.assertNotIn('entrada.ab43',z.namelist())
                self.assertIn('estado.csv',z.namelist())
