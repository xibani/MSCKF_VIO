"""Ejercicios sin GPIO ni cámara. Todas las llamadas a systemd son simuladas."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
from . import p09_segura as s


class Supervisor(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.r=Path(d.name)/'p09'

    def test_sin_imagen(self):
        cmd=[sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)']
        self.assertEqual(s.vigilar(cmd,self.r,lambda:False,inicio=.4,gracia=.1),'sin_inicio')

    def test_bloqueo_posterior(self):
        self.r.mkdir()
        (self.r/'entrada.ab43').write_bytes(bytes(s.UMBRAL))
        cmd=[sys.executable,'-c','import time;time.sleep(30)']
        self.assertEqual(s.vigilar(cmd,self.r,lambda:False,pausa=.1,gracia=.1),'interrumpida')

    def test_cancelacion(self):
        with patch.object(s,'vigilar',return_value='cancelado') as v:
            self.assertEqual(s.capturar(self.r,lambda:False),130)
            v.assert_called_once()

    def test_un_reintento(self):
        def falso(*_):
            self.r.mkdir()
            return 'sin_inicio'
        with patch.object(s,'vigilar',side_effect=falso) as v,patch.object(s.time,'sleep'):
            self.assertEqual(s.capturar(self.r,lambda:False),1)
            self.assertEqual(v.call_count,2)
            self.assertTrue(self.r.with_name('p09_sin_inicio').exists())

    def test_recuperar(self):
        with patch.object(s.sp,'check_output',return_value='active'),patch.object(s.sp,'run') as r,patch.object(s.time,'sleep'),patch.object(s,'capturar',side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                s.sesion(self.r,lambda:False)
            self.assertIn(['sudo','systemctl','start','vio-pi'],[x.args[0] for x in r.call_args_list])

    def test_no_arrancar_servicio_previamente_parado(self):
        with patch.object(s.sp,'check_output',return_value='inactive'),patch.object(s.sp,'run') as r,patch.object(s.time,'sleep'),patch.object(s,'capturar',return_value=0):
            s.sesion(self.r,lambda:False)
            r.assert_not_called()

    def test_resumen_parcial(self):
        self.r.mkdir()
        (self.r/'resumen.json').write_text(json.dumps(dict(imagenes_sincronizadas=5,poses=4)))
        self.assertFalse(s.completa(self.r))
