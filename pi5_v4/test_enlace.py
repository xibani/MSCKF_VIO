"""Prueba la interfaz con el servidor original por HTTP y UDP locales."""

import socket
import time
import threading
import json
from urllib.request import urlopen, Request
from contextlib import ExitStack, closing
from types import SimpleNamespace
import cv2
import numpy as np
from apps import visor_web as web
from vio.config import cargar_config
from .enlace import Enlace
from pi5_v3.sesion import procesar
from tests.test_vins_estimador import grabacion_corta, K
from .motor import PipelineV4 as PipelineVio
from apps.pi_vio import eventos_grabacion


def test_http_y_udp():
    estado = web.EstadoCompartido()
    fin = threading.Event()

    def lanzar(f, *args):
        t = threading.Thread(target=f, args=args, daemon=True)
        t.start()
        return t

    with ExitStack() as pila:

        def receptor(funcion):
            s = pila.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            s.bind(("127.0.0.1", 0))
            s.settimeout(0.1)
            lanzar(funcion, s, estado, fin)
            return s.getsockname()[1]

        cfg = cargar_config("vio")
        cfg["control"]["puerto"] = 0
        cfg["vista"]["puerto"] = receptor(web.bucle_imagenes)
        e = pila.enter_context(closing(Enlace(cfg, receptor(web.bucle_udp), {}, True)))

        class HTTP(web.ManejadorHTTP):
            pass

        HTTP.estado = estado
        HTTP.puerto_control = e.sock.getsockname()[1]
        server = pila.enter_context(web.ThreadingHTTPServer(("127.0.0.1", 0), HTTP))
        lanzar(server.serve_forever)
        pila.callback(server.shutdown)
        pila.callback(fin.set)
        base = "http://127.0.0.1:" + str(server.server_port)
        pipe = SimpleNamespace(frontend=SimpleNamespace(ids=[], activas={}), t_d_ns=0)
        r = dict(
            t_ns=100,
            R_w_i=np.eye(3),
            p_w=np.array([0.6, 0.1, 0.2]),
            msckf={"quieto": True},
        )
        e.publicar(100, np.zeros((480, 640), np.uint8), pipe, r, "ok", 0, 40)
        for _ in range(100):
            if estado.imagenes and estado.trayectoria:
                break
            time.sleep(0.01)
        assert estado.imagenes and estado.trayectoria
        with urlopen(base + "/eventos", timeout=3) as f:
            mensaje = json.loads(f.readline().decode().split("data:")[1])
            np.testing.assert_allclose(mensaje["p"], r["p_w"])
        with urlopen(base + "/foto", timeout=3) as f:
            assert cv2.imdecode(np.frombuffer(f.read(), np.uint8), 1).shape == (
                480,
                640,
                3,
            )
        e.limpiar()
        for _ in range(100):
            if not estado.trayectoria:
                break
            time.sleep(0.01)
        assert not estado.trayectoria
        with urlopen(Request(base + "/reiniciar", data=b""), timeout=3) as f:
            assert json.load(f)["ok"]
        assert e.nueva_prueba() and not e.nueva_prueba()


def test_boton_nuevo_tramo(grabacion_corta, tmp_path):
    carpeta, s = grabacion_corta
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = dict(tipo="vins", inicializacion_vins="reposo")
    cfg["vio"]["control"]["puerto"] = 0

    def crear():
        return PipelineVio(K, np.zeros(5), s["R_c_i"], s["t_c_i"], 0, cfg)

    with closing(Enlace(cfg["vio"], 5005, {}, False)) as e:
        paquetes = []

        def capturar(paquete, destino):
            paquetes.append(paquete[0])
            return True

        e.enviar = capturar

        def dos():
            for paso in range(2):
                if paso:
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                        sock.sendto(b"reiniciar", e.sock.getsockname())
                for tipo, t, *datos in eventos_grabacion(carpeta, 0):
                    if t >= 2800000000:
                        break
                    yield tipo, t + paso * 2800000000, *datos

        d = tmp_path / "sesion"
        info = procesar(dos(), crear, (640, 480), d, enlace=e)
        assert info["estados"]["boton"] == 1
        assert paquetes.count(2) == info["poses"] > 20
        assert paquetes.count(3) > 10
        assert len(list(d.glob("tramo_*/vio_trayectoria.csv"))) == 2
