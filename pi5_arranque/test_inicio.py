"""Reproduce el calentamiento de la cámara y el residual observado."""
import numpy as np
import pytest
from .__main__ import analizar,recortar,PipelineVio,cargar_config,G


def test_corto():
    datos=[(0,), (5000000,)]
    assert recortar(datos,2)==datos


@pytest.mark.parametrize("g",[9.994406834751242,G])
def test_reposo(tmp_path,g):
    cfg={n:cargar_config(n) for n in ("vio","frontend","msckf","triangulacion","vins")}
    cfg["vio"]["estimador"]=dict(tipo="vins",inicializacion_vins="reposo")
    K=np.array([[620.,0,320],[0,620,240],[0,0,1.]])
    def crear():
        return PipelineVio(K,np.zeros(5),np.eye(3),np.zeros(3),0,cfg)
    gris=np.random.default_rng(42).integers(0,256,(480,640),np.uint8)
    def eventos():
        for i in range(681):
            yield "imu",i*5000000,np.zeros(3),np.array([0,0,g])
            if i>=560 and i%10==0:
                yield "imagen",i*5000000,gris
    r=analizar(eventos(),(640,480),0,crear,(np.zeros(3),np.ones(3)),tmp_path)
    print(r)
    assert r["original"]["espera_ms"]==800
    assert r["original"]["z_primera_mm"]==pytest.approx(320*(g-G),abs=1e-6)
    assert r["alineado"]["espera_ms"]==5
    assert abs(r["alineado"]["z_primera_mm"])<0.01
    assert r["hueco_max_ms"]==5
