"""Contraste de geometría con la ventana de referencia y arranque sin sudo."""

import copy
from types import SimpleNamespace
import numpy as np
import pytest
from vio.estado import estado_inicial
from vio.config import cargar_config
from vins.ventana import PuntoVentana, VentanaDeslizante
from . import geometria, servicio as sv


def crear():
    v = VentanaDeslizante.__new__(VentanaDeslizante)
    v.cfg = cargar_config("vins")
    v.cfg_v = v.cfg["ventana"]
    v.R_c_i = v.R_i_c = np.eye(3)
    v.p_i_c = v.t_c_i = np.zeros(3)
    v.focal = 620
    v.frames = []
    for i in range(6):
        estado = estado_inicial(np.eye(3))
        estado.p_w[0] = i * 0.15
        v.frames.append(SimpleNamespace(id=i, estado=estado))
    v.puntos = {}
    for i in range(40):
        obs = {
            k: np.array([0.01 * i - 0.15 * k / (i * 0.1 + 2), 0.2])
            for k in range(i % 6 + 1)
        }
        v.puntos[i] = PuntoVentana(i, 0, obs[0].copy(), None, obs)
    v.puntos[1].obs[1] = v.puntos[1].obs[0].copy()
    v.puntos[2].obs[1][0] += 1
    return v


def test_geometria():
    v = crear()
    w = copy.deepcopy(v)
    geometria.instalar(w)
    assert v._triangular_pendientes() == w._triangular_pendientes()
    for i, p in v.puntos.items():
        q = w.puntos[i]
        if p.theta is not None:
            np.testing.assert_allclose(q.theta, p.theta, atol=1e-10)
        else:
            assert q.theta is None
    for a in (v, w):
        a.puntos[5].obs[3][0] += 0.15
        a.puntos[4].theta[0] += 0.3
        a.puntos[3].theta[2] *= -1
    n, x = v._rechazar_atipicos()
    m, y = w._rechazar_atipicos()
    assert n == m and n >= 3
    np.testing.assert_allclose(x, y, atol=1e-8)
    assert {i: list(p.obs) for i, p in v.puntos.items()} == {
        i: list(p.obs) for i, p in w.puntos.items()
    }


@pytest.mark.parametrize("estado", ["enabled", "disabled", "ausente"])
def test_unidades(estado):
    anterior = dict.fromkeys(sv.UNIDADES, estado)
    archivos = sv.generar(anterior, "pi5_v3")
    assert len(archivos) == (3 if estado == "ausente" else 1)
    assert "ExecStart=\nExecStart=" in archivos[sv.AJUSTE]
    assert "-m pi5_v3 --vivo --inicio reposo --ligero --cada 2" in archivos[sv.AJUSTE]
    assert "-m pi5_visor " in sv.generar(anterior, "pi5_visor")[sv.AJUSTE]


def test_flujo():
    a = dict(p=[0, 0, 0], sin_datos_s=0.1, recibidos=1, imagenes=1)
    assert not sv.flujo(a, a)
    assert not sv.flujo(a, dict(a, recibidos=3))
    assert sv.flujo(a, dict(a, recibidos=3, imagenes=2))


def test_activacion_y_reversion(tmp_path, monkeypatch):
    # Simula el gestor de servicios. El test no invoca sudo ni toca /etc.
    monkeypatch.setattr(sv, "BASE", tmp_path)
    monkeypatch.setattr(sv, "AJUSTE", tmp_path / "v3.conf")
    monkeypatch.setattr(sv, "PY", tmp_path / "python")
    sv.PY.touch()
    monkeypatch.setattr(sv, "estado", lambda: {sv.WEB: "enabled", sv.MOTOR: "disabled"})
    monkeypatch.setattr(sv, "comprobar", lambda: None)
    monkeypatch.setattr(sv.subprocess, "run", lambda *a, **k: None)

    def consultar(*a):
        return {
            "WorkingDirectory": str(sv.RAIZ),
            "User": sv.USUARIO,
            "ExecStart": "python -m pi5_v3 --vivo",
        }[a[3]]

    monkeypatch.setattr(sv, "consultar", consultar)
    llamadas = []

    def admin(*args):
        llamadas.append(args)
        if args[0] == "install":
            sv.AJUSTE.write_text(args[-2].read_text())
        if args[0] == "rm":
            assert args[-1] == sv.AJUSTE
            sv.AJUSTE.unlink()

    monkeypatch.setattr(sv, "admin", admin)
    sv.instalar("pi5_v3")
    assert ("systemctl", "enable", sv.WEB, sv.MOTOR) in llamadas
    assert ("systemctl", "restart", sv.MOTOR) in llamadas
    sv.restaurar()
    assert ("systemctl", "disable", sv.MOTOR) in llamadas
    assert ("systemctl", "disable", sv.WEB) not in llamadas
    assert not sv.AJUSTE.exists()
