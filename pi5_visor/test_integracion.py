"""Simulación con las calibraciones locales y arranque visual-inercial en movimiento."""

import json
import sys
import numpy as np
from herramientas.grabar_simulacion import guardar_grabacion_sintetica
from herramientas.comparar_trayectoria import alinear
from vio.modelo_camara import cargar_intrinsecos
from vio.config import cargar_config
from vio.pipeline import leer_poses
from .__main__ import main


def test_arranque_y_escala(tmp_path, monkeypatch):
    cfg = cargar_config("simulador")["vio"]
    cfg["trayectoria"]["duracion_s"] = 10.0
    K, dist, tamano = cargar_intrinsecos()
    fuente = tmp_path / "fuente"
    fuente.mkdir()
    guardar_grabacion_sintetica(
        fuente,
        cfg,
        K,
        tamano,
        cargar_config("camara_imu"),
        np.random.default_rng(cfg["semilla"]),
        dist=dist,
    )
    # El simulador produce valores físicos, sin la deformación de tu MPU real.
    base = ["pi5_vins", "--grabacion", str(fuente), "--sin-calibracion-acc"]
    monkeypatch.setattr(sys, "argv", base + ["--comprobar", "--limite", "50"])
    main()
    out = tmp_path / "resultado"
    monkeypatch.setattr(
        sys, "argv", base + ["--ligero", "--cada", "2", "--salida", str(out)]
    )
    main()
    res = json.loads((out / "resumen.json").read_text())
    assert res["poses"] >= 20 and not res["estados"].get("reinicios")
    t, p, R = leer_poses(out / "tramo_000/vio_trayectoria.csv")
    v, _ = alinear(t, p, R, *leer_poses(fuente / "verdad.csv"))
    rmse = np.sqrt(np.mean(np.sum((p - v) ** 2, axis=1)))
    print("RMSE sin reescalar [m]", rmse)
    assert rmse < 0.15
    assert (out / "tramo_000/mapa.paquetes").stat().st_size > 0


def test_entrada_vivo_simulada(monkeypatch):
    """Ejecuta el CLI y el hilo sin tocar I²C. Incluye la calibración real del YAML."""
    from captura import proceso_imu, reloj
    from vio.calibracion_imu import cargar_calibracion_imu
    from . import __main__ as app

    sesgo, escala = cargar_calibracion_imu()

    def simular(imu, cam, vio, contadores):
        rng = np.random.default_rng(42)
        gris = rng.integers(0, 256, (cam["alto"], cam["ancho"]), np.uint8)
        for k in range(101):
            yield "imu", 5_000_000 * k, np.zeros(3), sesgo + np.array(
                [0.0, 0.0, 9.81]
            ) * escala
            if k % 10 == 0:
                yield "imagen", 5_000_000 * k, gris

    monkeypatch.setattr(app, "eventos_en_vivo", simular)
    monkeypatch.setattr(proceso_imu, "avisar_si_hay_otro_lector", lambda _: False)
    monkeypatch.setattr(reloj, "desfase_boottime_ns", lambda: 0)
    monkeypatch.setattr(
        sys, "argv", ["pi5_vins", "--vivo", "--comprobar", "--limite", "10"]
    )
    main()
