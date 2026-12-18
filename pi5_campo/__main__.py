"""VIO en vivo con el visor habitual. Arranca en reposo y termina con Ctrl+C."""

import argparse
import hashlib
import json
from collections import deque
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from captura.proceso_imu import otros_lectores_imu
from captura.reloj import desfase_boottime_ns
from pi5_ab4431.__main__ import HUELLA
from pi5_ab44311.admision import Ensayo
from pi5_v3.__main__ import seleccionar
from pi5_v3.sesion import procesar
from pi5_v4.enlace import Enlace as VideoV4
from pi5_v4.nativo import cargar
from pi5_v5 import __main__ as rc2
from pi5_v5.vivo import Parada, eventos_en_vivo
from vio.calibracion_imu import cargar_calibracion_imu
from vio.config import cargar_config
from vio.modelo_camara import cargar_intrinsecos

from . import VERSION


class Visor(rc2.Enlace):
    def codificar(self, segmento, tc, gris, frontend, lineas):
        lineas[0] = lineas[0].replace("VINS V4", "V5 CAMPO")
        VideoV4.codificar(self, segmento, tc, gris, frontend, lineas)

    def publicar(self, tc, gris, pipe, resultado, estado, segmento, ms):
        if estado == "ok" and not getattr(pipe, "listo_campo", False):
            pipe.listo_campo = True
            print("Seguimiento activo. Ya puedes moverte.", flush=True)
        super().publicar(tc, gris, pipe, resultado, estado, segmento, ms)


def preparar():
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = {"tipo": "vins", "inicializacion_vins": "reposo"}
    cfg["frontend"]["deteccion"]["max_puntos"] = 80
    cfg["vins"]["ventana"]["iteraciones_max"] = 2
    K, dist, tamano = cargar_intrinsecos()
    imu, cam, ext = map(cargar_config, ("imu", "camara", "camara_imu"))
    R = np.array(ext["R_i_c"], float).T
    t = -R @ np.array(ext["p_i_c_m"], float)
    td = int(ext["t_d_ns"])
    yaml = Path(rc2.__file__).with_name("imu_piloto.yaml")
    if (
        hashlib.sha256(yaml.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != HUELLA
        or td != 11372641
    ):
        raise ValueError("La calibración no coincide con la de RC3")
    calib = cargar_calibracion_imu(ruta=yaml)
    if (
        not np.allclose(R.T @ R, np.eye(3), atol=1e-4)
        or np.linalg.det(R) < 0
        or not np.isfinite(t).all()
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.isfinite(dist).all()
        or any(v.shape != (3,) or not np.isfinite(v).all() for v in calib)
        or np.any(calib[1] <= 0)
        or (cam["ancho"], cam["alto"]) != tamano
    ):
        raise ValueError("Calibración o resolución de cámara incompatible")
    if not cfg["vio"]["giro_puro"]["activo"]:
        raise ValueError("La configuración de giro no coincide con RC3")

    def crear():
        # Cada reinicio recibe un detector y un historial nuevos. Solo se conserva
        # la última fila auxiliar, sin acumular las imágenes ni las decisiones.
        return Ensayo(K, dist, R, t, td, cfg, calib, filas=deque(maxlen=1))

    return cfg["vio"], imu, cam, tamano, crear


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--salida",
        type=Path,
        help="Directorio nuevo. Por defecto datos/campo_FECHA_HORA",
    )
    args = parser.parse_args()
    salida = args.salida or Path("datos") / datetime.now().strftime(
        "campo_%Y%m%d_%H%M%S_%f"
    )
    if salida.exists():
        parser.error(
            "La carpeta ya existe. Omite --salida para usar otra automáticamente."
        )
    cv2.setNumThreads(1)
    cfg, imu, cam, tamano, crear = preparar()
    lectores = otros_lectores_imu(
        imu["lectores"]
        + [
            "pi5_vins",
            "pi5_vins_v2",
            "pi5_arranque",
            "pi5_visor",
            "pi5_v3",
            "pi5_v4",
            "pi5_v5",
            "pi5_rc3",
            "pi5_campo",
            "pi5_ab43",
            "pi5_ab433",
            "pi5_ab436",
        ]
    )
    if lectores:
        parser.error(
            f"Otro proceso está usando la IMU {lectores}. Comprueba vio-pi y deja activo el visor web."
        )
    if abs(desfase_boottime_ns()) > 2_000_000:
        parser.error("Los relojes de cámara e IMU difieren más de 2 ms.")
    cargar()
    print(VERSION, flush=True)
    parada = Parada()
    contadores = {}
    visor = Visor(
        cfg, cargar_config("orientacion")["red"]["puerto"], contadores, True, True
    )
    with (
        parada.instalar(),
        closing(visor),
        closing(eventos_en_vivo(imu, cam, cfg, contadores, parada)) as fuente,
    ):
        print(
            "Mantén la placa quieta hasta ver «Seguimiento activo». Ctrl+C para terminar.",
            flush=True,
        )
        print("Visor V5 CAMPO · Salida", salida, flush=True)
        res = procesar(
            seleccionar(fuente, 2),
            crear,
            tamano,
            salida,
            rapido=True,
            mapa=False,
            limite=None,
            vivo=True,
            enlace=visor,
        )
    cuentas = {k: v.value for k, v in contadores.items()}
    res["visor"].update(
        imagenes_enviadas=visor.fotos,
        fallos_locales=visor.fallos,
        sustituidas=visor.worker.omitidos if visor.worker else 0,
    )
    res.update(algoritmo=VERSION, cierre=parada.motivo or "normal", contadores=cuentas)
    (salida / "resumen.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    estados = res["estados"]
    print(
        "Poses",
        res["poses"],
        "· reinicios",
        estados.get("reinicios", 0),
        "· por botón",
        estados.get("boton", 0),
        "· errores I2C",
        cuentas.get("errores_i2c", 0),
        "· pérdidas IMU",
        cuentas.get("perdidas", 0),
    )
    print("Sesión terminada ·", salida, flush=True)
    if cuentas.get("perdidas", 0):
        raise SystemExit("Hubo pérdidas en la cola IMU.")
    if not res["poses"] and not parada.motivo:
        raise SystemExit("Sin poses válidas.")


if __name__ == "__main__":
    main()
