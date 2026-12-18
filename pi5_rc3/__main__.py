"""44.3.9 · Captura física limitada de RC3 en modo manual. Reutiliza la adquisición de RC2."""

import argparse
import hashlib
import json
import os
import shutil
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from pi5_ab4431.__main__ import HUELLA, tabla
from pi5_v3.__main__ import seleccionar
from pi5_v3.arranque import adaptador
from pi5_v3.sesion import procesar
from pi5_v4.nativo import cargar
from pi5_v5 import __main__ as rc2
from pi5_v5.__main__ import Enlace
from pi5_v5.archivo import grabar
from pi5_v5.vivo import Parada, eventos_en_vivo
from vio.calibracion_imu import cargar_calibracion_imu
from vio.config import cargar_config
from vio.modelo_camara import cargar_intrinsecos

from . import VERSION
from .motor import Candidata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vivo", action="store_true", required=True)
    parser.add_argument("--guardar", action="store_true", required=True)
    parser.add_argument("--limite", type=int, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--sin-video", action="store_true")
    parser.add_argument(
        "--ligero",
        action="store_true",
        default=True,
        help="Perfil fijo de la candidata",
    )
    parser.add_argument(
        "--sin-mapa",
        action="store_true",
        default=True,
        help="Perfil fijo de la candidata",
    )
    parser.add_argument("--inicio", choices=["reposo"], default="reposo")
    args = parser.parse_args()
    args.cada = 2
    args.calibracion = Path(rc2.__file__).with_name("imu_piloto.yaml")
    if args.limite < 2 or args.salida.exists():
        parser.error(
            "Se requiere un límite de al menos dos imágenes y una carpeta de salida nueva"
        )
    filas = []
    cv2.setNumThreads(1)
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = {"tipo": "vins", "inicializacion_vins": args.inicio}
    cfg["frontend"]["deteccion"]["max_puntos"] = 80
    cfg["vins"]["ventana"]["iteraciones_max"] = 2
    K, dist, tamano = cargar_intrinsecos()
    imu, cam, ext = map(cargar_config, ("imu", "camara", "camara_imu"))
    R = np.array(ext["R_i_c"], float).T
    t = -R @ np.array(ext["p_i_c_m"], float)
    td = int(ext["t_d_ns"])
    if (
        not np.allclose(R.T @ R, np.eye(3), atol=1e-4)
        or np.linalg.det(R) < 0
        or not np.isfinite(t).all()
    ):
        raise ValueError("Extrínseca inválida")
    if (
        not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.isfinite(dist).all()
    ):
        raise ValueError("Intrínsecos inválidos")
    calib = cargar_calibracion_imu(ruta=args.calibracion)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in calib) or np.any(
        calib[1] <= 0
    ):
        parser.error("Calibración inválida")
    huella = hashlib.sha256(
        args.calibracion.read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    if huella != HUELLA or td != 11372641 or not cfg["vio"]["giro_puro"]["activo"]:
        parser.error("El perfil de calibración o giro no corresponde a la candidata")
    print(VERSION, "· YAML", huella[:10], flush=True)

    print("Núcleo C++", cargar()._name, flush=True)

    def crear():
        return Candidata(K, dist, R, t, td, cfg, calib, filas=filas)

    parada = Parada()
    contadores = {}
    from captura.proceso_imu import otros_lectores_imu
    from captura.reloj import desfase_boottime_ns

    if abs(desfase_boottime_ns()) > 2_000_000:
        parser.error(
            "Diferencia entre CLOCK_BOOTTIME y MONOTONIC superior a 2 ms. Revisa los relojes antes de capturar."
        )

    otros = otros_lectores_imu(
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
            "pi5_ab43",
            "pi5_ab433",
            "pi5_ab436",
        ]
    )
    if otros:
        parser.error(
            f"Posibles lectores de IMU activos {otros}. Comprueba vio-pi. Deja el visor web activo."
        )
    if (cam["ancho"], cam["alto"]) != tamano:
        parser.error("Resolución de cámara distinta de la calibrada")
    print("Adaptador IMU", adaptador(imu["bus_i2c"]) or "sin identificar")
    fuente = eventos_en_vivo(imu, cam, cfg["vio"], contadores, parada)
    salida = args.salida
    salida.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(salida.parent).free < 1_000_000_000 + 320000 * args.limite:
        parser.error("Espacio insuficiente para la grabación")
    propia = False
    parcial = salida / "entrada.ab43.parcial"

    def eventos():
        # procesar() ya creó en exclusiva esta carpeta. No escribir en otra sesión.
        nonlocal propia
        propia = True
        seleccion = seleccionar(fuente, args.cada)
        with parcial.open("xb") as f:
            yield from grabar(seleccion, f)

    print("K", K, "t_d [ms]", td / 1e6, "inicio", args.inicio, flush=True)
    canal = Enlace(
        cfg["vio"],
        cargar_config("orientacion")["red"]["puerto"],
        contadores,
        args.vivo,
        not args.sin_video,
    )
    print("Visor local activo. Control UDP", canal.sock.getsockname(), flush=True)
    res, error = None, None
    try:
        # Cerrar explícitamente archivo, productor y canal, en ese orden.
        with (
            parada.instalar(),
            closing(canal) as enlace,
            closing(fuente),
            closing(eventos()) as datos,
        ):
            res = procesar(
                datos, crear, tamano, salida, True, False, args.limite, True, enlace
            )
            ok = res["poses"] > 0
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        cuentas = {k: v.value for k, v in contadores.items()}
        if propia:
            try:
                if res is not None:
                    res["visor"].update(
                        imagenes_enviadas=canal.fotos,
                        fallos_locales=canal.fallos,
                        sustituidas=canal.worker.omitidos if canal.worker else 0,
                    )
                    (salida / "resumen.json").write_text(json.dumps(res, indent=2))
                # El nombre definitivo indica fin por límite y cierre correcto.
                # La validez de la trayectoria se comprueba por separado.
                if (
                    error is None
                    and res is not None
                    and not parada.motivo
                    and not cuentas.get("perdidas", 0)
                    and res["imagenes_sincronizadas"] == args.limite
                ):
                    parcial.rename(salida / "entrada.ab43")
                if filas:
                    tabla(salida / "decisiones.csv", filas)
                registro = {
                    "pid": os.getpid(),
                    "fin": "error" if error else parada.motivo or "normal",
                    "error": error,
                    "archivo_parcial": parcial.exists(),
                    "adaptador": adaptador(imu["bus_i2c"]),
                    "opciones": vars(args),
                    "algoritmo": VERSION,
                    "calibracion_sha256": huella,
                    "calibracion_acc": [v.tolist() for v in calib],
                    "contadores": cuentas,
                    "K": K.tolist(),
                    "dist": dist.tolist(),
                    "extrinseca": ext,
                    "config": cfg,
                }
                (salida / "ejecucion.json").write_text(
                    json.dumps(registro, indent=2, default=str)
                )
            except Exception as fallo:
                if error is None:
                    raise
                print("Error adicional al cerrar los registros", fallo, flush=True)
    if cuentas:
        print(cuentas)
        if cuentas["errores_i2c"]:
            print(
                "Aviso I2C. Consulta huecos.csv y los reinicios antes de aceptar la sesión."
            )
        if cuentas["perdidas"]:
            raise SystemExit("Pérdida de muestras en la cola IMU")
    if not propia:
        raise SystemExit("Sesión sin datos")
    if parcial.exists():
        raise SystemExit(f"Grabación incompleta conservada en {parcial}")
    if not ok:
        raise SystemExit("Sin poses válidas o comprobación de sensores fallida")
    if res is not None:
        print("Estados", res["estados"], "Cierre", parada.motivo or "normal")
    print("Sesión terminada")


if __name__ == "__main__":
    main()
