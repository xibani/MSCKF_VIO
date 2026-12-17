"""VINS V5 con visor local en vivo. En grabaciones, habilitar con --visor."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from contextlib import closing, nullcontext
from pi5_v4.enlace import Enlace
from apps.pi_vio import terminar_con_sigterm
from datetime import datetime
import json
from pathlib import Path


import cv2
import numpy as np
from apps.pi_vio import eventos_grabacion, eventos_en_vivo
from vio.config import cargar_config
from vio.calibracion_imu import cargar_calibracion_imu
from vio.modelo_camara import cargar_intrinsecos
from pi5_v3.sesion import procesar
from pi5_v3.arranque import adaptador


from pi5_v3.__main__ import desacoplar, seleccionar, comprobar
from pi5_v4.nativo import cargar
from pi5_v4.motor import PipelineV4
from .reposo import ReposoConfirmado
from .archivo import reproducir, grabar
import hashlib
import shutil


class PipelineV5(ReposoConfirmado, PipelineV4):
    """Motor de V4 con el detector de la etapa 43.4."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fuente = parser.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--vivo", action="store_true")
    fuente.add_argument("--grabacion", type=Path)
    fuente.add_argument("--ab43", type=Path, help="Fichero entrada.ab43 a 10 Hz")
    parser.add_argument("--guardar", action="store_true", help="Grabar solo en ensayo limitado")
    parser.add_argument("--calibracion", type=Path, default=Path(__file__).with_name("imu_piloto.yaml"))
    parser.add_argument("--salida", type=Path)
    parser.add_argument(
        "--comprobar", action="store_true", help="Solo sensores en reposo"
    )
    parser.add_argument(
        "--inicio", choices=["reposo", "visual_inercial"], default="reposo"
    )

    parser.add_argument(
        "--ligero", action="store_true", help="80 puntos y 2 iteraciones de ventana"
    )

    parser.add_argument("--sin-mapa", action="store_true")

    parser.add_argument("--limite", type=int, help="Imágenes sincronizadas")
    parser.add_argument(
        "--visor", action="store_true", help="Activar también al reproducir"
    )
    parser.add_argument("--sin-video", action="store_true", help="Solo enviar poses")
    args = parser.parse_args()
    args.cada = 1 if args.ab43 else 2
    if args.guardar and (not args.vivo or args.comprobar or not args.limite):
        parser.error("--guardar requiere --vivo y --limite en una sesión de estimación")
    if args.limite is not None and args.limite < 2:
        parser.error("El límite mínimo es 2")
    cv2.setNumThreads(1)
    cfg = {
        n: cargar_config(n)
        for n in ("vio", "frontend", "msckf", "triangulacion", "vins")
    }
    cfg["vio"]["estimador"] = dict(tipo="vins", inicializacion_vins=args.inicio)
    if args.ligero:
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
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in calib) or np.any(calib[1]<=0):
        parser.error("Calibración inválida")
    huella = hashlib.sha256(args.calibracion.read_bytes()).hexdigest()
    print("V5 · ZUPT 2/5 · YAML", huella[:10], flush=True)

    if not args.comprobar:
        print("Núcleo C++", cargar()._name, flush=True)

    def crear():
        clase = PipelineV5
        return clase(K, dist, R, t, td, cfg, calib)

    contadores = {}
    if args.vivo:
        from captura.proceso_imu import avisar_si_hay_otro_lector
        from captura.reloj import desfase_boottime_ns

        if abs(desfase_boottime_ns()) > 2_000_000:
            parser.error(
                "Diferencia entre CLOCK_BOOTTIME y MONOTONIC superior a 2 ms. Revisa los relojes antes de capturar."
            )

        if avisar_si_hay_otro_lector(
            imu["lectores"]
            + [
                "pi5_vins",
                "pi5_vins_v2",
                "pi5_arranque",
                "pi5_visor",
                "pi5_v3",
                "pi5_v4", "pi5_v5", "pi5_ab43", "pi5_ab433", "pi5_ab436",
            ]
        ):
            raise SystemExit(2)
        if (cam["ancho"], cam["alto"]) != tamano:
            parser.error("Resolución de cámara distinta de la calibrada")
        print("Adaptador IMU", adaptador(imu["bus_i2c"]) or "sin identificar")
        fuente = desacoplar(eventos_en_vivo(imu, cam, cfg["vio"], contadores))
    elif args.ab43:
        fuente = reproducir(args.ab43)
    else:
        fuente = eventos_grabacion(args.grabacion, max(td, 0) + 50_000_000)
    salida = args.salida or Path("datos") / datetime.now().strftime(
        "vins_v5_%Y%m%d_%H%M%S_%f"
    )
    if args.guardar:
        # procesar() crea salida. El archivo se abre al consumir el primer evento.
        salida.parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(salida.parent).free < 1_000_000_000 + 320000*args.limite:
            parser.error("Espacio insuficiente para la grabación")
    def eventos():
        seleccion = seleccionar(fuente, args.cada)
        if args.guardar:
            with (salida/"entrada.ab43").open("xb") as f:
                yield from grabar(seleccion,f)
        else:
            yield from seleccion
    print("K", K, "t_d [ms]", td / 1e6, "inicio", args.inicio, flush=True)
    activo = (args.vivo or args.visor) and not args.comprobar
    if activo:
        canal = Enlace(
            cfg["vio"],
            cargar_config("orientacion")["red"]["puerto"],
            contadores,
            args.vivo,
            not args.sin_video,
        )
        print("Visor local activo. Control UDP", canal.sock.getsockname(), flush=True)
    with closing(fuente), closing(canal) if activo else nullcontext() as enlace:
        if args.comprobar:
            ok = comprobar(fuente, tamano, calib, imu, cam, args.limite or 120)
        else:
            print("Salida", salida, flush=True)
            res = procesar(
                eventos(),
                crear,
                tamano,
                salida,
                True,
                not args.sin_mapa,
                args.limite,
                args.vivo,
                enlace,
            )
            print(res)
            ok = res["poses"] > 0
    if activo:
        # El hilo ya ha terminado y las cifras incluyen el último JPEG.
        res["visor"].update(
            imagenes_enviadas=canal.fotos,
            fallos_locales=canal.fallos,
            sustituidas=canal.worker.omitidos if canal.worker else 0,
        )
        (salida / "resumen.json").write_text(json.dumps(res, indent=2))
    cuentas = {k: v.value for k, v in contadores.items()}
    if cuentas:
        print(cuentas)
        ok = ok and not any(cuentas.values())
    if not args.comprobar:
        (salida / "ejecucion.json").write_text(
            json.dumps(
                dict(
                    adaptador=adaptador(imu["bus_i2c"]) if args.vivo else None,
                    opciones=vars(args),
                    algoritmo="V5 2/5, b_a inicial cero",
                    calibracion_sha256=huella,
                    calibracion_acc=[v.tolist() for v in calib],
                    contadores=cuentas,
                    K=K.tolist(),
                    dist=dist.tolist(),
                    extrinseca=ext,
                    config=cfg,
                ),
                indent=2,
                default=str,
            )
        )
    if not ok:
        raise SystemExit("Revisa los sensores, el estado y la inicialización")
    print("Comprobación superada" if args.comprobar else "Sesión terminada")


if __name__ == "__main__":
    terminar_con_sigterm()
    main()
