"""VINS V3 con visor local en vivo. En grabaciones, habilitar con --visor."""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from contextlib import closing, nullcontext
from .enlace import Enlace
from apps.pi_vio import terminar_con_sigterm
from datetime import datetime
import json
from pathlib import Path
from queue import Queue, Empty, Full
from threading import Event, Thread
import cv2
import numpy as np
from apps.pi_vio import eventos_grabacion, eventos_en_vivo
from vio.config import cargar_config
from vio.calibracion_imu import cargar_calibracion_imu, corregir_acelerometro
from vio.modelo_camara import cargar_intrinsecos
from vio.pipeline import PipelineVio
from .sesion import procesar
from .arranque import adaptador


def desacoplar(fuente, capacidad=240):
    """La captura sigue mientras el estimador inicializa. Nunca ocultar sobrecarga."""
    cola = Queue(capacidad)
    fin = Event()
    errores = []

    def productor():
        bloque = []
        try:
            with closing(fuente):
                for e in fuente:
                    if fin.is_set():
                        return
                    bloque.append(e)
                    if e[0] == "imagen":
                        cola.put_nowait(bloque)
                        bloque = []
                    elif len(bloque) > 6000:
                        raise RuntimeError("No llegan imágenes")
        except Full:
            errores.append(
                RuntimeError(
                    "Cola llena. Prueba --cada 3 o analiza la grabación offline"
                )
            )
        except Exception as exc:
            errores.append(exc)
        finally:
            fin.set()

    hilo = Thread(target=productor, daemon=True)
    hilo.start()
    try:
        while True:
            if errores:
                raise errores[0]
            try:
                lote = cola.get(timeout=0.25)
            except Empty:
                if fin.is_set():
                    if errores:
                        raise errores[0]
                    return
                continue
            yield from lote
    finally:
        fin.set()
        hilo.join(timeout=20)
        if hilo.is_alive():
            raise RuntimeError("No se pudo cerrar el hilo de captura")


def seleccionar(fuente, cada):
    """Reducir la tasa de imágenes manteniendo TODAS las muestras inerciales."""
    i = 0
    for e in fuente:
        if e[0] == "imagen":
            i += 1
            if (i - 1) % cada:
                continue
        yield e


def comprobar(fuente, tamano, calib, imu, cam, n):
    """Comprobación de escritorio con la placa quieta, en una escena texturada."""
    ti, tc, w, a, esquinas = [], [], [], [], []
    for tipo, t, *datos in fuente:
        if tipo == "imu":
            ti.append(t)
            w.append(datos[0])
            a.append(datos[1])
        else:
            gris = datos[0]
            if gris is None or gris.shape != tamano[::-1]:
                raise ValueError("Imagen incompatible con intrínsecos")
            tc.append(t)
            p = cv2.goodFeaturesToTrack(gris, 150, 0.01, 12)
            esquinas.append(0 if p is None else len(p))
            if len(tc) >= n:
                break
    if len(tc) < 2 or len(ti) < 2:
        raise RuntimeError("Faltan datos")
    dt, dc = np.diff(ti) / 1e9, np.diff(tc) / 1e9
    if min(dt) <= 0 or min(dc) <= 0:
        raise ValueError("Reloj no monótono")
    acc = np.array(a) if calib is None else corregir_acelerometro(np.array(a), *calib)
    valores = dict(
        imu_hz=1 / dt.mean(),
        cam_hz=1 / dc.mean(),
        hueco_imu_ms=1000 * dt.max(),
        hueco_cam_ms=1000 * dc.max(),
        g=np.linalg.norm(acc.mean(axis=0)),
        sigma_giro_dps=np.degrees(np.std(w, axis=0)).max(),
        esquinas=np.median(esquinas),
        solape_s=(min(tc[-1], ti[-1]) - max(tc[0], ti[0])) / 1e9,
    )
    print(json.dumps(valores, indent=2))
    return bool(
        abs(valores["imu_hz"] / imu["frecuencia_hz"] - 1) < 0.1
        and abs(valores["cam_hz"] / cam["fps"] - 1) < 0.1
        and valores["hueco_imu_ms"] < 30
        and valores["hueco_cam_ms"] < 250
        and abs(valores["g"] - 9.81) < 0.6
        and valores["sigma_giro_dps"] < 0.5
        and valores["esquinas"] >= 30
        and valores["solape_s"] > 0.8 * (tc[-1] - tc[0]) / 1e9
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fuente = parser.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--vivo", action="store_true")
    fuente.add_argument("--grabacion", type=Path)
    parser.add_argument("--salida", type=Path)
    parser.add_argument(
        "--comprobar", action="store_true", help="Solo sensores en reposo"
    )
    parser.add_argument(
        "--inicio", choices=["reposo", "visual_inercial"], default="visual_inercial"
    )
    parser.add_argument("--cada", type=int, choices=range(1, 6), default=1)
    parser.add_argument(
        "--ligero", action="store_true", help="80 puntos y 2 iteraciones de ventana"
    )
    parser.add_argument(
        "--original", action="store_true", help="Usar el optimizador escalar"
    )
    parser.add_argument("--sin-mapa", action="store_true")
    parser.add_argument("--sin-calibracion-acc", action="store_true")
    parser.add_argument("--limite", type=int, help="Imágenes sincronizadas")
    parser.add_argument(
        "--visor", action="store_true", help="Activar también al reproducir"
    )
    parser.add_argument("--sin-video", action="store_true", help="Solo enviar poses")
    args = parser.parse_args()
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
    calib = None if args.sin_calibracion_acc else cargar_calibracion_imu()

    def crear():
        return PipelineVio(K, dist, R, t, td, cfg, calib)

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
            + ["pi5_vins", "pi5_vins_v2", "pi5_arranque", "pi5_visor", "pi5_v3"]
        ):
            raise SystemExit(2)
        if (cam["ancho"], cam["alto"]) != tamano:
            parser.error("Resolución de cámara distinta de la calibrada")
        print("Adaptador IMU", adaptador(imu["bus_i2c"]) or "sin identificar")
        fuente = desacoplar(eventos_en_vivo(imu, cam, cfg["vio"], contadores))
    else:
        fuente = eventos_grabacion(args.grabacion, max(td, 0) + 50_000_000)
    salida = args.salida or Path("datos") / datetime.now().strftime(
        "vins_%Y%m%d_%H%M%S_%f"
    )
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
                seleccionar(fuente, args.cada),
                crear,
                tamano,
                salida,
                not args.original,
                not args.sin_mapa,
                args.limite,
                args.vivo,
                enlace,
            )
            print(res)
            ok = res["poses"] > 0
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
