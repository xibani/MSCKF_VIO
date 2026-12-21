"""Sesión V5 sin mapa. Comparte sincronización, arranque y controles con CAMPO."""

import csv
import json
from collections import Counter, deque
from contextlib import ExitStack
from time import monotonic_ns, perf_counter

import numpy as np

from pi5_v3.arranque import Arranque, observar
from pi5_v3.sesion import Vigilancia, sincronizar
from vio.pipeline import CABECERA_POSES, linea_pose

from .continuidad import CON_XYZ, SIN_XYZ, Continuidad


def procesar(
    eventos, crear, tamano, salida, vivo=False, enlace=None, continuidad=False
):
    """Cada reinicio crea otra referencia local y su propio fichero de poses."""
    salida.mkdir(parents=True, exist_ok=False)
    arranque = Arranque()
    arranques = []
    salud = {"hueco_max_ms": 0.0, "intervalos_mayores_7_5ms": 0}
    pipe = crear()
    td = pipe.t_d_ns
    cuenta = Counter()
    tiempos = deque(maxlen=2000)
    retardos = deque(maxlen=2000)
    n = poses = segmento = 0
    corte_usuario = None
    previo = None
    vig = Continuidad() if continuidad else Vigilancia()
    archivos = ExitStack()
    tray = None
    max_sin_apoyo_ns = 0
    recuperaciones = 0
    tramos_inciertos = set()
    anterior_estado = None

    if enlace is not None:
        enlace.limpiar()

    def reiniciar(motivo):
        nonlocal pipe, vig, segmento, tray, previo, arranque
        if enlace is not None and motivo != "nueva_prueba":
            enlace.limpiar()
        arranque = Arranque()
        archivos.close()
        tray = None
        pipe = crear()
        vig = Continuidad() if continuidad else Vigilancia()
        previo = None
        segmento += 1
        cuenta["reinicios"] += 1
        print("Reinicio", segmento, motivo, flush=True)

    with (
        archivos,
        (salida / "estado.csv").open("w", newline="") as f,
        (salida / "huecos.csv").open("w", newline="") as h,
    ):
        eventos = observar(eventos, csv.writer(h), salud)
        # Mantener el fichero abierto también tras cerrar los de un tramo.
        log = csv.writer(f)
        log.writerow(
            [
                "sensor_ns",
                "imu_ns",
                "segmento",
                "estado",
                "seguidos",
                "puntos_ventana",
                "ms",
                "grises",
                "iteraciones",
                "coste",
                "sigma_rel_escala",
                "edad_ms",
                "imu_ms",
                "klt_ms",
                "estimador_mapa_ms",
                "visor_ms",
                "quieto",
                "y_media",
                "y_desv",
                "nuevos",
                "perdidos_klt",
                "rechazados_ransac",
                "giro_puro",
                "giro_atenuado",
                "zaru_nueva",
                "aplazada",
                "origen_incierto",
            ]
        )
        try:
            for tipo, t, datos in sincronizar(eventos, td, tamano):
                if tipo != "par":
                    log.writerow([t, t + td, segmento, datos] + [""] * 23)
                    cuenta[datos] += 1
                    if tipo == "corte":
                        reiniciar(datos)
                    continue
                muestras, gris = datos
                if enlace is not None and enlace.nueva_prueba():
                    # El servidor ya ha vaciado la pantalla. Descartar también
                    # el retraso acumulado previo a pulsar el botón.
                    reiniciar("nueva_prueba")
                    cuenta["boton"] += 1
                    corte_usuario = monotonic_ns() if vivo else t + td
                if corte_usuario is not None:
                    if t + td < corte_usuario:
                        continue
                    muestras = [m for m in muestras if m[0] >= corte_usuario]
                    corte_usuario = None
                inicio = perf_counter()
                n += 1
                if previo is not None and t - previo > 500_000_000:
                    log.writerow([t, t + td, segmento, "hueco_camara"] + [""] * 23)
                    cuenta["hueco_camara"] += 1
                    reiniciar("hueco_camara")
                    # Descartar la historia anterior a la interrupción.
                    muestras = muestras[-1:]
                previo = t
                r = None
                try:
                    info = arranque.entregar(pipe, muestras)
                    if info is not None:
                        info["segmento"] = segmento
                        arranques.append(info)
                    r = pipe.nueva_imagen(t, gris)
                    if info is not None and r is not None:
                        info["z_primera_mm"] = 1000 * float(r["p_w"][2])
                        print("Arranque", info, flush=True)
                    if r is None:
                        estado = "inicio"
                    elif continuidad:
                        previas = vig.recuperaciones
                        estado = vig.evaluar(r, pipe.frontend, gris.shape)
                        recuperaciones += vig.recuperaciones - previas
                        max_sin_apoyo_ns = max(max_sin_apoyo_ns, vig.max_sin_apoyo_ns)
                        if vig.incierto:
                            tramos_inciertos.add(segmento)
                    else:
                        estado = vig.evaluar(r)
                except (np.linalg.LinAlgError, FloatingPointError) as error:
                    print(error)
                    estado = "error_numerico"
                if r is not None and estado in CON_XYZ + SIN_XYZ:
                    v = pipe.filtro.ventana
                    vivos = {fr.id for fr in v.frames}
                    pipe.grises = {k: g for k, g in pipe.grises.items() if k in vivos}
                    if estado in CON_XYZ:
                        if tray is None:
                            d = salida / f"tramo_{segmento:03}"
                            d.mkdir()
                            tray = archivos.enter_context(
                                (d / "vio_trayectoria.csv").open("w")
                            )
                            tray.write(CABECERA_POSES)
                        tray.write(linea_pose(r["t_ns"], r["R_w_i"], r["p_w"]))
                        poses += 1
                # En esta app las pistas terminadas no se exportan. KLT sólo
                # necesita la posición actual. Limitar también pistas estáticas.
                for pista in pipe.frontend.activas.values():
                    for serie in (pista.imagenes, pista.t_ns, pista.uv, pista.xy):
                        del serie[:-64]
                # Medidas sobre la imagen original. No modificar la entrada a KLT.
                muestra = gris[::8, ::8]
                y_media, y_desv = float(muestra.mean()), float(muestra.std())
                if continuidad and estado != anterior_estado and estado != "inicio":
                    print("Seguimiento", estado, "· tramo", segmento, flush=True)
                anterior_estado = estado
                previo_visor = perf_counter()
                if enlace is not None:
                    enlace.publicar(
                        t,
                        gris,
                        pipe,
                        r,
                        estado,
                        segmento,
                        1000 * (perf_counter() - inicio),
                    )
                ms = 1000 * (perf_counter() - inicio)
                # La edad incluye la espera en captura y cola. Se mide con
                # el reloj de la IMU, exclusivamente durante una sesión real.
                edad = (monotonic_ns() - t - td) / 1e6 if vivo else None
                if estado in CON_XYZ:
                    tiempos.append(ms)
                    if vivo:
                        retardos.append(edad)
                motivo = estado
                if estado == "inicio":
                    motivo = getattr(pipe, "ultimo_intento", None) or "esperando_inicio"
                est = r["msckf"] if r else {}
                seg = r["frontend"]["seguidos"] if r else ""
                cuenta[motivo] += 1
                fe = r["frontend"] if r else {}
                fila = pipe.filas[-1] if r is not None and pipe.filas else {}
                log.writerow(
                    [
                        t,
                        t + td,
                        segmento,
                        motivo,
                        seg,
                        est.get("usadas", ""),
                        round(ms, 3),
                        len(pipe.grises),
                        est.get("iteraciones", ""),
                        est.get("coste", ""),
                        est.get("escala_incertidumbre", ""),
                        round(edad, 2) if vivo else "",
                        *(
                            [
                                round(r["tiempos_ms"][k], 3)
                                for k in ("imu", "frontend", "msckf")
                            ]
                            if r
                            else [""] * 3
                        ),
                        round(ms - 1000 * (previo_visor - inicio), 3),
                        int(est["quieto"]) if r else "",
                        round(y_media, 2),
                        round(y_desv, 2),
                        fe.get("nuevos", ""),
                        fe.get("perdidos_klt", ""),
                        fe.get("rechazados_ransac", ""),
                        fila.get("giro_puro", ""),
                        fila.get("giro_atenuado", ""),
                        fila.get("zaru_nueva", ""),
                        fila.get("aplazada", 0) if r else "",
                        int(segmento in tramos_inciertos),
                    ]
                )
                if estado not in CON_XYZ + SIN_XYZ + ("inicio",):
                    reiniciar(estado)
                if n % 20 == 0 or (poses == 1 and estado in CON_XYZ):
                    f.flush()
                    if tray is not None:
                        tray.flush()
                    pos = np.round(r["p_w"], 3) if estado in CON_XYZ else "-"
                    print(
                        n,
                        motivo,
                        "p [m]",
                        pos,
                        "ms",
                        round(ms, 1),
                        f"edad {edad:.0f} ms" if vivo else "",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print("Fin solicitado")
        finally:
            resumen = {
                "visor": (
                    None
                    if enlace is None
                    else {
                        "poses_enviadas": enlace.emitidos,
                        "imagenes_enviadas": enlace.fotos,
                        "fallos_locales": enlace.fallos,
                    }
                ),
                "arranques": arranques,
                "imu": salud,
                "imagenes_sincronizadas": n,
                "poses": poses,
                "estados": dict(cuenta),
                "muestras_tiempo": len(tiempos),
                "p50_ms": float(np.median(tiempos)) if tiempos else None,
                "p95_ms": float(np.percentile(tiempos, 95)) if tiempos else None,
                "edad_p95_ms": float(np.percentile(retardos, 95)) if retardos else None,
                "edad_final_ms": retardos[-1] if retardos else None,
                "vivo": vivo,
                "td_ns": td,
                "continuidad": continuidad,
                "recuperaciones": recuperaciones if continuidad else None,
                "max_interrupcion_ms": max_sin_apoyo_ns / 1e6 if continuidad else None,
                "tramos_origen_incierto": sorted(tramos_inciertos),
                "poses_locales": cuenta.get("local", 0),
            }
            (salida / "resumen.json").write_text(json.dumps(resumen, indent=2))
    return resumen
