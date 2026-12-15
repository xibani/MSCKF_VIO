"""Sincronización causal, vigilancia del seguimiento y ejecución del VINS de la etapa 37."""

from collections import deque, Counter
from contextlib import ExitStack
import csv
import json
from time import perf_counter, monotonic_ns
import numpy as np
from apps.pi_vio import paquetes_mapa
from vio.pipeline import CABECERA_POSES, linea_pose
from vio import protocolo
from .lote import LotePi
from .geometria import instalar
from .arranque import Arranque, observar


def sincronizar(eventos, td, tamano, limite_ns=30_000_000):
    """Empareja una imagen con la IMU en t_sensor + td, sin extrapolar.

    Puede llegar IMU adelantada o una imagen antes de su siguiente muestra.
    Conservamos la muestra real derecha para el intervalo siguiente.
    """
    imu = deque()
    fotos = deque()
    anterior = ultimo_t = ultima_foto = None
    for tipo, t, *datos in eventos:
        t = int(t)
        if tipo == "imu":
            if ultimo_t is not None and t <= ultimo_t:
                raise ValueError("IMU fuera de orden o repetida")
            w, a = (np.array(x, dtype=float) for x in datos)
            if w.shape != (3,) or a.shape != (3,) or not np.isfinite([w, a]).all():
                raise ValueError("Muestra IMU inválida")
            imu.append((t, w, a))
            ultimo_t = t
            if len(imu) > 6000:
                raise RuntimeError(
                    "Más de 6000 muestras sin consumir. Comprueba los relojes"
                )
        elif tipo == "imagen":
            if ultima_foto is not None and t <= ultima_foto:
                raise ValueError("Cámara fuera de orden o repetida")
            (gris,) = datos
            if gris is None or gris.shape != tamano[::-1] or gris.dtype != np.uint8:
                raise ValueError(
                    f"Imagen ilegible o incompatible con calibración {tamano}"
                )
            ultima_foto = t
            fotos.append((t, gris))
            if len(fotos) > 8:
                raise RuntimeError("Falta IMU para sincronizar la cámara")
        else:
            raise ValueError(tipo)
        while fotos and ultimo_t is not None and fotos[0][0] + td <= ultimo_t:
            tc, gris = fotos.popleft()
            objetivo = tc + td
            tramo = []
            while imu and imu[0][0] <= objetivo:
                m = imu.popleft()
                if anterior is not None and m[0] - anterior[0] > limite_ns:
                    # No integrar a través de un hueco. Empezar tras él.
                    tramo.clear()
                    yield "corte", tc, "hueco_imu"
                anterior = m
                tramo.append(m)
            if anterior is None:
                yield "omitir", tc, "sin_imu_previa"
                continue
            t0, w, a = anterior
            if t0 < objetivo:
                t1, w1, a1 = imu[0]
                if t1 - t0 > limite_ns:
                    yield "omitir", tc, "en_hueco_imu"
                    continue
                q = (objetivo - t0) / (t1 - t0)
                tramo.append((objetivo, w + q * (w1 - w), a + q * (a1 - a)))
            yield "par", tc, (tramo, gris)
    for tc, _ in fotos:
        yield "omitir", tc, "sin_imu_posterior"


class Vigilancia:
    """Umbrales iniciales para recorridos a mano. Un reposo puede carecer de 3D."""

    def __init__(self):
        self.malos = 0

    def evaluar(self, r):
        R = r["R_w_i"]
        if not all(
            np.isfinite(r[k]).all() for k in ("R_w_i", "p_w", "v_w")
        ) or not np.isfinite(r["msckf"].get("coste", 0)):
            return "no_finito"
        if (
            abs(np.linalg.det(R) - 1) > 1e-4
            or np.linalg.norm(R.T @ R - np.eye(3)) > 1e-4
        ):
            return "rotacion_invalida"
        if np.linalg.norm(r["v_w"]) > 8:
            return "velocidad_excesiva"
        self.malos = self.malos + 1 if r["frontend"]["seguidos"] < 8 else 0
        if self.malos >= 5:
            return "seguimiento_perdido"
        return "degradado" if self.malos else "ok"


def procesar(
    eventos,
    crear,
    tamano,
    salida,
    rapido=True,
    mapa=True,
    limite=None,
    vivo=False,
    enlace=None,
):
    """Cada reinicio crea otra referencia local y su propio fichero de poses."""
    salida.mkdir(parents=True, exist_ok=False)
    arranque = Arranque()
    arranques = []
    salud = dict(hueco_max_ms=0.0, intervalos_mayores_7_5ms=0)
    pipe = crear()
    td = pipe.t_d_ns
    cuenta = Counter()
    tiempos = deque(maxlen=2000)
    retardos = deque(maxlen=2000)
    n = poses = segmento = 0
    corte_usuario = None
    previo = None
    vig = Vigilancia()
    archivos = ExitStack()
    tray = None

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
        vig = Vigilancia()
        previo = None
        segmento += 1
        cuenta["reinicios"] += 1
        print("Reinicio", segmento, motivo, flush=True)

    with archivos, (salida / "estado.csv").open("w", newline="") as f, (
        salida / "huecos.csv"
    ).open("w", newline="") as h:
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
            ]
        )
        try:
            for tipo, t, datos in sincronizar(eventos, td, tamano):
                if tipo != "par":
                    log.writerow([t, t + td, segmento, datos] + [""] * 13)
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
                    log.writerow(
                        [
                            t,
                            t + td,
                            segmento,
                            "hueco_camara",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                        ]
                    )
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
                    estado = vig.evaluar(r) if r is not None else "inicio"
                except (np.linalg.LinAlgError, FloatingPointError) as error:
                    print(error)
                    estado = "error_numerico"
                if r is not None and estado in ("ok", "degradado"):
                    v = pipe.filtro.ventana
                    # Se instala una vez, después del arranque. El ajuste inicial
                    # de escala sigue siendo el original, también en modo rápido.
                    if rapido and not isinstance(v.opt, LotePi):
                        instalar(v)
                        v.opt = LotePi(pipe.cfgs["vins"], pipe.K[0, 0])
                    vivos = {fr.id for fr in v.frames}
                    pipe.grises = {k: g for k, g in pipe.grises.items() if k in vivos}
                    if estado == "ok":
                        if tray is None:
                            d = salida / f"tramo_{segmento:03}"
                            d.mkdir()
                            tray = archivos.enter_context(
                                (d / "vio_trayectoria.csv").open("w")
                            )
                            tray.write(CABECERA_POSES)
                            if mapa:
                                paquetes = archivos.enter_context(
                                    (d / "mapa.paquetes").open("wb")
                                )
                        tray.write(linea_pose(r["t_ns"], r["R_w_i"], r["p_w"]))
                        poses += 1
                        if mapa:
                            for b in paquetes_mapa(
                                r, pipe.K, pipe.dist, pipe.cfgs["vio"]["mapeo"]
                            ):
                                protocolo.escribir_paquete(paquetes, b)
                # En esta app las pistas terminadas no se exportan. KLT sólo
                # necesita la posición actual. Limitar también pistas estáticas.
                for pista in pipe.frontend.activas.values():
                    for serie in (pista.imagenes, pista.t_ns, pista.uv, pista.xy):
                        del serie[:-64]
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
                if estado == "ok":
                    tiempos.append(ms)
                    if vivo:
                        retardos.append(edad)
                motivo = estado
                if estado == "inicio":
                    motivo = getattr(pipe, "ultimo_intento", None) or "esperando_inicio"
                est = r["msckf"] if r else {}
                seg = r["frontend"]["seguidos"] if r else ""
                cuenta[motivo] += 1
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
                    ]
                )
                if estado not in ("ok", "inicio", "degradado"):
                    reiniciar(estado)
                if n % 20 == 0 or (poses == 1 and estado == "ok"):
                    f.flush()
                    if tray is not None:
                        tray.flush()
                    pos = np.round(r["p_w"], 3) if estado == "ok" else "-"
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
                if limite and n >= limite:
                    break
        except KeyboardInterrupt:
            print("Fin solicitado")
        finally:
            resumen = dict(
                visor=(
                    None
                    if enlace is None
                    else dict(
                        poses_enviadas=enlace.emitidos,
                        imagenes_enviadas=enlace.fotos,
                        fallos_locales=enlace.fallos,
                    )
                ),
                arranques=arranques,
                imu=salud,
                imagenes_sincronizadas=n,
                poses=poses,
                estados=dict(cuenta),
                muestras_tiempo=len(tiempos),
                p50_ms=float(np.median(tiempos)) if tiempos else None,
                p95_ms=float(np.percentile(tiempos, 95)) if tiempos else None,
                edad_p95_ms=float(np.percentile(retardos, 95)) if retardos else None,
                edad_final_ms=retardos[-1] if retardos else None,
                vivo=vivo,
                td_ns=td,
            )
            (salida / "resumen.json").write_text(json.dumps(resumen, indent=2))
    return resumen
