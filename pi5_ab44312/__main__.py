"""44.3.12 · Una sola reproducción histórica con la regla de 44.3.11."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pi5_ab4431.__main__ import HUELLA, tabla
from pi5_ab4432.comun import TRAY
from pi5_ab4434.ensayo import leer_referencia
from pi5_ab44311.admision import Ensayo
from pi5_rc3 import verificar
from pi5_rc3.comun import archivo, comprobar_destino, diagnostico, reproducir


class Historica(Ensayo):
    """Identificar también las pistas ya presentes antes de triangular."""

    def preparar(self):
        super().preparar()
        if self.filtro is None or not self.filtro.inicializado:
            return
        v = self.filtro.ventana
        if getattr(self, "_observada", None) is v:
            return
        self._observada = v
        decision = v._triangular_pendientes

        def registrar():
            existentes = {p.id for p in v.puntos.values() if p.theta is not None}
            r = decision()
            activos = [
                p for p in v.puntos.values() if p.theta is not None and len(p.obs) >= 2
            ]
            if len(activos) == 1:
                p = activos[0]
                self._dato = {
                    "id_unico": int(p.id),
                    "id_ancla": int(p.ancla),
                    "existia": int(p.id in existentes),
                    "vistas": len(p.obs),
                }
            return r

        v._triangular_pendientes = registrar

    def nueva_imagen(self, t, gris):
        self._dato = {}
        r = super().nueva_imagen(t, gris)
        if r is not None:
            self.registro[-1].update(self._dato)
        return r


def evaluar(filas, real, ref, relojes):
    if [(f["sensor_ns"], f["imu_ns"]) for f in filas] != relojes:
        raise ValueError("Desalineación de cámara o IMU respecto a la referencia")
    eventos = []
    for i, f in enumerate(filas):
        previo = int(i > 0 and filas[i - 1]["giro_puro"] == 1)
        if f.get("aplazada"):
            if (
                not previo
                or f["puntos_3d"]
                or f["factores_visuales"]
                or not f["max_px"] > f["limite_px"]
            ):
                raise ValueError("Aplazamiento incoherente")
            causa = "aplazada"
        elif f["puntos_3d"] == 1:
            if "id_unico" not in f:
                raise ValueError("Falta la identidad del único punto")
            if f["existia"]:
                causa = "ya_triangulada"
            elif "pista" not in f or f["pista"] != f["id_unico"]:
                raise ValueError("Falta el diagnóstico de alta")
            elif not previo:
                causa = "sin_giro_previo"
            elif f["max_px"] <= f["limite_px"]:
                causa = "residuo_admitido"
            else:
                raise ValueError("Punto aislado sin decisión válida")
        else:
            continue
        eventos.append({"imagen": i + 1, **f, "previo": previo, "motivo": causa})
    cambios = [k for k in ref if real.get(k) != ref[k]]
    n = sum(e["motivo"] == "aplazada" for e in eventos)
    if n:
        estado = "INTERVENCIÓN · revisar trayectoria"
    elif cambios:
        estado = "DIFERENCIA SIN INTERVENCIÓN"
    else:
        estado = "EQUIVALENTE · sin intervención"
    return {"estado": estado, "diferencias": cambios, "aplazamientos": n}, eventos


def analizar(ruta, destino):
    comprobar_destino(destino)
    c = leer_referencia(ruta)
    banco = json.loads(Path(verificar.__file__).with_name("controles.json").read_text())
    control = banco.get(str(c["inicio"]))
    if (
        not control
        or control["referencia_sha256"] != c["sha"]
        or control["calibracion_sha256"] != HUELLA
    ):
        raise ValueError("La toma o la calibración no pertenece al banco de RC3")
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "variante"
        res, filas = reproducir(ruta, out, Historica)
        actual = diagnostico(out, res, filas)
        ref = control["esperado"]
        meta, eventos = evaluar(filas, actual, ref, c["relojes"])
        meta.update(
            etapa="44.3.12",
            prueba=control["prueba"],
            esperado=ref,
            observado=actual,
            referencia_sha256=c["sha"],
            ventanas_con_giro_previo=[e["imagen"] for e in eventos if e["previo"]],
        )
        if eventos:
            tabla(out / "pistas.csv", eventos)
        else:
            (out / "pistas.csv").write_text("imagen,previo,motivo\n")
        archivo(
            destino,
            meta,
            {
                k: out / k
                for k in (
                    TRAY,
                    "estado.csv",
                    "decisiones.csv",
                    "pistas.csv",
                    "huecos.csv",
                )
            },
        )
        print(meta["prueba"], meta["estado"])
        for e in eventos:
            if e["previo"]:
                print(
                    "Imagen",
                    e["imagen"],
                    e["motivo"],
                    "· pista",
                    e.get("id_unico", e.get("pista")),
                )
        if meta["diferencias"] and not meta["aplazamientos"]:
            raise ValueError("Conserva el ZIP. Hay discrepancias sin aplazamientos")
        return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", required=True, type=Path)
    args = p.parse_args()
    try:
        analizar(args.sesion, args.salida)
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        p.exit(1, f"Sin equivalencia verificada. {exc}\n")
