"""46.2.2. Regulador de Y sin dependencias de cámara ni reloj de pared."""

from dataclasses import dataclass
from math import ceil, floor, isfinite, log2


@dataclass(frozen=True)
class Limites:
    t_min: int
    t_max: int
    g_min: float
    g_max: float

    def __post_init__(self):
        if not (1 <= self.t_min <= self.t_max <= 3000 and
                1 <= self.g_min <= self.g_max <= 12):
            raise ValueError("Rangos incompatibles con el perfil 46.2.3")

    @classmethod
    def desde(cls, controles, cfg):
        t = controles["ExposureTime"]
        g = controles["AnalogueGain"]
        valores = [float(x) for x in (
            t[0], t[1], g[0], g[1], cfg["exposicion_max_us"], cfg["ganancia_max"]
        )]
        if not all(map(isfinite, valores)):
            raise ValueError("Rangos no finitos")
        a, b, c, d, e, f = valores
        return cls(max(1, ceil(a)), min(3000, floor(b), floor(e)),
                   max(1., c), min(12., d, f))

    def repartir(self, t, g, paso):
        # Al aclarar, primero tiempo. Al oscurecer, primero ganancia.
        # Evitar intercambios bruscos de tiempo por ganancia en un solo frame.
        producto = t * g * 2**paso
        if paso > 0:
            t_obj = producto / g
        else:
            t_obj = min(t, producto / self.g_min)
        t_obj = min(self.t_max, max(self.t_min, round(t_obj)))
        g_obj = min(self.g_max, max(self.g_min, producto / t_obj))
        return int(t_obj), float(g_obj)


@dataclass(frozen=True)
class Decision:
    estado: str
    orden: tuple | None = None
    error_ev: float | None = None


def coincide(t, g, orden):
    # Tolerancias de cuantización iniciales. Limitar también el error relativo.
    a, b = orden
    return (abs(t - a) <= min(0.10 * a, max(36., 0.02 * a))
            and abs(g - b) <= max(0.065, 0.02 * b))


@dataclass(frozen=True)
class Perfil:
    objetivo: float
    kp: float
    entrada_ev: float
    salida_ev: float
    paso_ev: float
    paso_altas_ev: float
    fraccion_alta: float
    intervalo_ms: int
    timeout_ms: int

    def __post_init__(self):
        if not (16 < self.objetivo < 235 and 0 < self.kp <= 2
                and 0 < self.salida_ev < self.entrada_ev < 1
                and 0 < self.paso_ev <= self.paso_altas_ev <= .5
                and 0 < self.fraccion_alta <= 1
                and 200 <= self.intervalo_ms < self.timeout_ms <= 5000):
            raise ValueError("Perfil de exposición inválido")

    @classmethod
    def cargar(cls):
        from vio.config import cargar_config
        return cls(**cargar_config("exposicion"))


class Regulador:
    def __init__(self, limites, perfil=None):
        self.p = perfil if perfil is not None else Perfil.cargar()
        self.intervalo_ns = self.p.intervalo_ms * 1_000_000
        self.timeout_ns = self.p.timeout_ms * 1_000_000
        self.limites = limites
        self.anterior = self.envio = self.pendiente = None
        self.bloqueo = None
        self.sentido = self.confirmaciones = self.invalidas = 0

    def suspender(self, motivo):
        self.bloqueo = motivo
        self.pendiente = None
        return Decision(motivo)

    def paso(self, ns, t, g, y50, fraccion_alta):
        """Una llamada por captura. ns es SensorTimestamp, t está en µs."""
        if self.bloqueo:
            return Decision(self.bloqueo)
        if self.anterior is not None:
            if ns <= self.anterior:
                return self.suspender("reloj_invalido")
            if ns - self.anterior > 150_000_000:
                self.sentido = self.confirmaciones = 0
        self.anterior = ns
        if self.pendiente and ns - self.envio >= self.timeout_ns:
            return self.suspender("sin_confirmacion")
        try:
            t, g, y, alta = map(float, (t, g, y50, fraccion_alta))
        except (ValueError, TypeError, OverflowError):
            t = g = y = alta = -1.
        if not (0 < t <= 50000 and 0 < g <= 128 and 0 <= y <= 255 and 0 <= alta <= 1):
            self.invalidas += 1
            self.sentido = self.confirmaciones = 0
            if self.invalidas >= 5:
                return self.suspender("metadatos_invalidos")
            return Decision("sin_medida")
        self.invalidas = 0
        if self.pendiente:
            if not coincide(t, g, self.pendiente):
                self.confirmaciones = 0
                return Decision("espera")
            self.confirmaciones += 1
            if self.confirmaciones < 2:
                return Decision("confirmando")
            self.pendiente = None
            self.confirmaciones = 0

        error = log2(self.p.objetivo / max(1., y))
        # En contraluz no intentar aclarar si ya hay muchas luces recortadas.
        if alta >= self.p.fraccion_alta and error > 0:
            self.sentido = 0
            return Decision("contraluz", error_ev=error)
        signo = 1 if error > 0 else -1
        umbral = self.p.salida_ev if signo == self.sentido else self.p.entrada_ev
        if abs(error) <= umbral:
            self.sentido = 0
            return Decision("estable", error_ev=error)
        if self.sentido != signo:
            self.sentido = signo
            return Decision("persistencia", error_ev=error)
        if self.envio is not None and ns - self.envio < self.intervalo_ns:
            return Decision("pausa", error_ev=error)

        bajada = self.p.paso_altas_ev if alta >= self.p.fraccion_alta else self.p.paso_ev
        paso = max(-bajada, min(self.p.paso_ev, self.p.kp * error))
        orden = self.limites.repartir(t, g, paso)
        cambio = log2((orden[0] * orden[1]) / (t * g))
        if signo * cambio < .035 or coincide(t, g, orden):
            return Decision("limite", error_ev=error)
        self.pendiente, self.envio = orden, ns
        return Decision("solicitud", orden, error)