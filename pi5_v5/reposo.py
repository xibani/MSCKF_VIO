"""Confirmación causal de reposo a 10 Hz. Cada segmento tiene su propio historial."""
from collections import deque


class Votos:
    def __init__(self):
        self.historial = deque(maxlen=4)

    def paso(self, t, candidato):
        h = self.historial
        if h and not 0 < t-h[-1][0] <= 150_000_000:
            h.clear()
        # Nunca imponer velocidad cero si el candidato actual es negativo.
        aceptar = candidato and any(v and t-s <= 450_000_000 for s,v in h)
        h.append((t,candidato))
        return bool(aceptar)


class ReposoConfirmado:
    """Extiende el pipeline sin alterar el prior ni el sesgo inicial de V4."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.votos = Votos()

    def nueva_imagen(self,t,gris):
        self.t_actual = int(t)
        self.candidato = False
        return super().nueva_imagen(t,gris)

    def esta_quieto(self):
        self.candidato = super().esta_quieto()
        return self.votos.paso(self.t_actual,self.candidato)

    def solo_gira(self,R):
        # El veto de reposo tampoco debe activar la ZUPT de giro como sustitución.
        if self.candidato:
            return False, {}
        return super().solo_gira(R)
