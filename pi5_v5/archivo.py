"""Formato AB43. Las imágenes ya están seleccionadas a 10 Hz."""
import struct
import numpy as np
CAB = struct.Struct("<cq")
IMU = struct.Struct("<6d")
FORMA = (480, 640)
MAGIA = b"AB43-1\n"


def grabar(eventos, f):
    f.write(MAGIA)
    for evento in eventos:
        tipo, t, *datos = evento
        if tipo == "imu":
            f.write(CAB.pack(b"I", t) + IMU.pack(*datos[0], *datos[1]))
        elif tipo == "imagen":
            gris = datos[0]
            if gris.shape != FORMA or gris.dtype != np.uint8:
                raise ValueError("Se requiere gris uint8 de 640 x 480")
            f.write(CAB.pack(b"C", t) + gris.tobytes())
        else:
            raise ValueError(tipo)
        yield evento


def leer(f):
    def bloque(n):
        b = f.read(n)
        if len(b) != n:
            raise ValueError("Captura incompleta")
        return b

    if bloque(len(MAGIA)) != MAGIA:
        raise ValueError("Formato incorrecto")
    while (b := f.read(CAB.size)):
        if len(b) != CAB.size:
            raise ValueError("Cabecera incompleta")
        tipo, t = CAB.unpack(b)
        if tipo == b"I":
            a = np.array(IMU.unpack(bloque(IMU.size)))
            yield "imu", t, a[:3], a[3:]
        elif tipo == b"C":
            yield "imagen", t, np.frombuffer(bloque(480*640), np.uint8).reshape(FORMA).copy()
        else:
            raise ValueError("Tipo desconocido")



def reproducir(ruta):
    with ruta.open('rb') as f:
        yield from leer(f)
