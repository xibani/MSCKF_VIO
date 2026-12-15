"""Escenas controladas para validar sentido, asociación y grafo."""

from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from vio import protocolo
from vio.pipeline import leer_poses, linea_pose, CABECERA_POSES
from .cierre import corregir, cerrar


def test_brazo_y_extremos():
    I = np.eye(3)
    Q = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    a = np.array([1.0, 0, 0])
    t = np.array([0, 5, 10, 15, 20])
    p, R = corregir(
        t,
        np.tile(2 * a, (5, 1)),
        np.tile(I, (5, 1, 1)),
        [5, 15],
        [(I, a)] * 2,
        [(I, a), (Q, a)],
    )
    np.testing.assert_allclose(
        p,
        [[2, 0, 0], [2, 0, 0], [1 + 2**-0.5, 2**-0.5, 0], [1, 1, 0], [1, 1, 0]],
        atol=1e-8,
    )
    np.testing.assert_allclose(R[-1], Q, atol=1e-8)


def test_bucle_con_deriva(tmp_path):
    """El retorno observa la primera imagen. Simulamos 1 cm de deriva en el mapa."""
    rng = np.random.default_rng(16)
    gris = cv2.resize(rng.integers(0, 256, (120, 160), np.uint8), (640, 480))
    jpeg = cv2.imencode(".jpg", gris, [cv2.IMWRITE_JPEG_QUALITY, 55])[1].tobytes()
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    xy = rng.uniform([-0.45, -0.3], [0.45, 0.3], (80, 2))
    z = rng.uniform(1.0, 4.0, 80)
    with (tmp_path / "mapa.paquetes").open("wb") as mapa, (
        tmp_path / "vio_trayectoria.csv"
    ).open("w") as f:
        f.write(CABECERA_POSES)
        for i in range(12):
            p = np.array([0.01 * i / 11, 0.0, 0.0])
            kf = SimpleNamespace(
                t_ns=i * 100000000,
                indice=i,
                R_w_c=np.eye(3),
                p_w_c=p,
                xy=xy,
                z=z,
                ids=np.arange(80),
            )
            b = protocolo.empaquetar_keyframe(kf, K, np.zeros(5), (640, 480), jpeg)
            protocolo.escribir_paquete(mapa, b)
            f.write(linea_pose(kf.t_ns, np.eye(3), p))
    assert cerrar(tmp_path) == 1
    _, p, _ = leer_poses(tmp_path / "vio_corregida.csv")
    assert np.linalg.norm(p[-1]) < 0.009


def test_escala_y_cierre(tmp_path):
    from .evaluar import evaluar

    ruta = tmp_path / "poses.csv"
    with ruta.open("w") as f:
        f.write(CABECERA_POSES)
        for t, x in enumerate((0.0, 2.0, 0.2)):
            f.write(linea_pose(t, np.eye(3), np.array([x, 0.0, 0.0])))
    assert np.isclose(evaluar(ruta, 0.25)["escala_pct"], -20.0)
    assert np.isclose(evaluar(ruta, lazo=True)["cierre_pct"], 100 * 0.2 / 3.8)
