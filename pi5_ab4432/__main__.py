"""44.3.2. Una reproducción experimental ZARU frente a la trayectoria archivada."""

import argparse
from pathlib import Path

from .comun import ejecutar_zaru


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sesion", type=Path)
    p.add_argument("--salida", type=Path, required=True)
    args = p.parse_args()
    try:
        ejecutar_zaru(args.sesion, args.salida)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Sin comparación válida. {exc}\n")


if __name__ == "__main__":
    main()
