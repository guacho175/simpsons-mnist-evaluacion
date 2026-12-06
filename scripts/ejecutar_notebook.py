"""Ejecuta el notebook de la EVA 1 localmente y guarda una copia con salidas."""
import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parents[1]


def registrar_celda(cell, cell_index):
    if cell.cell_type == "code":
        primera_linea = cell.source.splitlines()[0] if cell.source.splitlines() else ""
        print(f"Ejecutando celda {cell_index}: {primera_linea[:90]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("salida", type=Path, help="Ruta para el notebook ejecutado")
    parser.add_argument(
        "--notebook", type=Path, default=RAIZ / "EVA1_Simpsons_MNIST.ipynb",
        help="Notebook que se desea ejecutar",
    )
    args = parser.parse_args()
    if args.salida.exists() or args.salida.resolve() == args.notebook.resolve():
        parser.error("Selecciona una ruta nueva para el notebook ejecutado.")
    notebook = nbformat.read(args.notebook, as_version=4)
    cliente = NotebookClient(
        notebook,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(RAIZ)}},
        on_cell_start=registrar_celda,
    )
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    try:
        cliente.execute()
    finally:
        args.salida.write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")
        print(f"Salidas guardadas en {args.salida}", flush=True)


if __name__ == "__main__":
    main()
