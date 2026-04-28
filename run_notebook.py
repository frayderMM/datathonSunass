"""
run_notebook.py
Ejecuta todas las celdas de un notebook .ipynb y guarda el resultado.

Uso:
    python run_notebook.py pipeline_no_supervisado.ipynb
    python run_notebook.py pipeline_series_tiempo_v2.ipynb --timeout 300
    python run_notebook.py mi_notebook.ipynb --output resultado.ipynb --no-save
"""

import sys
import os
import time
import argparse
import traceback
import subprocess

# -----------------------------------------------------------------------
# Dependencias opcionales — se instalan si faltan
# -----------------------------------------------------------------------

def _ensure(package: str, import_name: str = None) -> None:
    name = import_name or package
    try:
        __import__(name)
    except ImportError:
        print(f"[setup] instalando {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package, "-q"])


_ensure("nbformat")
_ensure("nbconvert")

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor, CellExecutionError


# -----------------------------------------------------------------------
# Colores para terminal (funciona en Windows 10+ y Linux/Mac)
# -----------------------------------------------------------------------

class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    CYAN   = "\033[96m"
    GRAY   = "\033[90m"


def _color(text: str, color: str) -> str:
    return f"{color}{text}{C.RESET}"


# -----------------------------------------------------------------------
# Utilidades
# -----------------------------------------------------------------------

def _cell_preview(source: str, max_chars: int = 80) -> str:
    first_line = source.strip().splitlines()[0] if source.strip() else "(celda vacia)"
    if len(first_line) > max_chars:
        first_line = first_line[:max_chars] + "..."
    return first_line


def _fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s"


def _bar(current: int, total: int, width: int = 30) -> str:
    filled = int(width * current / total)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


# -----------------------------------------------------------------------
# Ejecucion del notebook
# -----------------------------------------------------------------------

def run_notebook(
    notebook_path: str,
    output_path: str = None,
    timeout: int = 600,
    kernel_name: str = "python3",
    save_output: bool = True,
    stop_on_error: bool = False,
) -> dict:
    """
    Ejecuta todas las celdas de un notebook y guarda el resultado.

    Parametros
    ----------
    notebook_path : str
        Ruta al archivo .ipynb a ejecutar.
    output_path : str, optional
        Ruta donde guardar el notebook ejecutado.
        Por defecto: <nombre>_ejecutado.ipynb en el mismo directorio.
    timeout : int
        Segundos maximos por celda antes de cancelarla (default: 600).
    kernel_name : str
        Nombre del kernel de Jupyter a usar (default: 'python3').
    save_output : bool
        Si True, guarda el notebook con las salidas.
    stop_on_error : bool
        Si True, detiene la ejecucion al primer error.

    Retorna
    -------
    dict con: total, exitosas, fallidas, omitidas, tiempo_total
    """

    # --- Verificar que el archivo existe ---
    if not os.path.isfile(notebook_path):
        print(_color(f"[error] archivo no encontrado: {notebook_path}", C.RED))
        sys.exit(1)

    # --- Ruta de salida ---
    if output_path is None:
        base, _ = os.path.splitext(notebook_path)
        output_path = base + "_ejecutado.ipynb"

    # --- Cargar notebook ---
    print()
    print(_color("=" * 60, C.BOLD))
    print(_color(f"  EJECUTANDO: {os.path.basename(notebook_path)}", C.BOLD))
    print(_color("=" * 60, C.BOLD))
    print()

    with open(notebook_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    celdas_codigo = [c for c in nb.cells if c.cell_type == "code"]
    total = len(celdas_codigo)
    print(f"  Celdas de codigo : {total}")
    print(f"  Timeout por celda: {_fmt_time(timeout)}")
    print(f"  Kernel           : {kernel_name}")
    print(f"  Guardar salida   : {'si' if save_output else 'no'}")
    if save_output:
        print(f"  Archivo salida   : {output_path}")
    print()

    # --- Ejecutar ---
    ep = ExecutePreprocessor(
        timeout=timeout,
        kernel_name=kernel_name,
        allow_errors=not stop_on_error,
    )

    t_inicio_total = time.time()
    resultados = []
    celda_global = 0

    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue

        celda_global += 1
        src = cell.source.strip()

        if not src:
            resultados.append({"celda": celda_global, "estado": "omitida", "tiempo": 0.0})
            continue

        preview = _cell_preview(src)
        pbar = _bar(celda_global - 1, total)
        print(f"  {pbar} [{celda_global:>2}/{total}]  {_color(preview, C.GRAY)}")

        t0 = time.time()
        estado = "ok"
        error_msg = None

        try:
            ep.preprocess_cell(cell, {"metadata": {"path": os.path.dirname(notebook_path) or "."}}, i)
        except CellExecutionError as exc:
            estado = "error"
            error_msg = str(exc).splitlines()[-1] if str(exc) else "Error desconocido"
        except Exception as exc:
            estado = "error"
            error_msg = repr(exc)

        t1 = time.time()
        elapsed = t1 - t0

        if estado == "ok":
            tag = _color("OK", C.GREEN)
        else:
            tag = _color("FALLO", C.RED)

        print(f"  {' ' * 34}{tag}  {_fmt_time(elapsed)}")

        if error_msg:
            print(_color(f"    -> {error_msg}", C.RED))
            if stop_on_error:
                print()
                print(_color("[detenido] stop_on_error=True", C.YELLOW))
                break

        resultados.append({
            "celda"  : celda_global,
            "preview": preview,
            "estado" : estado,
            "tiempo" : elapsed,
        })

    t_total = time.time() - t_inicio_total

    # --- Resumen ---
    exitosas = sum(1 for r in resultados if r["estado"] == "ok")
    fallidas = sum(1 for r in resultados if r["estado"] == "error")
    omitidas = sum(1 for r in resultados if r["estado"] == "omitida")

    print()
    print(_color("=" * 60, C.BOLD))
    print(_color("  RESUMEN", C.BOLD))
    print(_color("=" * 60, C.BOLD))
    print(f"  Total celdas   : {total}")
    print(f"  {_color('Exitosas', C.GREEN)}       : {exitosas}")
    print(f"  {_color('Fallidas', C.RED)}       : {fallidas}")
    print(f"  {_color('Omitidas', C.GRAY)}       : {omitidas}")
    print(f"  Tiempo total   : {_fmt_time(t_total)}")

    if fallidas:
        print()
        print(_color("  Celdas con error:", C.RED))
        for r in resultados:
            if r["estado"] == "error":
                print(f"    Celda {r['celda']:>2}: {r.get('preview', '')}")
    print()

    # --- Guardar notebook con salidas ---
    if save_output:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(_color(f"  Notebook guardado: {output_path}", C.CYAN))
        print()

    if fallidas == 0:
        print(_color("  Ejecucion completada sin errores.", C.GREEN))
    else:
        print(_color(f"  Ejecucion completada con {fallidas} error(es).", C.YELLOW))
    print()

    return {
        "total"       : total,
        "exitosas"    : exitosas,
        "fallidas"    : fallidas,
        "omitidas"    : omitidas,
        "tiempo_total": t_total,
        "resultados"  : resultados,
    }


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta todas las celdas de un notebook .ipynb",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "notebook",
        help="Ruta al archivo .ipynb a ejecutar",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Ruta del notebook de salida (default: <nombre>_ejecutado.ipynb)",
    )
    parser.add_argument(
        "--timeout", "-t",
        type=int,
        default=600,
        help="Segundos maximos por celda (default: 600)",
    )
    parser.add_argument(
        "--kernel", "-k",
        default="python3",
        help="Nombre del kernel Jupyter (default: python3)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="No guardar el notebook ejecutado",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Detener al primer error en lugar de continuar",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------
# Punto de entrada
# -----------------------------------------------------------------------

if __name__ == "__main__":
    # Activar colores ANSI en Windows
    if sys.platform == "win32":
        os.system("color")

    args = _parse_args()

    result = run_notebook(
        notebook_path  = args.notebook,
        output_path    = args.output,
        timeout        = args.timeout,
        kernel_name    = args.kernel,
        save_output    = not args.no_save,
        stop_on_error  = args.stop_on_error,
    )

    sys.exit(0 if result["fallidas"] == 0 else 1)
