"""Запускает Churn.ipynb с начала до конца.

python run.py          полный расчёт: сохраняет ноутбук, папку results, model.pkl и таблицы в README.md
python run.py --quick  быстрая проверка, что код работает; пишет только в results_quick
"""
from pathlib import Path
import os
import re
import sys

import nbformat
from nbclient import NotebookClient

if __name__ == "__main__":
    quick = "--quick" in sys.argv[1:]
    root = Path(__file__).resolve().parent
    os.chdir(root)
    # Ноутбук должен работать на том же Python, что и этот скрипт.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ["CHURN_QUICK"] = "1" if quick else "0"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    print("Быстрая проверка, 2 попытки на модель в каждом фолде" if quick else
          "Полный расчёт, 30 попыток на модель в каждом фолде", flush=True)
    notebook = nbformat.read("Churn.ipynb", as_version=4)
    def progress(cell, cell_index):
        if cell.cell_type == "code":
            print(f"Ячейка {cell_index + 1}/{len(notebook.cells)}", flush=True)

    NotebookClient(notebook, timeout=3 * 3600, kernel_name="python3", on_cell_start=progress).execute()
    nbformat.validate(notebook)
    if quick:
        print("Готово, код работает. Для итоговых чисел запустите run.py без --quick")
    else:
        nbformat.write(notebook, "Churn.ipynb")
        readme, summary = Path("README.md"), Path("results/summary.md").read_text(encoding="utf-8")
        text = re.sub(r"(<!-- результаты -->\n).*?(<!-- конец -->)", lambda m: m[1] + summary + m[2],
                      readme.read_text(encoding="utf-8"), flags=re.S)
        readme.write_text(text, encoding="utf-8")
        print("Готово. Теперь запустите check.py")
