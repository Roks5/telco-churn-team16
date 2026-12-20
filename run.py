"""Исполнить проект с нуля в ядре текущего окружения и проверить результаты."""
from pathlib import Path
import os
import sys
import nbformat
from nbclient import NotebookClient

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    os.chdir(root)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    nb = nbformat.read("Churn.ipynb", as_version=4)
    nbformat.validate(nb)
    client = NotebookClient(nb, timeout=600, kernel_name="python3")
    client.execute()
    nbformat.validate(nb)
    assert all(c.execution_count for c in nb.cells if c.cell_type == "code")
    for name in ("analysis.png", "quality.png", "model.pkl"):
        assert Path(name).stat().st_size > 1000
    nbformat.write(nb, "Churn.ipynb")
    print("OK: Churn.ipynb")

