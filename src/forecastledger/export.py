"""`core.py` is written from the notebook cells that start with `# shared:`. This keeps the two from drifting apart."""
import json
import re
from pathlib import Path

NOTE = '"""Shared code, exported from the notebook cells that start with # shared:. Edit it in the notebook, then run: python -m forecastledger export-core."""\n'


def core_text(notebook):
    cells = ["".join(c["source"]) for c in json.loads(Path(notebook).read_text(encoding="utf8"))["cells"] if c["cell_type"] == "code"]
    shared = [text.strip() for text in cells if text.startswith("# shared:")]
    return NOTE + "\n\n".join(re.sub(r"^# shared: (.*)", r"# \1", text) for text in shared) + "\n"


def core_matches(root):
    root = Path(root)
    return (root / "src" / "forecastledger" / "core.py").read_text(encoding="utf8") == core_text(root / "ForecastLedger.ipynb")


def export_core(root):
    root = Path(root)
    (root / "src" / "forecastledger" / "core.py").write_text(core_text(root / "ForecastLedger.ipynb"), encoding="utf8", newline="\n")
