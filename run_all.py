"""Run every numbered script in order."""
import runpy
from pathlib import Path

for script in sorted((Path(__file__).parent / "scripts").glob("[0-9]*.py")):
    print(f"== {script.name}")
    runpy.run_path(str(script), run_name="__main__")