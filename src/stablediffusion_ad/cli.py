from pathlib import Path
from .io import read_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../project/
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

def main() -> int:
    read_config("CONFIG_PATH")
    return 0
