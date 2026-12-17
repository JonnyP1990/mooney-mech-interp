import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'symmetric_task'))
sys.path.insert(0, str(HERE))
