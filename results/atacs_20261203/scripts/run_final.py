import sys, json, shutil
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from iiot3w import config as C, supervision as SV
name, arrays, withheld = sys.argv[1], Path(sys.argv[2]), (sys.argv[3] if len(sys.argv) > 3 else "")
C.SPLIT_MODE = "wells"
if withheld:
    C.CLASS_UNOBSERVED = sorted(int(c) for c in withheld.split(","))
    C.CLASS_KNOWN_FAULT = [c for c in range(1, 10) if c not in C.CLASS_UNOBSERVED]
out = Path(sys.argv[4]) / name; out.mkdir(parents=True, exist_ok=True)
SV.run(out, print, provenance_dir=REPO / "outputs/ref_prov", arrays_dir=arrays)
