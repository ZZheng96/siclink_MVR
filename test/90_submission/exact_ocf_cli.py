"""Standalone exact official OCF CLI using local vectorized src.ocf.score (isolated from port cwd)."""
import sys
import numpy as np

if __name__ == "__main__":
    inp, outp = sys.argv[1], sys.argv[2]
    d = np.load(inp)
    from src.ocf.score import score
    s = score(d["pred"], d["target"], device="cuda", batch_size=128)
    np.save(outp, np.asarray(s, dtype=np.float64))
