"""Fast GPU directional-field OCF proxy matrix (2748x2748) calibrated to exact OCF scale."""
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\data\siclink\raw_data\participant_package_en\participant_package_en")
from src.ocf.ocf_cuda import blur, directional_fields, sum_directions


def build_ocf_proxy(bin_pics: np.ndarray, out_path: str, device: str = "cuda:0"):
    t0 = time.time()
    N = len(bin_pics)
    with torch.inference_mode():
        P_all = F.pad(torch.as_tensor(bin_pics, dtype=torch.float32, device=device), (32,) * 4)  # (N,128,128)
        sigs_d, sigs_e = [], []
        sl = slice(16, 112)
        for sig in (1, 2, 4):
            Ds, Es = [], []
            for s in range(0, N, 256):
                d = directional_fields(P_all[s:s + 256], sig)
                e = blur(sum_directions(d.square()), 2).clamp_min_(0)
                Ds.append(F.avg_pool2d(d[:, :, sl, sl], 2).half())
                Es.append(F.avg_pool2d(e[:, None, sl, sl], 2)[:, 0].half())
            d_all = torch.cat(Ds, 0).float()  # (N,4,48,48)
            e_all = torch.cat(Es, 0).float()  # (N,48,48)
            # total energy per scale
            ea = e_all.flatten(1).sum(1)
            sigs_d.append(d_all.flatten(1))
            sigs_e.append(ea)
        D_all = torch.cat(sigs_d, dim=1)  # (N, 3*4*48*48)
        # normalize each directional map to unit L2 for dot-product similarity, then scale by total energy geometric mean
        Dn = D_all / D_all.norm(dim=1, keepdim=True).clamp_min(1e-8)
        dot = Dn @ Dn.T  # in [0,1], measures directional contour overlap
        ea = torch.cat(sigs_e)  # scalar proxy of glyph mass (we use average energy scale since OCF normalizes union)
        # Compute raw OCF-like score: dot normalized; clip diagonal to 100
        raw = (dot * 100.0).cpu().numpy()
    np.save(out_path, raw.astype(np.float32))
    print(f"Saved proxy matrix {out_path} in {time.time() - t0:.1f}s", flush=True)
    # Calibrate with exact OCF on 200 random pairs via isolated subprocess
    from ocf_helper import exact_ocf
    rng = np.random.default_rng(0)
    pairs = [(int(a), int(b)) for a, b in zip(rng.integers(0, N, 200), rng.integers(0, N, 200))]
    pp = np.stack([bin_pics[a] for a, b in pairs])
    tt = np.stack([bin_pics[b] for a, b in pairs])
    ex = exact_ocf(pp, tt)
    pr = np.array([raw[a, b] for a, b in pairs])
    coef = np.polyfit(pr, ex, 1)
    corr = np.corrcoef(pr, ex)[0, 1]
    print(f"Proxy vs exact OCF corr={corr:.4f}, linear fit a={coef[0]:.4f} b={coef[1]:.3f}", flush=True)
    raw_cal = np.clip(coef[0] * raw + coef[1], 0.0, 100.0).astype(np.float32)
    np.fill_diagonal(raw_cal, 100.0)
    np.save(out_path, raw_cal)
    print(f"Saved calibrated proxy matrix, diag=100, min={raw_cal.min():.2f}, max={raw_cal.max():.2f}", flush=True)


if __name__ == "__main__":
    pics = np.load(r"D:\data\siclink\raw_data\siclink_chinese_character_decoding_dataset\train\pictures.npz")["images"]
    bin_pics = (pics >= 128).astype(np.float32)
    build_ocf_proxy(bin_pics, r"D:\data\siclink\work\cache\ocf_fast_proxy_2748.npy")
