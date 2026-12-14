"""Create N synthetic ground-truth subjects (seeds >= 1000 are never used for tuning)."""
import json, subprocess, sys, pathlib
root = pathlib.Path(__file__).resolve().parents[2]
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
src = root/"runs/vela_marr"
cams = json.load(open(src/"02_face/cameras.json"))
slim = {k: {a: v[a] for a in ("K", "R", "t", "width", "height", "kind")} for k, v in cams.items()}
def jitter_cams(cm, seed):
    """Independent random cameras per subject: orbit yaw/pitch/roll jitter about the head, distance, focal and principal point, so no
    method's canonical-camera heuristic can match them by construction."""
    import numpy as np
    rng = np.random.default_rng(seed + 7); h = np.array([0, -0.06, 1.6]); out = {}
    def rz(a): c, s_ = np.cos(a), np.sin(a); return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    for k, v in cm.items():
        K, R, t = np.array(v["K"]), np.array(v["R"]), np.array(v["t"]); c = -R.T @ t
        yaw = np.radians(rng.uniform(-9, 9)); pitch = np.radians(rng.uniform(-6, 6)); sd = np.exp(rng.normal(0, 0.14))
        off = rz(yaw) @ (c - h); off[2] += np.tan(pitch) * np.linalg.norm(off[:2]); c2 = h + off * sd
        fwd = (h - c2) / np.linalg.norm(h - c2); right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
        roll = np.radians(rng.uniform(-3, 3)); right, down = right * np.cos(roll) + down * np.sin(roll), down * np.cos(roll) - right * np.sin(roll)
        R2 = np.stack([right, down, fwd]); t2 = -R2 @ c2
        f2 = K[0, 0] * sd * np.exp(rng.normal(0, 0.12)); K2 = np.array([[f2, 0, 1024 + rng.uniform(-40, 40)], [0, f2, 1024 + rng.uniform(-40, 40)], [0, 0, 1.0]])
        out[k] = dict(v, K=K2.tolist(), R=R2.tolist(), t=t2.tolist())
    return out


def make(seed, scale=2048/1254):
    out = root/f"eval/synthetic_gt/gt_{seed}"; out.mkdir(parents=True, exist_ok=True)
    cm = {}
    for k, v in slim.items():
        s = 2048 / max(v["width"], v["height"]); K = [[x * s for x in r] for r in v["K"]]; K[2][2] = 1.0
        cm[k] = dict(v, K=K, width=round(v["width"]*s), height=round(v["height"]*s))
    cm = jitter_cams(cm, seed)
    cfg = dict(glb=str(src/"04_hair/character_final.glb"), seed=seed, out_dir=str(out), cameras=cm)
    (out/"cfg.json").write_text(json.dumps(cfg))
    p = subprocess.run([BLENDER, "-b", "--python", str(root/"eval/synthetic/blender_synth.py"), "--", str(out/"cfg.json")], capture_output=True, text=True)
    ok = "SYNTH_DONE" in p.stdout
    if not ok: print(p.stdout[-1500:], p.stderr[-1500:])
    json.dump(cm, open(out/"cameras_gt.json", "w"))
    return ok
if __name__ == "__main__":
    for s in map(int, sys.argv[1:] or [1001, 1002, 1003, 1004, 1005]): print(s, make(s))
