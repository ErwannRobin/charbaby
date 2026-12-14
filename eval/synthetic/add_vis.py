"""Re-run the generator into a temp dir (same seed => same GT verts and renders) to obtain per-camera GT vertex visibility, then store it as gt_vis.npz next to gt_head.npz."""
import json, subprocess, sys, pathlib, shutil, numpy as np
root = pathlib.Path(__file__).resolve().parents[2]; BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
for s in map(int, sys.argv[1:]):
    d = root/f"eval/synthetic_gt/gt_{s}"; tmp = root/f"out/vis_tmp_{s}"; tmp.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(d/"cfg.json")); cfg["out_dir"] = str(tmp); json.dump(cfg, open(tmp/"cfg.json", "w"))
    p = subprocess.run([BLENDER, "-b", "--python", str(root/"eval/synthetic/blender_synth.py"), "--", str(tmp/"cfg.json")], capture_output=True, text=True)
    if "SYNTH_DONE" not in p.stdout: print(s, "FAILED", p.stdout[-800:], p.stderr[-800:]); continue
    a = np.load(d/"gt_head.npz"); b = np.load(tmp/"gt_head.npz"); same = np.abs(a["verts"] - b["verts"]).max()
    np.savez(d/"gt_vis.npz", vis=b["vis"], cam_names=b["cam_names"]); print(s, "verts max diff", float(same), "visible frac per cam", b["vis"].mean(0).round(3))
    shutil.rmtree(tmp, ignore_errors=True)
