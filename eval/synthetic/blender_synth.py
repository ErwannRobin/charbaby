"""Blender: import glb, apply a smooth seeded head warp to every mesh, dump GT mesh, render views at known cameras.
Run: blender -b --python blender_synth.py -- cfg.json"""
import sys, json, numpy as np, bpy
from pathlib import Path
from mathutils import Matrix, Vector
cfg = json.load(open(sys.argv[sys.argv.index("--") + 1]))
out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=cfg["glb"])
rng = np.random.default_rng(cfg["seed"])
HEAD_Z = 1.42
# --- smooth warp (world space, Z up) ---
base = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
bv = np.array([base.matrix_world @ v.co for v in base.data.vertices])
hd = bv[bv[:, 2] > 1.5]; face_pts = hd[hd[:, 1] < np.median(hd[:, 1])]       # front-of-face surface points
centres = face_pts[rng.integers(0, len(face_pts), cfg.get("n_rbf", 14))]
sig = rng.uniform(0.025, 0.06, len(centres)); amp = rng.normal(0, cfg.get("amp_mm", 4.0) / 1000, (len(centres), 3))
scale = 1 + rng.normal(0, 0.02, 3)
hc = np.array([0, bv[:, 1].mean(), 1.6])
def warp(P):
    d = np.zeros_like(P)
    for c, s, a in zip(centres, sig, amp):
        d += np.exp(-((P - c) ** 2).sum(1) / (2 * s * s))[:, None] * a
    w = np.clip((P[:, 2] - HEAD_Z) / 0.08, 0, 1); w = w * w * (3 - 2 * w)      # smoothstep fade into neck/body
    Q = P + (d + (P - hc) * (scale - 1)) * w[:, None]
    return Q
for o in bpy.data.objects:
    if o.type != "MESH": continue
    M = o.matrix_world
    P = np.array([M @ v.co for v in o.data.vertices]); Q = warp(P)
    Mi = M.inverted()
    for v, q in zip(o.data.vertices, Q): v.co = Mi @ Vector(q)
    # Objects with shape keys are evaluated from the KEY BLOCKS, not from mesh.vertices: without this the render shows the UNWARPED mesh
    # (this bug made every earlier GT disagree with its renders). Shift every key block by the same local displacement.
    if o.data.shape_keys:
        D = np.array([(Mi.to_3x3() @ Vector(q - p))[:] for p, q in zip(P, Q)])
        for kb in o.data.shape_keys.key_blocks:
            co = np.empty(len(kb.data) * 3, np.float32); kb.data.foreach_get("co", co); co = co.reshape(-1, 3) + D; kb.data.foreach_set("co", co.ravel())
    o.data.update()
# GT = the EVALUATED mesh (what the renderer sees), at rest pose
dg = bpy.context.evaluated_depsgraph_get(); ev = base.evaluated_get(dg); em = ev.to_mesh()
gt_v = np.array([base.matrix_world @ v.co for v in em.vertices]); em.calc_loop_triangles()
gt_f = np.array([t.vertices[:] for t in em.loop_triangles]); ev.to_mesh_clear()
np.savez(out / "gt_head.npz", verts=gt_v, faces=gt_f)   # rewritten at the end with per-camera vertex visibility
# --- lighting ---
sc = bpy.context.scene
w = bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes["Background"]; bg.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1); bg.inputs["Strength"].default_value = 0.35
hc = Vector((0, float(gt_v[:, 1].mean()), 1.6))
for name, off, e, size in (("Key", (0.55, -0.8, 0.35), 18.0, 0.65), ("Fill", (-0.65, -0.65, 0.12), 7.0, 0.85)):
    ld = bpy.data.lights.new(name, "AREA"); ld.energy = e; ld.size = size
    lo = bpy.data.objects.new(name, ld); sc.collection.objects.link(lo)
    lo.location = hc + Vector(off); lo.rotation_euler = (hc - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
sc.render.engine = "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
sc.render.film_transparent = True
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
cd = bpy.data.cameras.new("C"); co = bpy.data.objects.new("C", cd); sc.collection.objects.link(co); sc.camera = co
for name, c in cfg["cameras"].items():
    K, R, t = (np.array(c[k], float) for k in ("K", "R", "t")); W, H = c["width"], c["height"]
    Rc = R.T; tc = -Rc @ t; mat = np.eye(4); mat[:3, :3] = Rc @ np.diag([1, -1, -1]); mat[:3, 3] = tc
    co.matrix_world = Matrix(mat.tolist())
    cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0; cd.lens = float(K[0, 0] * 36.0 / W)
    cd.shift_x = float((W / 2 - K[0, 2]) / W); cd.shift_y = float((K[1, 2] - H / 2) / W)
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.filepath = str(out / f"{name}.png"); bpy.ops.render.render(write_still=True)
# --- per-camera GT vertex visibility: ray cast against EVERY object (eyes, teeth, tongue, hair occlude the body surface) ---
dg = bpy.context.evaluated_depsgraph_get(); vis = np.zeros((len(gt_v), len(cfg["cameras"])), bool)
for ci, (name, c) in enumerate(cfg["cameras"].items()):
    R = np.array(c["R"], float); t = np.array(c["t"], float); cpos = -R.T @ t
    for vi, v in enumerate(gt_v):
        d = v - cpos; dist = np.linalg.norm(d)
        hit, loc, nrm_, idx, ob, mat = bpy.context.scene.ray_cast(dg, Vector(cpos), Vector(d / dist), distance=dist + 0.01)
        vis[vi, ci] = bool(hit and ob.name == base.name and (np.array(loc) - v).dot(d / dist) > -0.0006 and np.linalg.norm(np.array(loc) - v) < 0.0006)
np.savez(out / "gt_head.npz", verts=gt_v, faces=gt_f, vis=vis, cam_names=np.array(list(cfg["cameras"].keys())))
print("SYNTH_DONE")
