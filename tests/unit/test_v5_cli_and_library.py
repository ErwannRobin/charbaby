"""Goal 33 unit tests: Headless V5 CLI subcommands (`validate`, `edit`, `bind`, `animate`, `export`, `reconstruct`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from charbaby.hair.benchmark_cli import hairbench_app
from charbaby.hair.canonical_asset_v5 import (
    CanonicalGroomV5,
    build_orthonormal_root_frames,
    save_canonical_groom_v3,
    world_curves_to_local_frames,
)
from charbaby.hair.physical_material import HairMaterialV5


def _build_uv_ellipsoid_head(n_lat: int, n_lon: int, *, rx: float, ry: float, rz: float):
    lats = np.linspace(-0.48 * np.pi, 0.48 * np.pi, n_lat)
    lons = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    verts = [[rx * np.cos(la) * np.sin(lo), -0.04 - ry * np.cos(la) * np.cos(lo), 1.58 + rz * np.sin(la)] for la in lats for lo in lons]
    i_s = len(verts); verts.append([0.0, -0.04, 1.58 - rz])
    i_n = len(verts); verts.append([0.0, -0.04, 1.58 + rz])
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j; b = i * n_lon + jn; c = (i + 1) * n_lon + jn; d = (i + 1) * n_lon + j
            faces.append([a, b, c]); faces.append([a, c, d])
    t0 = (n_lat - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([i_s, jn, j]); faces.append([i_n, t0 + j, t0 + jn])
    v = np.asarray(verts, np.float32)
    return v, np.asarray(faces, np.int32), np.ones(len(v), np.float32)


def _make_canonical_bob(G: int = 96, K: int = 8) -> CanonicalGroomV5:
    rng = np.random.default_rng(7)
    u = rng.uniform(0.08, 0.92, size=G).astype(np.float32)
    v = rng.uniform(0.12, 0.92, size=G).astype(np.float32)
    az = (u - 0.5) * 2.0 * np.pi; el = (v - 0.1) * 1.35
    hc = np.array([0.0, -0.04, 1.58], np.float32)
    norms = np.stack([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)], axis=-1).astype(np.float32)
    roots = hc[None, :] + 0.095 * norms
    t = np.linspace(0.0, 1.0, K, dtype=np.float32)[None, :, None]
    cw = roots[:, None, :] + 0.015 * norms[:, None, :] * t + np.array([0.0, 0.0, -0.13], np.float32) * t
    cw[:, 0, :] = roots
    frames = build_orthonormal_root_frames(roots, norms, hc)
    loc = world_curves_to_local_frames(cw, roots, frames)
    rlen = np.linalg.norm(cw[:, 1:, :] - cw[:, :-1, :], axis=-1).sum(axis=-1).astype(np.float32)
    return CanonicalGroomV5(
        style_name="cli_bob", archetype="draped", guide_id=np.arange(G, dtype=np.int32),
        guide_scalp_uv=np.stack([u, v], axis=-1), guide_anatomical_zone=np.ones(G, np.uint8),
        guide_primary_lock_id=(np.arange(G, dtype=np.int32) // 8), guide_part_side=np.where(u >= 0.5, 1, -1).astype(np.int8),
        guide_curves_local=loc, guide_rest_length_m=rlen, guide_diameter_um=np.full(G, 65.0, np.float32),
        guide_curvature=np.full(G, 1.0, np.float32), guide_albedo_lin=np.full((G, 3), 0.55, np.float32),
        guide_roughness=np.full(G, 0.25, np.float32), guide_sim_stiffness=np.full(G, 0.45, np.float32),
        guide_sim_damping=np.full(G, 0.18, np.float32), guide_sim_weight=np.ones(G, np.float32),
        material=HairMaterialV5(bsdf_model="CHIANG", melanin=0.08, mean_diameter_um=65.0),
    )


def test_v5_headless_cli_workflow_end_to_end(tmp_path: Path) -> None:
    """Verify full headless CLI lifecycle: validate -> edit -> bind -> animate -> export (usda & glb) -> validate binding!"""
    runner = CliRunner()
    g = _make_canonical_bob(G=96, K=8)
    asset_p = tmp_path / "bob.cbhair"
    save_canonical_groom_v3(asset_p, g)

    # 1. validate asset
    r1 = runner.invoke(hairbench_app, ["validate", "--asset", str(asset_p)])
    assert r1.exit_code == 0, r1.output
    assert json.loads(r1.output)["valid"] is True

    # 2. edit (trim + melanin)
    edited_p = tmp_path / "bob_edited.cbhair"
    r2 = runner.invoke(hairbench_app, ["edit", "--asset", str(asset_p), "--out", str(edited_p), "--trim-cm", "2.5", "--melanin", "0.75"])
    assert r2.exit_code == 0, r2.output
    assert edited_p.exists()

    # 3. bind onto novel target head mesh
    vt, ft, hwt = _build_uv_ellipsoid_head(24, 36, rx=0.085, ry=0.098, rz=0.112)
    mesh_p = tmp_path / "target_head.npz"
    np.savez(mesh_p, verts=vt, faces=ft, head_weight=hwt)
    bind_dir = tmp_path / "bound"
    r3 = runner.invoke(
        hairbench_app,
        ["bind", "--asset", str(edited_p), "--target-mesh", str(mesh_p), "--out-dir", str(bind_dir), "--character-id", "cli_target", "--n-strands", "1024"],
    )
    assert r3.exit_code == 0, r3.output
    b_res = json.loads(r3.output)
    bind_p = Path(b_res["binding"])
    assert bind_p.exists() and b_res["audit"]["max_root_error_mm"] <= 0.1

    # 4. validate bound asset + topology hash!
    r4 = runner.invoke(hairbench_app, ["validate", "--asset", str(edited_p), "--binding", str(bind_p), "--target-mesh", str(mesh_p)])
    assert r4.exit_code == 0, r4.output
    assert json.loads(r4.output)["binding"]["binding_valid"] is True

    # 5. animate
    anim_p = tmp_path / "anim.npz"
    r5 = runner.invoke(hairbench_app, ["animate", "--binding", str(bind_p), "--asset", str(edited_p), "--out-npz", str(anim_p), "--frames", "8", "--wind-ms", "4.0"])
    assert r5.exit_code == 0, r5.output
    assert anim_p.exists() and json.loads(r5.output)["audit"]["max_root_drift_mm"] <= 0.05

    # 6. export to USDA BasisCurves & rigged glTF 2.0 GLB
    usda_p = tmp_path / "out.usda"
    r6a = runner.invoke(hairbench_app, ["export", "--binding", str(bind_p), "--asset", str(edited_p), "--out", str(usda_p), "--format", "usda"])
    assert r6a.exit_code == 0, r6a.output
    assert usda_p.exists()

    glb_p = tmp_path / "out.glb"
    r6b = runner.invoke(hairbench_app, ["export", "--binding", str(bind_p), "--asset", str(edited_p), "--out", str(glb_p), "--format", "glb"])
    assert r6b.exit_code == 0, r6b.output
    assert glb_p.exists()

    # 7. reconstruct command check
    r7 = runner.invoke(hairbench_app, ["reconstruct", "--character", "vela"])
    assert r7.exit_code == 0
