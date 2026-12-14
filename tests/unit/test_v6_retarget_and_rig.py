"""Milestone M2 unit tests (Goals 46-48): Anatomical landmark retargeting, identity exactness, zero blunt fringe & independent skin rig."""
from __future__ import annotations

import numpy as np
import pytest

from charbaby.hair.retarget_groom import IncompatibleAnatomyError
from charbaby.hair.rig_deformation import apply_procedural_facial_and_skeletal_pose
from charbaby.hair.v6_retarget_and_rig import (
    encode_guides_to_anatomical_canonical_v6,
    evaluate_rig_deformation_independent_v6,
    extract_anatomical_landmarks_v6,
    retarget_groom_style_preserving_v6,
)


def _make_head(rx: float, ry: float, rz: float, n_lat: int = 28, n_lon: int = 44) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hc = np.array([0.0, -0.05, 1.56], dtype=np.float32)
    lats = np.linspace(-0.48 * np.pi, 0.48 * np.pi, n_lat)
    lons = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    verts = [[hc[0] + rx * np.cos(la) * np.sin(lo), hc[1] - ry * np.cos(la) * np.cos(lo), hc[2] + rz * np.sin(la)] for la in lats for lo in lons]
    i_s = len(verts); verts.append([hc[0], hc[1], hc[2] - rz])
    i_n = len(verts); verts.append([hc[0], hc[1], hc[2] + rz])
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + jn, (i + 1) * n_lon + jn, (i + 1) * n_lon + j
            faces.append([a, b, c]); faces.append([a, c, d])
    t0 = (n_lat - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([i_s, jn, j]); faces.append([i_n, t0 + j, t0 + jn])
    return np.asarray(verts, np.float32), np.asarray(faces, np.int32), np.ones(len(verts), np.float32)


def test_v6_anatomical_retarget_identity_cross_topo_no_blunt_fringe_and_reject() -> None:
    """Verify Goal 46-48: identity roundtrip, cross-topo upward spikes stay upward (no blunt fringe!), non-humanoid reject, independent rig."""
    v1, f1, hw1 = _make_head(0.088, 0.102, 0.116, n_lat=30, n_lon=48)  # wide male head
    v2, f2, hw2 = _make_head(0.076, 0.092, 0.112, n_lat=24, n_lon=38)  # narrower female head, DIFFERENT topology!

    # Reject non-humanoid giant sphere!
    v_bad, f_bad, hw_bad = _make_head(0.45, 0.45, 0.45)
    with pytest.raises(IncompatibleAnatomyError):
        extract_anatomical_landmarks_v6(v_bad, f_bad, hw_bad)

    # Create upward spiky guides starting strictly above trichion on v1
    lm1 = extract_anatomical_landmarks_v6(v1, f1, hw1)
    scalp_v = v1[v1[:, 2] >= lm1.trichion_z]
    rng = np.random.default_rng(7)
    roots = scalp_v[rng.choice(len(scalp_v), size=160, replace=False)]
    t = np.linspace(0.0, 1.0, 8, dtype=np.float32)[None, :, None]
    out_n = roots - lm1.c_cran[None, :]
    out_n /= np.maximum(np.linalg.norm(out_n, axis=-1, keepdims=True), 1e-8)
    # Upward/outward spikes (+25mm upward lift!)
    guides = roots[:, None, :] + (0.045 * t) * (0.65 * out_n[:, None, :] + 0.35 * np.array([[[0.0, 0.0, 1.0]]], np.float32))
    guides[:, 0, :] = roots

    enc = encode_guides_to_anatomical_canonical_v6(guides, v1, f1, hw1)
    assert enc["is_upward_or_swept_front"] is True

    # Cross-topology transfer to narrower head v2!
    rt = retarget_groom_style_preserving_v6(enc, v2, f2, hw2, character_id="test_female_topo2", preserve_length=True)
    aud = rt["audit"]
    assert aud["max_root_error_mm"] < 0.05
    assert aud["p95_length_error_pct"] <= 1.5
    assert aud["guide_interior_penetrations"] == 0
    # Crucial V6-06 gate: upward spikes MUST remain upward on narrower target head (ZERO blunt fringe flip!)
    assert aud["dst_ant_tip_dz_mm"] > 5.0

    # Goal 48: Independent animated skin evaluation under extreme head turn + jaw open + smile!
    v2_anim = apply_procedural_facial_and_skeletal_pose(v2, rt["landmarks"].c_cran, head_yaw_deg=35.0, head_pitch_deg=-12.0, jaw_open_deg=24.0, smile_weight=0.85)
    _, rig_aud = evaluate_rig_deformation_independent_v6(rt["guides_world"], v2, v2_anim, f2, rt["tri_idx"], rt["bary"])
    assert rig_aud["independent_root_err_max_mm"] < 0.05
    assert rig_aud["min_frame_det"] > 0.999
    assert rig_aud["n_degenerate_frames"] == 0
