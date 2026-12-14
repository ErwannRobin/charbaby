clean-g5ear-r1 on rex_4v and synth_rex_g0, first attempt at commit d7d6130: both stopped before reconstruction and
left empty folders (removed). apply_ear_label raised ValueError: "this scalp's vertices (1376) are not the vertices of
its mesh's scalp faces (1372)". Fixed in 90632b2 (scalp_vertex_mesh_indices); the runs were then made under the same
run id at 90632b2. Logs of the failed attempts were not kept in git.
