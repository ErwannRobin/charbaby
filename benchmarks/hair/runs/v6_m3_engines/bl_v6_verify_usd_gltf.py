import bpy, json, sys
u_p, g_p, o_p = sys.argv[-3], sys.argv[-2], sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=u_p)
u_c = sum(len(o.data.curves) if o.type=='CURVES' else (len(o.data.splines) if o.type=='CURVE' else 0) for o in bpy.data.objects)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=g_p)
n_b = sum(len(a.data.bones) for a in bpy.data.objects if a.type=='ARMATURE')
n_v = sum(len(m.data.vertices) for m in bpy.data.objects if m.type=='MESH')
open(o_p, 'w').write(json.dumps({'usd_curves': u_c, 'gltf_bones': n_b, 'gltf_verts': n_v, 'gltf_actions': len(bpy.data.actions)}, indent=2))
