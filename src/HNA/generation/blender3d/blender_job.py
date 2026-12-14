"""Blender side: build the scene from a job file and render its frames.

    blender --background --factory-startup --python render_job.py -- job.npz out_dir [first last] [samples] [WxH]
"""
import bpy, sys, json, os, math, time, importlib.util
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]
job, out_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])
first = int(argv[2]) if len(argv) > 2 else 0
last = int(argv[3]) if len(argv) > 3 else -1
samples = int(argv[4]) if len(argv) > 4 else 64
res = tuple(int(v) for v in argv[5].split("x")) if len(argv) > 5 else (1280, 720)
spec = importlib.util.spec_from_file_location("geom", os.path.join(os.path.dirname(os.path.abspath(__file__)), "geom.py"))
geom = importlib.util.module_from_spec(spec); spec.loader.exec_module(geom)
Z = np.load(job)
meta = json.loads(bytes(Z["meta"]).decode())
os.makedirs(out_dir, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"; prefs.refresh_devices()
for d in prefs.devices: d.use = d.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.cycles.denoiser = "OPTIX"
sc.cycles.use_animated_seed = False
sc.cycles.max_bounces = 6
sc.cycles.transparent_max_bounces = 4
sc.render.resolution_x, sc.render.resolution_y = res
sc.render.image_settings.file_format = "PNG"
sc.render.fps = meta["fps"]
try:
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
except Exception as e: print("view", e)
sc.view_settings.exposure = -1.1

# world: physical sky without its sun disc (the sun is a lamp)
world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
wn = world.node_tree.nodes; wn.clear()
sky = wn.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"; sky.sun_disc = False
sun_el, sun_rot = math.radians(32.0), math.radians(-35.0)
sky.sun_elevation, sky.sun_rotation = sun_el, sun_rot
try: sky.air_density, sky.aerosol_density = 1.0, 1.4
except Exception: pass
bg = wn.new("ShaderNodeBackground"); bg.inputs[1].default_value = 0.45
wo = wn.new("ShaderNodeOutputWorld")
world.node_tree.links.new(sky.outputs[0], bg.inputs[0]); world.node_tree.links.new(bg.outputs[0], wo.inputs[0])

sun_data = bpy.data.lights.new("sun", "SUN"); sun_data.angle = math.radians(0.6)
sun_obj = bpy.data.objects.new("sun", sun_data); sc.collection.objects.link(sun_obj)
sun_obj.rotation_euler = (math.pi / 2 - sun_el, 0.0, sun_rot + math.pi / 2)
SUN0 = 4.2
sun_data.color = (1.0, 0.96, 0.9)

cam_d = bpy.data.cameras.new("cam"); cam_d.lens = meta["cam"]["lens"]; cam_d.clip_end = 2000
cam = bpy.data.objects.new("cam", cam_d); sc.collection.objects.link(cam); sc.camera = cam
cam.location = meta["cam"]["loc"]; cam.rotation_euler = [math.radians(a) for a in meta["cam"]["rot_deg"]]

def mat(name, build):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(build(nt), out.inputs[0]); return m

def leaf_shader(nt, cols, translucency=0.35):
    attr = nt.nodes.new("ShaderNodeAttribute"); attr.attribute_name = "hue"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = cols[0] + (1,); ramp.color_ramp.elements[1].color = cols[1] + (1,)
    nt.links.new(attr.outputs["Fac"], ramp.inputs[0])
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(ramp.outputs[0], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = 0.45
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent"); nt.links.new(ramp.outputs[0], tr.inputs[0])
    mix = nt.nodes.new("ShaderNodeMixShader"); mix.inputs[0].default_value = translucency
    nt.links.new(p.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
    return mix.outputs[0]

def bark_shader(nt):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (6.0, 6.0, 0.9)
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.0; nz.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], mp.inputs[0]); nt.links.new(mp.outputs[0], nz.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position, e[1].position = 0.62, 0.70
    e[0].color = (0.82, 0.81, 0.76, 1); e[1].color = (0.06, 0.05, 0.05, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs[0])
    p = nt.nodes.new("ShaderNodeBsdfPrincipled"); p.inputs["Roughness"].default_value = 0.7
    nt.links.new(ramp.outputs[0], p.inputs["Base Color"])
    return p.outputs[0]

def ground_shader(nt):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 0.35; nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nz.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.05, 0.09, 0.02, 1); ramp.color_ramp.elements[1].color = (0.13, 0.19, 0.04, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs[0])
    p = nt.nodes.new("ShaderNodeBsdfPrincipled"); p.inputs["Roughness"].default_value = 0.9
    nt.links.new(ramp.outputs[0], p.inputs["Base Color"])
    return p.outputs[0]

M_leaf = mat("leaf", lambda nt: leaf_shader(nt, ((0.13, 0.25, 0.04), (0.30, 0.42, 0.07)), 0.4))
M_bark = mat("bark", bark_shader)
M_twig = mat("twig", lambda nt: leaf_shader(nt, ((0.10, 0.07, 0.05), (0.16, 0.11, 0.08)), 0.0))
M_grass = mat("grass", lambda nt: leaf_shader(nt, ((0.10, 0.20, 0.03), (0.35, 0.42, 0.10)), 0.3))
M_ground = mat("ground", ground_shader)

def make_mesh(name, V, F, material, attrs=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel())
    nf = len(F); nl = F.shape[1]
    me.loops.add(nf * nl); me.loops.foreach_set("vertex_index", np.asarray(F, np.int32).ravel())
    me.polygons.add(nf); me.polygons.foreach_set("loop_start", np.arange(0, nf * nl, nl, dtype=np.int32))
    me.update(); me.validate()
    for k, v in (attrs or {}).items():
        a = me.attributes.new(k, "FLOAT", "POINT"); a.data.foreach_set("value", np.asarray(v, np.float32))
    me.materials.append(material)
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    for p in me.polygons: pass
    me.shade_smooth() if hasattr(me, "shade_smooth") else None
    return ob

# ground
gv = np.array([[-400, -400, -0.01], [400, -400, -0.01], [400, 400, -0.01], [-400, 400, -0.01]], float)
make_mesh("ground", gv, np.array([[0, 1, 2, 3]]), M_ground)

# trees
tree_objs = []
for i, t in enumerate(meta["trees"]):
    parts = {}
    for part in ("bark", "leaves"):
        pre = f"t{i}_{part}_"
        P = {k[len(pre):]: Z[k] for k in Z.files if k.startswith(pre)}
        parts[part] = P
    G = dict(bark=parts["bark"], leaves=parts["leaves"], pivot=Z[f"t{i}_pivot"], axis=Z[f"t{i}_axis"])
    D = {k[len(f"t{i}_d_"):]: Z[k] for k in Z.files if k.startswith(f"t{i}_d_")}
    rng = np.random.default_rng(i)
    hue_l = rng.random(len(G["pivot"]))[parts["leaves"]["leaf"]]
    ob_b = make_mesh(f"bark{i}", parts["bark"]["V"], parts["bark"]["F"], M_bark, {"hue": rng.random(len(parts["bark"]["V"]))})
    ob_b.data.materials.append(M_twig)
    kinds = parts["bark"]["kind"][parts["bark"]["F"][:, 0]]
    ob_b.data.polygons.foreach_set("material_index", (kinds == 1).astype(np.int32))
    ob_l = make_mesh(f"leaves{i}", parts["leaves"]["V"], parts["leaves"]["F"], M_leaf, {"hue": hue_l})
    for ob in (ob_b, ob_l):
        ob.location = (t["x"], t["y"], 0.0); ob.rotation_euler = (0, 0, math.radians(t["rot"]))
    nleaf = len(G["pivot"]); leaf_off = np.random.default_rng(100 + i).random(nleaf) * 50
    tree_objs.append((ob_b, ob_l, G, D, leaf_off, math.radians(t["rot"])))

for c in meta.get("copies", []):
    ob_b, ob_l = tree_objs[c["src"]][0], tree_objs[c["src"]][1]
    for ob in (ob_b, ob_l):
        cp = bpy.data.objects.new(ob.name + "_c", ob.data); sc.collection.objects.link(cp)
        cp.location = (c["x"], c["y"], 0.0); cp.rotation_euler = (0, 0, math.radians(c["rot"])); cp.scale = (c["scale"],) * 3

# grass
g = {k[2:]: Z[k] for k in Z.files if k.startswith("g_")}
V0, _ = geom.deform_grass(g, 0.0, float(g["phase"][0]), float(g["amp"][0]), float(g["flutter"][0]))
ob_g = make_mesh("grass", V0, g["F"], M_grass, {"hue": g["hue"][g["blade"]]})

def rot_world_to_local(vec, ang):
    c, s = math.cos(-ang), math.sin(-ang)
    out = vec.copy(); x, y = vec[..., 0].copy(), vec[..., 1].copy()
    out[..., 0] = c * x - s * y; out[..., 1] = s * x + c * y
    return out

n = meta["n"]; last = n - 1 if last < 0 else min(last, n - 1)
fps = meta["fps"]
for k in range(first, last + 1):
    t0 = time.time()
    t = k / fps
    sun_data.energy = SUN0 * float(Z["sun"][k])
    Vg, _ = geom.deform_grass(g, t, float(g["phase"][k]), float(g["amp"][k]), float(g["flutter"][k]))
    ob_g.data.vertices.foreach_set("co", Vg.ravel()); ob_g.data.update()
    for ob_b, ob_l, G, D, leaf_off, rot in tree_objs:
        tr = rot_world_to_local(D["trunk"][k], rot); b1 = rot_world_to_local(D["b1"][k], rot)
        b2 = rot_world_to_local(D["b2"][k], rot); tw = rot_world_to_local(D["tw"][k], rot)
        la = float(Z["leaf_amp"][k]) * (geom.value_noise3(t * 5.0 + leaf_off, leaf_off * 0.3, 0.0, 7) - 0.5) * 2
        for ob, part in ((ob_b, "bark"), (ob_l, "leaves")):
            V = geom.deform_tree(G, part, tr, b1, b2, tw, la)
            ob.data.vertices.foreach_set("co", V.ravel()); ob.data.update()
    sc.frame_set(k)
    sc.render.filepath = os.path.join(out_dir, f"f{k:05d}.png")
    bpy.ops.render.render(write_still=True)
    print(f"frame {k} {time.time() - t0:.2f}s", flush=True)
