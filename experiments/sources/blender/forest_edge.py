"""A meadow at the edge of a conifer forest, from Poly Haven scans (Blender side).

    blender --background --factory-startup --disable-autoexec --python forest_edge.py -- out.png [samples] [WxH]
"""
import bpy, bmesh, sys, os, math, time
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(argv[0])
SAMPLES = int(argv[1]) if len(argv) > 1 else 64
RES = tuple(int(v) for v in argv[2].split("x")) if len(argv) > 2 else (1280, 720)
NFRAMES = int(argv[3]) if len(argv) > 3 else 0          # 0: one still at frame 0
FPS = 30
WIND = float(os.environ.get("WIND", "4.0"))
ROOT = "C:/Users/skite/tools/assets/polyhaven"
SUN_ROT = float(os.environ.get("SUN_ROT", "-79"))
EXPOSURE = float(os.environ.get("EXPOSURE", "0.6"))
HDRI = os.environ.get("HDRI", "qwantani_mid_morning_puresky")
rng = np.random.default_rng(7)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"; prefs.refresh_devices()
for d in prefs.devices: d.use = d.type == "OPTIX"
sc.cycles.device = "GPU"; sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPTIX"; sc.cycles.use_animated_seed = False
sc.cycles.max_bounces = 8; sc.cycles.transparent_max_bounces = 16
sc.render.resolution_x, sc.render.resolution_y = RES
sc.view_settings.view_transform = "AgX"
try: sc.view_settings.look = "AgX - Medium High Contrast"
except Exception: pass
sc.view_settings.exposure = EXPOSURE

# ---------------------------------------------------------------- sky
world = bpy.data.worlds.new("sky"); sc.world = world; world.use_nodes = True
nt = world.node_tree; nt.nodes.clear()
tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Rotation"].default_value = (0, 0, math.radians(SUN_ROT))
env = nt.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(f"{ROOT}/hdri/{HDRI}_4k.exr")
bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[1].default_value = 1.0
out = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(tc.outputs["Generated"], mp.inputs[0]); nt.links.new(mp.outputs[0], env.inputs[0])
nt.links.new(env.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], out.inputs[0])

# ---------------------------------------------------------------- wind state per frame (toolbox physics)
import importlib.util as _iu
def _load(name):
    spec = _iu.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = _iu.module_from_spec(spec); spec.loader.exec_module(mod); return mod
wind_gn, drive = _load("wind_gn"), _load("drive")
n_fr = max(NFRAMES, 1)
gust_t = drive.gust_noise(n_fr * 8 + 64, FPS * 8, 11)[::8][:n_fr]
U = np.maximum(WIND * (1 + 0.3 * gust_t), 0.2)
PHASE = np.cumsum(U) / FPS
AMP = 0.22 * (U / 4.0) ** 2                       # bend of a grass blade under a full gust, fraction of height
FLUT = 0.10 * (U / 4.0)
ctrl = bpy.data.objects.new("wind_ctrl", None); sc.collection.objects.link(ctrl)
for k in range(n_fr):
    ctrl.location = (float(PHASE[k]), float(AMP[k]), float(FLUT[k])); ctrl.rotation_euler = (k / FPS, 0, 0)
    ctrl.keyframe_insert("location", frame=k); ctrl.keyframe_insert("rotation_euler", frame=k)
BEND = wind_gn.bend_group(ctrl); ROT = wind_gn.rotate_group(ctrl)

def sway_empty(name, x_pos, height_m, seed):
    """Empty whose location is the trunk-top sway of one tree, from a damped oscillator loaded by the wind."""
    e = bpy.data.objects.new(name, None); sc.collection.objects.link(e)
    fs = FPS * 8
    Uf = np.repeat(U, 8)
    g = drive.gust_noise(len(Uf) + 64, fs, seed)[:len(Uf)]
    F = ((Uf * (1 + 0.35 * g)) / 4.0) ** 2
    d = drive._oscillators(F[:, None], [0.45 * 5.0 / max(height_m, 2.0) + 0.25], 0.08, 0.015 * height_m, fs)[::8, 0]
    c = drive._oscillators((0.3 * drive.gust_noise(len(Uf) + 64, fs, seed + 1)[:len(Uf)] * F)[:, None], [0.5], 0.08,
                           0.01 * height_m, fs)[::8, 0]
    for k in range(n_fr):
        e.location = (float(d[k]), float(c[k]), 0.0); e.keyframe_insert("location", frame=k)
    return e

# ---------------------------------------------------------------- assets (linked LOD collections)
def link_cols(asset, names):
    path = f"{ROOT}/models/{asset}/{asset}_2k.blend"
    with bpy.data.libraries.load(path, link=True) as (src, dst):
        dst.collections = [n for n in src.collections if n in names]
    return {c.name: c for c in dst.collections if c}

def variants(col):
    return [o for o in col.all_objects if o.type == "MESH" and "geometry_nodes" not in o.name and "sphere" not in o.name
            and not o.name.endswith("_geo")]

cols = {}
for asset, lods in [("fir_tree_01", ["LOD0", "LOD2"]), ("pine_tree_01", ["LOD1", "LOD2"]), ("fir_sapling_medium", ["LOD0", "LOD1"]),
                    ("island_tree_01", ["LOD0"]), ("island_tree_02", ["LOD0"]), ("tree_small_02", ["LOD1"]),
                    ("grass_medium_01", ["LOD0", "LOD1"]), ("grass_medium_02", []), ("grass_bermuda_01", []),
                    ("celandine_01", ["LOD0"]), ("dandelion_01", ["LOD0"]), ("fern_02", []), ("nettle_plant", ["LOD0"]),
                    ("weed_plant_02", ["LOD0"]), ("shrub_02", ["LOD0", "LOD1"]), ("shrub_01", ["LOD0"]),
                    ("shrub_04", ["LOD0"])]:
    names = [f"{asset}_{l}" for l in lods] if lods else [asset]
    got = link_cols(asset, names)
    for k, c in got.items():
        cols[k] = c
        print("COL", k, len(variants(c)), "variants", sum(len(o.data.polygons) for o in variants(c)), "polys", flush=True)

def link_objs(asset, names=None):
    path = f"{ROOT}/models/{asset}/{asset}_2k.blend"
    with bpy.data.libraries.load(path, link=True) as (src, dst):
        dst.objects = [n for n in src.objects if names is None or n in names]
    return [o for o in dst.objects if o]

rocks = link_objs("rock_moss_set_01")
stump = link_objs("tree_stump_01")[0]
deadtrunk = link_objs("dead_tree_trunk")[0]
ferns = [o for o in link_objs("fern_02") if o.type == "MESH"]

# ---------------------------------------------------------------- terrain
CAM = Vector((0.0, -4.0, 1.6))
def height(x, y):
    """Gentle ground: a shallow swale across the meadow, rising toward the forest and the far hills."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h = 0.35 * np.sin(x * 0.045 + 1.3) * np.cos(y * 0.031) + 0.25 * np.sin(x * 0.11 + y * 0.07)
    h += np.clip((y - 40) / 80, 0, None) ** 1.3 * 3.5
    h += 6 * np.sin(x * 0.012 + 0.4) * np.clip((y - 120) / 100, 0, 1)
    return h

PATH_Y = np.linspace(-6, 75, 200)
PATH_X = 1.8 * np.sin(PATH_Y * 0.07) + 0.03 * (PATH_Y - 10) ** 1.0 * np.sin(PATH_Y * 0.02 + 1.0) + 2.2

def path_dist(x, y):
    """Horizontal distance to the trail (m)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    px = np.interp(y, PATH_Y, PATH_X)
    return np.abs(x - px) + np.where(y > 75, 99.0, 0.0)

def clusters(x, y, scale, seed):
    """Patchy density in [0, 1]: smooth noise thresholded into clumps."""
    import math as _m
    r = np.random.default_rng(seed)
    v = 0
    for k in range(5):
        a, ph, f = r.uniform(0, 2 * np.pi), r.uniform(0, 2 * np.pi), r.uniform(0.6, 1.6) / scale
        v = v + np.sin(f * (np.cos(a) * x + np.sin(a) * y) + ph)
    return np.clip((v / 5 + 0.15) * 2.5, 0, 1)

def grid_mesh(name, x0, x1, y0, y1, nx, ny, mat=None):
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys)
    Z = height(X, Y)
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = np.arange(nx * ny).reshape(ny, nx)
    F = np.c_[idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32))
    me.update(); me.validate()
    for p in me.polygons: p.use_smooth = True
    a = me.attributes.new("trail", "FLOAT", "POINT")
    a.data.foreach_set("value", np.clip(1.2 - path_dist(X.ravel(), Y.ravel()) / 0.8, 0, 1).astype(np.float32))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    if mat: me.materials.append(mat)
    return ob

def sock(node, name, kind="RGBA", out=False):
    for x in (node.outputs if out else node.inputs):
        if x.name == name and x.type == kind: return x
    raise KeyError(name)

def ground_material():
    m = bpy.data.materials.new("ground"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    outn = nt.nodes.new("ShaderNodeOutputMaterial"); bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (0.55, 0.55, 0.55)
    nt.links.new(tc.outputs["Object"], mp.inputs[0])
    def tex(path, non_color=False):
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(path)
        if non_color: t.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs[0], t.inputs[0]); return t
    g = f"{ROOT}/textures/leafy_grass/textures"; f = f"{ROOT}/textures/forrest_ground_01/textures"
    import glob as _g
    def find(folder, key): return [p for p in _g.glob(folder + "/*") if key in os.path.basename(p).lower()][0]
    ga, fa = tex(find(g, "diff")), tex(find(f, "diff"))
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 0.05; noise.inputs["Detail"].default_value = 4
    nt.links.new(tc.outputs["Object"], noise.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.color_ramp.elements[0].position = 0.45; ramp.color_ramp.elements[1].position = 0.62
    nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
    trail = nt.nodes.new("ShaderNodeAttribute"); trail.attribute_name = "trail"
    mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MAXIMUM"
    nt.links.new(ramp.outputs[0], mx.inputs[0]); nt.links.new(trail.outputs["Fac"], mx.inputs[1])
    nt.links.new(mx.outputs[0], sock(mix, "Factor", "VALUE")); nt.links.new(ga.outputs[0], sock(mix, "A"))
    dk = nt.nodes.new("ShaderNodeMix"); dk.data_type = "RGBA"; dk.blend_type = "MULTIPLY"; sock(dk, "Factor", "VALUE").default_value = 1.0
    sock(dk, "B").default_value = (0.42, 0.38, 0.33, 1); nt.links.new(fa.outputs[0], sock(dk, "A"))
    nt.links.new(sock(dk, "Result", out=True), sock(mix, "B"))
    nt.links.new(sock(mix, "Result", out=True), bsdf.inputs["Base Color"])
    nrm = tex(f"{f}/forrest_ground_01_nor_gl_2k.exr", True); nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 0.8
    nt.links.new(nrm.outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], bsdf.inputs["Normal"]); bsdf.inputs["Roughness"].default_value = 0.95
    nt.links.new(bsdf.outputs[0], outn.inputs[0])
    return m

terrain = grid_mesh("terrain", -260, 260, -20, 420, 261, 221, ground_material())

# scatter areas: the part of the ground in view, split by distance
def wedge(name, r0, r1, half_deg, step):
    pts, faces = [], []
    rs = np.arange(r0, r1 + 1e-6, step)
    ang = np.radians(np.linspace(90 - half_deg, 90 + half_deg, max(8, int(2 * half_deg / 2))))
    for r in rs:
        for a in ang:
            x, y = CAM.x + r * np.cos(a), CAM.y + r * np.sin(a)
            pts.append((x, y, float(height(x, y))))
    na = len(ang)
    for i in range(len(rs) - 1):
        for j in range(na - 1):
            a = i * na + j
            faces.append((a, a + 1, a + na + 1, a + na))
    me = bpy.data.meshes.new(name); me.from_pydata(pts, [], faces); me.update()
    P = np.array(pts)
    off = path_dist(P[:, 0], P[:, 1])
    for key, val in (("open", 0.25 + 0.75 * np.clip((off - 0.5) / 0.6, 0, 1)),
                     ("flowers", np.clip((off - 0.7) / 0.6, 0, 1) * clusters(P[:, 0], P[:, 1], 3.0, 5)),
                     ("bushes", np.clip((off - 1.5) / 1.0, 0, 1) * clusters(P[:, 0], P[:, 1], 6.0, 9))):
        a = me.attributes.new(key, "FLOAT", "POINT"); a.data.foreach_set("value", val.astype(np.float32))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    return ob

def scatter(target, col_or_objs, density, scale=(0.8, 1.2), seed=0, name="scatter", align=False, mask="open",
            wind="rotate", height=0.6, gain=1.0):
    """Instances of a collection's variants over ``target``, rotated and scaled at random."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes; L = ng.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    dist = N.new("GeometryNodeDistributePointsOnFaces"); dist.inputs["Density"].default_value = density; dist.inputs["Seed"].default_value = seed
    L.new(gi.outputs[0], dist.inputs["Mesh"])
    points = dist.outputs["Points"]
    if mask:
        na = N.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = mask
        rv = N.new("FunctionNodeRandomValue"); rv.data_type = "FLOAT"; rv.inputs["Seed"].default_value = seed + 9
        cmp = N.new("FunctionNodeCompare"); cmp.data_type = "FLOAT"; cmp.operation = "GREATER_THAN"
        L.new(rv.outputs[0], cmp.inputs[0]); L.new(na.outputs[0], cmp.inputs[1])
        dg = N.new("GeometryNodeDeleteGeometry"); dg.domain = "POINT"
        L.new(points, dg.inputs["Geometry"]); L.new(cmp.outputs[0], dg.inputs["Selection"])
        points = dg.outputs[0]
    ci = N.new("GeometryNodeCollectionInfo"); ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True
    objs = variants(col_or_objs) if isinstance(col_or_objs, bpy.types.Collection) else col_or_objs
    tmp = bpy.data.collections.new(name + "_src")
    for o in objs: tmp.objects.link(o)
    ci.inputs["Collection"].default_value = tmp
    iop = N.new("GeometryNodeInstanceOnPoints"); iop.inputs["Pick Instance"].default_value = True
    rid = N.new("FunctionNodeRandomValue"); rid.data_type = "INT"; rid.inputs["Max"].default_value = 1000; rid.inputs["Seed"].default_value = seed + 1
    rrot = N.new("FunctionNodeRandomValue"); rrot.data_type = "FLOAT_VECTOR"
    rrot.inputs["Min"].default_value = (0, 0, 0); rrot.inputs["Max"].default_value = (0, 0, 6.283); rrot.inputs["Seed"].default_value = seed + 2
    rsc = N.new("FunctionNodeRandomValue"); rsc.data_type = "FLOAT"
    rsc.inputs["Min"].default_value = scale[0]; rsc.inputs["Max"].default_value = scale[1]; rsc.inputs["Seed"].default_value = seed + 3
    if wind == "bend":
        st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = "FLOAT"; st.domain = "POINT"
        st.inputs["Name"].default_value = "base_z"
        sp = N.new("ShaderNodeSeparateXYZ"); L.new(N.new("GeometryNodeInputPosition").outputs[0], sp.inputs[0])
        L.new(points, st.inputs["Geometry"]); L.new(sp.outputs[2], st.inputs["Value"]); points = st.outputs[0]
    L.new(points, iop.inputs["Points"]); L.new(ci.outputs[0], iop.inputs["Instance"])
    L.new(rid.outputs[2] if len(rid.outputs) > 2 else rid.outputs["Value"], iop.inputs["Instance Index"])
    L.new(rrot.outputs[0], iop.inputs["Rotation"]); L.new(rsc.outputs[1] if len(rsc.outputs) > 1 else rsc.outputs["Value"], iop.inputs["Scale"])
    last = iop.outputs[0]
    if wind == "bend":
        ri = N.new("GeometryNodeRealizeInstances"); L.new(last, ri.inputs[0])
        wg = N.new("GeometryNodeGroup"); wg.node_tree = BEND; L.new(ri.outputs[0], wg.inputs[0])
        wg.inputs["Height"].default_value = height; wg.inputs["Gain"].default_value = gain
        last = wg.outputs[0]
    elif wind == "rotate":
        wg = N.new("GeometryNodeGroup"); wg.node_tree = ROT; L.new(last, wg.inputs[0])
        wg.inputs["Gain"].default_value = gain
        last = wg.outputs[0]
    L.new(last, go.inputs[0])
    holder = bpy.data.objects.new(name, target.data); sc.collection.objects.link(holder)
    mod = holder.modifiers.new(name, "NODES"); mod.node_group = ng
    return holder

def value_out(node, kind):
    for s in node.outputs:
        if s.enabled and s.type == kind: return s
    return node.outputs[0]

# patch the random-value outputs to the enabled socket of the right type
def fix_random(ng):
    for n in ng.nodes:
        if n.bl_idname == "FunctionNodeRandomValue":
            for l in list(n.outputs[0].links) + [l for s in n.outputs for l in s.links]:
                pass

near = wedge("near", 0.6, 9.0, 34, 0.6)
mid = wedge("mid", 9.0, 34.0, 36, 1.5)
far = wedge("far", 34.0, 70.0, 40, 3.0)
edge = wedge("edge", 55.0, 120.0, 48, 4.0)
hills = wedge("hills", 120.0, 330.0, 55, 8.0)
for o in (near, mid, far, edge, hills):
    o.hide_render = True; o.hide_viewport = True

S = []
S.append(scatter(near, cols["grass_medium_01_LOD0"], 80.0, (0.9, 1.5), 1, "grass_near", wind="bend", height=0.5))
S.append(scatter(near, cols["grass_medium_02"], 30.0, (0.9, 1.4), 2, "grass2_near", wind="bend", height=0.5))
S.append(scatter(near, cols["celandine_01_LOD0"], 9.0, (0.9, 1.3), 3, "flowers_near", mask="flowers", wind="bend", height=0.35))
S.append(scatter(near, cols["dandelion_01_LOD0"], 0.6, (0.9, 1.4), 4, "dandelion_near", wind="bend", height=0.3))
S.append(scatter(near, cols["weed_plant_02_LOD0"], 0.4, (0.8, 1.2), 5, "weed_near", wind="bend", height=0.3))
S.append(scatter(mid, cols["grass_medium_01_LOD1"], 80.0, (1.0, 1.7), 6, "grass_mid", gain=0.9))
S.append(scatter(mid, cols["grass_bermuda_01"], 12.0, (1.0, 1.6), 7, "bermuda_mid"))
S.append(scatter(mid, cols["celandine_01_LOD0"], 5.0, (1.0, 1.4), 8, "flowers_mid", mask="flowers"))
S.append(scatter(mid, cols["shrub_02_LOD1"], 0.05, (0.6, 1.2), 17, "shrubs_mid", mask="bushes"))
S.append(scatter(near, cols["dandelion_01_LOD0"], 2.0, (1.0, 1.5), 18, "dandelion_patch", mask="flowers", wind="bend", height=0.3))
S.append(scatter(far, cols["grass_medium_01_LOD1"], 40.0, (1.4, 2.2), 9, "grass_far"))
S.append(scatter(edge, cols["shrub_02_LOD1"], 0.08, (0.9, 1.8), 10, "shrubs_edge"))
S.append(scatter(edge, cols["grass_medium_01_LOD1"], 6.0, (1.4, 2.2), 16, "grass_edge"))
S.append(scatter(edge, cols["fir_sapling_medium_LOD1"], 0.03, (0.5, 1.1), 11, "saplings_edge", gain=0.15))
S.append(scatter(edge, cols["fir_tree_01_LOD0"], 0.022, (0.75, 1.25), 12, "fir_edge", gain=0.06))
S.append(scatter(edge, cols["pine_tree_01_LOD1"], 0.012, (0.8, 1.15), 13, "pine_edge", gain=0.06))
S.append(scatter(hills, cols["fir_tree_01_LOD2"], 0.03, (0.8, 1.3), 14, "fir_hills", gain=0.05))
S.append(scatter(hills, cols["pine_tree_01_LOD2"], 0.012, (0.8, 1.2), 15, "pine_hills", gain=0.05))

# hand-placed features
def place(obj_or_col, loc, rot=0.0, scale=1.0, name=None):
    if isinstance(obj_or_col, bpy.types.Collection):
        e = bpy.data.objects.new(name or obj_or_col.name, None); e.instance_type = "COLLECTION"; e.instance_collection = obj_or_col
    else:
        e = bpy.data.objects.new(name or obj_or_col.name + "_p", obj_or_col.data)
    sc.collection.objects.link(e)
    e.location = (loc[0], loc[1], float(height(loc[0], loc[1])) + (loc[2] if len(loc) > 2 else 0.0))
    e.rotation_euler = (0, 0, math.radians(rot)); e.scale = (scale,) * 3
    return e

def one(col, i):
    tmp = bpy.data.collections.new(f"{col.name}_v{i}")
    tmp.objects.link(variants(col)[i % len(variants(col))])
    return tmp

def hero(col, loc, rot, scale, seed):
    src = variants(col)[0]
    ob = bpy.data.objects.new(src.name + f"_hero{seed}", src.data); sc.collection.objects.link(ob)
    ob.location = (loc[0], loc[1], float(height(loc[0], loc[1]))); ob.rotation_euler = (0, 0, math.radians(rot)); ob.scale = (scale,) * 3
    Hm = src.dimensions.z * scale
    e = sway_empty(ob.name + "_sway", loc[0], Hm, seed)
    ng = bpy.data.node_groups.new(ob.name + "_wind", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    wg = ng.nodes.new("GeometryNodeGroup"); wg.node_tree = BEND
    wg.inputs["Height"].default_value = src.dimensions.z; wg.inputs["Gain"].default_value = 0.22
    wg.inputs["Sway"].default_value = e
    ng.links.new(gi.outputs[0], wg.inputs[0]); ng.links.new(wg.outputs[0], go.inputs[0])
    ob.modifiers.new("wind", "NODES").node_group = ng
    return ob

hero(cols["island_tree_01_LOD0"], (-13.0, 21.0), 40, 1.6, 21)
hero(cols["tree_small_02_LOD1"], (-5.2, 4.0), 250, 1.9, 22)
hero(cols["island_tree_02_LOD0"], (-7.5, 27.0), 200, 1.5, 23)
hero(cols["tree_small_02_LOD1"], (16.0, 24.0), 120, 1.7, 24)
place(one(cols["fir_sapling_medium_LOD0"], 0), (9.0, 30.0), 30, 0.9)
place(one(cols["fir_sapling_medium_LOD0"], 1), (21.0, 33.0), 170, 0.8)
place(one(cols["shrub_02_LOD0"], 1), (-11.5, 19.5), 0, 1.2)
place(one(cols["shrub_02_LOD0"], 2), (14.0, 22.0), 90, 1.1)
for i, r in enumerate(rocks[:3]):
    place(r, (-4.2 + 2.2 * i, 4.5 + 1.2 * i, -0.25), 30 * i, 0.9 - 0.15 * i)
place(stump, (4.5, 9.0, -0.05), 40, 0.9)
place(deadtrunk, (2.6, 2.5, 0.02), 65, 1.0)
for i, f in enumerate(ferns):
    place(f, (-4.6 + 1.1 * i, 3.3 + 0.7 * (i % 2)), 50 * i, 1.3)

# ---------------------------------------------------------------- camera
cd = bpy.data.cameras.new("cam"); cd.lens = 32; cd.clip_end = 3000
cd.dof.use_dof = True; cd.dof.focus_distance = 22.0; cd.dof.aperture_fstop = 5.6
cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
cam.location = (CAM.x, CAM.y, float(height(CAM.x, CAM.y)) + 1.6)
cam.rotation_euler = (math.radians(92.0), 0, 0)

t0 = time.time()
if NFRAMES:
    sc.frame_start, sc.frame_end = 0, NFRAMES - 1
    sc.render.fps = FPS
    sc.render.use_motion_blur = os.environ.get("MBLUR", "0") == "1"; sc.render.motion_blur_shutter = 0.5
    sc.render.image_settings.file_format = "PNG"
    os.makedirs(OUT, exist_ok=True)
    sc.render.filepath = os.path.join(OUT, "f")
    bpy.ops.render.render(animation=True)
else:
    sc.render.filepath = OUT
    bpy.ops.render.render(write_still=True)
print("RENDER", round(time.time() - t0, 1), "s", flush=True)
