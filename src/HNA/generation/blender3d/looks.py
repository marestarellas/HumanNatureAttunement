"""Close-up nature looks from Poly Haven scans, with wind and light driven per frame (Blender side).

    blender --background --factory-startup --disable-autoexec --python looks.py -- LOOK OUT [samples] [WxH] [frames]

LOOK is tree_below, canopy, sun_flecks or meadow_low. POLYHAVEN_DIR points to the downloaded
Poly Haven assets (default ~/tools/assets/polyhaven). With frames > 0, OUT is a
folder of PNG frames, otherwise one PNG. Environment variables set the drive:
WIND (m/s, mean), WIND_HZ and WIND_DEPTH (a sine on the wind speed), LIGHT_HZ
and LIGHT_DEPTH (a sine on the sunlight), TURB (gust intensity), MBLUR (1 for
motion blur), FPS.
"""
import bpy, sys, os, math, time, json
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
LOOK, OUT = argv[0], os.path.abspath(argv[1])
SAMPLES = int(argv[2]) if len(argv) > 2 else 48
RES = tuple(int(v) for v in argv[3].split("x")) if len(argv) > 3 else (960, 540)
NFRAMES = int(argv[4]) if len(argv) > 4 else 0
FPS = float(os.environ.get("FPS", "30"))
ROOT = os.environ.get("POLYHAVEN_DIR", os.path.expanduser("~/tools/assets/polyhaven"))   # Poly Haven scans (CC0)
HERE = os.path.dirname(os.path.abspath(__file__))
env = lambda k, d: float(os.environ.get(k, d))

import importlib.util as _iu
def _load(name):
    spec = _iu.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = _iu.module_from_spec(spec); spec.loader.exec_module(m); return m
wind_gn, drive, wind_tree = _load("wind_gn"), _load("drive"), _load("wind_tree")

# ------------------------------------------------------------------ render setup
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"; prefs.refresh_devices()
for d in prefs.devices: d.use = d.type == "OPTIX"
sc.cycles.device = "GPU"; sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPTIX"; sc.cycles.use_animated_seed = False
sc.cycles.max_bounces = 8; sc.cycles.transparent_max_bounces = 24; sc.cycles.diffuse_bounces = 3
if os.environ.get("ENGINE", "CYCLES") == "EEVEE":
    sc.render.engine = "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = SAMPLES
    try:
        sc.eevee.use_raytracing = True; sc.eevee.use_shadows = True
    except Exception: pass
sc.render.resolution_x, sc.render.resolution_y = RES
sc.view_settings.view_transform = "AgX"
try: sc.view_settings.look = "AgX - Medium High Contrast"
except Exception: pass

# ------------------------------------------------------------------ drives per frame
n_fr = max(NFRAMES, 1)
t = np.arange(n_fr) / FPS
g = drive.gust_noise(n_fr * 8 + 64, FPS * 8, 11)[::8][:n_fr]
U = env("WIND", "3.5") * (1 + env("TURB", "0.3") * g)
if env("WIND_HZ", "0") > 0:
    U = U * (1 + env("WIND_DEPTH", "0.5") * np.sin(2 * np.pi * env("WIND_HZ", "0") * t))
if os.environ.get("WIND_SERIES"):                      # per-frame factor on the wind speed (mean 1)
    U = U * np.load(os.environ["WIND_SERIES"])[:n_fr]
U = np.maximum(U, 0.1)
LIGHT = np.ones(n_fr)
if env("LIGHT_HZ", "0") > 0:
    LIGHT = 1 + env("LIGHT_DEPTH", "0.3") * np.sin(2 * np.pi * env("LIGHT_HZ", "0") * t)
if os.environ.get("LIGHT_SERIES"):                     # per-frame factor on the sunlight (mean 1)
    LIGHT = LIGHT * np.load(os.environ["LIGHT_SERIES"])[:n_fr]
PHASE = np.cumsum(U) / FPS
AMP = 0.22 * (U / 4.0) ** 2
FLUT = 0.10 * (U / 4.0)
NATURAL = os.environ.get("WIND_MODEL", "natural") == "natural"
GTH = 2 * np.pi * np.cumsum(0.9 + 0.25 * U) / FPS        # grass sway phase: about 2 Hz at 4.5 m/s
GOA = 0.35 * AMP                                         # grass sway amplitude (fraction of height)
ctrl = bpy.data.objects.new("wind_ctrl", None); sc.collection.objects.link(ctrl)
ctrl2 = bpy.data.objects.new("wind_ctrl2", None); sc.collection.objects.link(ctrl2)
for i, v in enumerate((PHASE, AMP, FLUT)): wind_tree._keys(ctrl, "location", v, i)
for i, v in enumerate((t, GTH, GOA)): wind_tree._keys(ctrl2, "location", v, i)
wind_gn.CTRL2 = ctrl2
BEND = wind_gn.bend_group(ctrl); ROT = wind_gn.rotate_group(ctrl); BEND2 = wind_gn.bend2_group(ctrl)

# ------------------------------------------------------------------ sky and sun
HDRI_SUN = {"kloofendal_48d_partly_cloudy_puresky": (-34.2, 47.9), "qwantani_mid_morning_puresky": (-36.0, 40.2)}

def sky_and_sun(hdri, sun_az_deg, sky_strength=0.9, sun_energy=4.5):
    """HDRI sky with its sun removed (clamped), plus a sun lamp at the HDRI's sun
    position. Only the lamp follows the light drive, the sky stays as fill."""
    az0, el = HDRI_SUN[hdri]
    rot = az0 - sun_az_deg
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(rot))
    drift = env("CLOUDS", "0")                         # sky drift in degrees per second, constant
    if drift and n_fr > 1:
        for k in (0, n_fr - 1):
            mp.inputs["Rotation"].default_value = (0, 0, math.radians(rot + drift * k / FPS))
            mp.inputs["Rotation"].keyframe_insert("default_value", frame=k)
        for fc in nt.animation_data.action.fcurves if hasattr(nt.animation_data.action, "fcurves") else []:
            for kp in fc.keyframe_points: kp.interpolation = "LINEAR"
    e = nt.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(f"{ROOT}/hdri/{hdri}_4k.exr")
    clamp = nt.nodes.new("ShaderNodeVectorMath"); clamp.operation = "MINIMUM"; clamp.inputs[1].default_value = (12, 12, 12)
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[1].default_value = sky_strength
    o = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], mp.inputs[0]); nt.links.new(mp.outputs[0], e.inputs[0])
    nt.links.new(e.outputs[0], clamp.inputs[0]); nt.links.new(clamp.outputs[0], bg.inputs[0]); nt.links.new(bg.outputs[0], o.inputs[0])
    sun = bpy.data.lights.new("sun", "SUN"); sun.angle = math.radians(0.55); sun.color = (1.0, 0.95, 0.88)
    so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so)
    a, b = math.radians(sun_az_deg), math.radians(el)
    d = Vector((math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b)))
    so.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    for k in range(n_fr):
        sun.energy = float(sun_energy * LIGHT[k]); sun.keyframe_insert("energy", frame=k)
    return d

# ------------------------------------------------------------------ assets
def link_cols(asset, names):
    with bpy.data.libraries.load(f"{ROOT}/models/{asset}/{asset}_2k.blend", link=True) as (src, dst):
        dst.collections = [n for n in src.collections if n in names]
    return {c.name: c for c in dst.collections if c}

def link_objs(asset, names=None):
    with bpy.data.libraries.load(f"{ROOT}/models/{asset}/{asset}_2k.blend", link=True) as (src, dst):
        dst.objects = [n for n in src.objects if names is None or n in names]
    return [o for o in dst.objects if o]

def variants(col):
    return [o for o in col.all_objects if o.type == "MESH" and "geometry_nodes" not in o.name and "sphere" not in o.name
            and not o.name.endswith("_geo")]

def col(asset, lod=None):
    name = f"{asset}_{lod}" if lod else asset
    return link_cols(asset, [name])[name]

def hero(mesh_obj, loc, rot=0.0, scale=1.0, gain=0.15, branch=0.25, leaf=0.3, seed=0, camera=True):
    """One tree as its own object, bent by the wind group with a trunk-sway oscillator."""
    if os.environ.get("WIND_MODEL", "natural") == "natural":
        me, info = wind_tree.prepare(mesh_obj.data, seed=seed)
        ob = bpy.data.objects.new(mesh_obj.name + f"_h{seed}", me); sc.collection.objects.link(ob)
        ob.location = loc; ob.rotation_euler = (0, 0, math.radians(rot)); ob.scale = (scale,) * 3
        ob.visible_camera = camera
        st = wind_tree.state(U, FPS, info["H"] * scale, drive, seed=seed, osc=json.loads(os.environ.get("TREE_OSC", "{}")))
        if os.environ.get("STATE_OUT"):
            np.savez(os.environ["STATE_OUT"] + f"_{seed}.npz", U=U, **st)
        wind_tree.build(ob, st, ob.name)
        print("TREE", ob.name, info, flush=True)
        return ob
    ob = bpy.data.objects.new(mesh_obj.name + f"_h{seed}", mesh_obj.data); sc.collection.objects.link(ob)
    ob.location = loc; ob.rotation_euler = (0, 0, math.radians(rot)); ob.scale = (scale,) * 3
    ob.visible_camera = camera
    H = mesh_obj.dimensions.z
    R = 0.5 * max(mesh_obj.dimensions.x, mesh_obj.dimensions.y)
    fs = FPS * 8
    Uf = np.repeat(U, 8)
    F = ((Uf * (1 + 0.3 * drive.gust_noise(len(Uf) + 64, fs, seed)[:len(Uf)])) / 4.0) ** 2
    f0 = 0.45 * 5.0 / max(H * scale, 2.0) + 0.25
    dx = drive._oscillators(F[:, None], [f0], 0.08, 0.012 * H, fs)[::8, 0]
    dy = drive._oscillators((0.4 * drive.gust_noise(len(Uf) + 64, fs, seed + 1)[:len(Uf)] * F)[:, None], [f0 * 1.07],
                            0.08, 0.008 * H, fs)[::8, 0]
    e = bpy.data.objects.new(ob.name + "_sway", None); sc.collection.objects.link(e)
    for k in range(n_fr):
        e.location = (float(dx[k]), float(dy[k]), 0.0); e.keyframe_insert("location", frame=k)
    ng = bpy.data.node_groups.new(ob.name + "_wind", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    wg = ng.nodes.new("GeometryNodeGroup"); wg.node_tree = BEND
    for k, v in (("Height", H), ("Gain", gain), ("Branch", branch), ("Radius", R), ("Leaf", leaf)):
        wg.inputs[k].default_value = v
    wg.inputs["Sway"].default_value = e
    ng.links.new(gi.outputs[0], wg.inputs[0]); ng.links.new(wg.outputs[0], go.inputs[0])
    ob.modifiers.new("wind", "NODES").node_group = ng
    return ob

def patch(name, cx, cy, w, h, n=60, zfun=None, attrs=None):
    """A flat (or height-mapped) grid used as a scatter area or ground."""
    xs, ys = np.linspace(cx - w / 2, cx + w / 2, n), np.linspace(cy - h / 2, cy + h / 2, n)
    X, Y = np.meshgrid(xs, ys)
    Z = zfun(X, Y) if zfun else np.zeros_like(X)
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = np.arange(n * n).reshape(n, n)
    F = np.c_[idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32))
    me.update(); me.validate()
    for p in me.polygons: p.use_smooth = True
    for key, fn in (attrs or {}).items():
        a = me.attributes.new(key, "FLOAT", "POINT"); a.data.foreach_set("value", fn(X.ravel(), Y.ravel()).astype(np.float32))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    return ob

def scatter(target, objs, density, scale=(0.8, 1.2), seed=0, name="scatter", wind="rotate", height=0.5, gain=1.0,
            mask=None, align_z=True):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    dist = N.new("GeometryNodeDistributePointsOnFaces"); dist.inputs["Density"].default_value = density
    dist.inputs["Seed"].default_value = seed
    L.new(gi.outputs[0], dist.inputs["Mesh"]); points = dist.outputs["Points"]
    if mask:
        na = N.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = mask
        rv = N.new("FunctionNodeRandomValue"); rv.data_type = "FLOAT"; rv.inputs["Seed"].default_value = seed + 9
        cmp = N.new("FunctionNodeCompare"); cmp.data_type = "FLOAT"; cmp.operation = "GREATER_THAN"
        L.new(rv.outputs[0], cmp.inputs[0]); L.new(na.outputs[0], cmp.inputs[1])
        dg = N.new("GeometryNodeDeleteGeometry"); dg.domain = "POINT"
        L.new(points, dg.inputs["Geometry"]); L.new(cmp.outputs[0], dg.inputs["Selection"]); points = dg.outputs[0]
    if wind == "bend" and NATURAL:
        points = wind_gn.store_plant_attrs(N, L, points, ctrl, seed)
    elif wind == "bend":
        st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = "FLOAT"; st.domain = "POINT"
        st.inputs["Name"].default_value = "base_z"
        sp = N.new("ShaderNodeSeparateXYZ"); L.new(N.new("GeometryNodeInputPosition").outputs[0], sp.inputs[0])
        L.new(points, st.inputs["Geometry"]); L.new(sp.outputs[2], st.inputs["Value"]); points = st.outputs[0]
    ci = N.new("GeometryNodeCollectionInfo"); ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    tmp = bpy.data.collections.new(name + "_src")
    for o in objs: tmp.objects.link(o)
    ci.inputs["Collection"].default_value = tmp
    iop = N.new("GeometryNodeInstanceOnPoints"); iop.inputs["Pick Instance"].default_value = True
    rid = N.new("FunctionNodeRandomValue"); rid.data_type = "INT"; rid.inputs["Max"].default_value = 1000; rid.inputs["Seed"].default_value = seed + 1
    rrot = N.new("FunctionNodeRandomValue"); rrot.data_type = "FLOAT_VECTOR"
    rrot.inputs["Min"].default_value = (0, 0, 0); rrot.inputs["Max"].default_value = (0, 0, 6.283); rrot.inputs["Seed"].default_value = seed + 2
    rsc = N.new("FunctionNodeRandomValue"); rsc.data_type = "FLOAT"
    rsc.inputs["Min"].default_value = scale[0]; rsc.inputs["Max"].default_value = scale[1]; rsc.inputs["Seed"].default_value = seed + 3
    L.new(points, iop.inputs["Points"]); L.new(ci.outputs[0], iop.inputs["Instance"])
    L.new(rid.outputs[0], iop.inputs["Instance Index"]); L.new(rrot.outputs[0], iop.inputs["Rotation"])
    L.new(rsc.outputs[0], iop.inputs["Scale"])
    last = iop.outputs[0]
    if wind == "bend":
        ri = N.new("GeometryNodeRealizeInstances"); L.new(last, ri.inputs[0])
        wg = N.new("GeometryNodeGroup"); wg.node_tree = BEND2 if NATURAL else BEND; L.new(ri.outputs[0], wg.inputs[0])
        wg.inputs["Height"].default_value = height; wg.inputs["Gain"].default_value = gain
        last = wg.outputs[0]
    elif wind == "rotate":
        wg = N.new("GeometryNodeGroup"); wg.node_tree = ROT; L.new(last, wg.inputs[0]); wg.inputs["Gain"].default_value = gain
        last = wg.outputs[0]
    L.new(last, go.inputs[0])
    holder = bpy.data.objects.new(name, target.data); sc.collection.objects.link(holder)
    holder.modifiers.new(name, "NODES").node_group = ng
    return holder

def ground_material(scale=0.8, tint=(1, 1, 1), tex="forrest_ground_01"):
    m = bpy.data.materials.new("ground"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (scale,) * 3
    nt.links.new(tc.outputs["Object"], mp.inputs[0])
    folder = f"{ROOT}/textures/{tex}/textures"
    def t_(suffix, nc=False):
        n = nt.nodes.new("ShaderNodeTexImage"); n.image = bpy.data.images.load(f"{folder}/{tex}_{suffix}")
        if nc: n.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs[0], n.inputs[0]); return n
    d = t_("diff_2k.jpg"); nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 1.0
    nt.links.new(t_("nor_gl_2k.exr", True).outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
    mul = nt.nodes.new("ShaderNodeVectorMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = tint
    nt.links.new(d.outputs[0], mul.inputs[0]); nt.links.new(mul.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.9
    nt.links.new(b.outputs[0], o.inputs[0])
    return m

def camera(loc, target, lens=24, focus=None, fstop=4.0):
    cd = bpy.data.cameras.new("cam"); cd.lens = lens; cd.clip_end = 3000; cd.clip_start = 0.02
    c = bpy.data.objects.new("cam", cd); sc.collection.objects.link(c); sc.camera = c
    c.location = loc
    c.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if focus:
        cd.dof.use_dof = True; cd.dof.focus_distance = focus; cd.dof.aperture_fstop = fstop
    return c

# ------------------------------------------------------------------ looks
def look_tree_below():
    sky_and_sun("kloofendal_48d_partly_cloudy_puresky", sun_az_deg=100.0, sky_strength=1.0, sun_energy=5.0)
    tree = variants(col("tree_small_02", "LOD0"))[0]
    hero(tree, (0.0, 4.0, 0.0), rot=20, scale=2.1, gain=0.10, branch=0.30, leaf=0.35, seed=31)
    g = patch("ground", 0, 4, 40, 40, 40); g.data.materials.append(ground_material(0.6, (0.7, 0.75, 0.6)))
    camera((0.6, -1.5, 1.4), (0.0, 4.6, 7.5), lens=22, focus=7.0, fstop=8.0)

def look_canopy():
    sky_and_sun("kloofendal_48d_partly_cloudy_puresky", sun_az_deg=60.0, sky_strength=1.0, sun_energy=5.0)
    t1 = variants(col("island_tree_01", "LOD0"))[0]; t2 = variants(col("island_tree_02", "LOD0"))[0]
    t3 = variants(col("tree_small_02", "LOD0"))[0]
    hero(t3, (0.8, 2.2, 0.0), rot=200, scale=2.0, gain=0.10, branch=0.3, leaf=0.35, seed=41)
    hero(t1, (-2.6, -1.0, 0.0), rot=80, scale=2.2, gain=0.10, branch=0.3, leaf=0.35, seed=42)
    hero(t2, (2.9, -2.2, 0.0), rot=310, scale=2.4, gain=0.10, branch=0.3, leaf=0.35, seed=43)
    camera((0.0, 0.0, 1.5), (0.15, 0.9, 12.0), lens=18, focus=7.0, fstop=8.0)

def look_sun_flecks():
    az = 125.0
    d = sky_and_sun("qwantani_mid_morning_puresky", sun_az_deg=az, sky_strength=0.8, sun_energy=7.0)
    sc.view_settings.exposure = 0.9
    cx, cy = 0.0, 2.6                                    # middle of the viewed ground
    zf = lambda X, Y: 0.06 * np.sin(X * 1.7) * np.cos(Y * 1.3) + 0.04 * np.sin(X * 4.1 + Y * 2.3)
    g = patch("ground", cx, cy, 60, 60, 240, zf); g.data.materials.append(ground_material(1.1, (0.36, 0.34, 0.26)))
    cover = patch("cover", cx, cy, 9, 7, 60, zf, attrs={"m": lambda X, Y: np.clip(0.55 + 0.5 * np.sin(X * 0.9 + 1) * np.cos(Y * 0.7), 0, 1)})
    cover.hide_render = True; cover.hide_viewport = True
    scatter(cover, [o for o in link_objs("fern_02") if o.type == "MESH"], 1.6, (0.9, 1.6), 1, "ferns", wind="bend", height=0.45, gain=0.5, mask="m")
    scatter(cover, variants(col("moss_01")), 60.0, (1.5, 2.5), 2, "moss", wind="none")
    scatter(cover, variants(col("weed_plant_02", "LOD0")), 2.0, (0.8, 1.3), 3, "weeds", wind="bend", height=0.25, gain=0.6)
    scatter(cover, variants(col("shrub_sorrel_01")), 25.0, (1.2, 2.0), 4, "sorrel", wind="bend", height=0.1, gain=0.6)
    scatter(cover, variants(col("nettle_plant", "LOD0")), 1.0, (1.2, 2.0), 5, "nettles", wind="bend", height=0.3, gain=0.6, mask="m")
    scatter(cover, variants(col("grass_medium_01", "LOD0")), 6.0, (0.6, 1.0), 6, "grass_tufts", wind="bend", height=0.4, gain=0.6, mask="m")
    r = link_objs("rock_moss_set_01")[0]
    rk = bpy.data.objects.new("rock", r.data); sc.collection.objects.link(rk); rk.location = (-2.4, 1.2, -0.45); rk.scale = (0.4,) * 3
    tr = link_objs("dead_tree_trunk")[0]
    tk = bpy.data.objects.new("trunk", tr.data); sc.collection.objects.link(tk); tk.location = (1.9, 0.9, 0.02); tk.rotation_euler = (0, 0, 1.1)
    # the canopy above, off camera, between the sun and the ground in view
    off = Vector((d.x, d.y, 0)).normalized() * (7.5 / math.tan(math.asin(d.z)))
    trees = [variants(col("tree_small_02", "LOD0"))[0], variants(col("island_tree_01", "LOD0"))[0],
             variants(col("island_tree_02", "LOD0"))[0]]
    spots = [(-1.8, 0.6), (2.6, 1.6), (0.4, -2.6)]
    for i, (sx, sy) in enumerate(spots):
        hero(trees[i % 3], (cx + off.x + sx, cy + off.y + sy, 0.0), rot=70 * i, scale=2.2, gain=0.12, branch=0.35,
             leaf=0.45, seed=50 + i, camera=False)
    camera((0.0, -0.7, 1.7), (0.0, 2.4, 0.0), lens=30, focus=3.4, fstop=5.6)

def look_meadow_low():
    sky_and_sun("kloofendal_48d_partly_cloudy_puresky", sun_az_deg=165.0, sky_strength=0.9, sun_energy=6.0)
    sc.view_settings.exposure = 0.9
    zf = lambda X, Y: 0.15 * np.sin(X * 0.3) * np.cos(Y * 0.25)
    g = patch("ground", 0, 25, 80, 60, 120, zf); g.data.materials.append(ground_material(0.6, (0.55, 0.65, 0.45)))
    flowers = lambda X, Y: np.clip(1.2 * np.sin(X * 0.8) * np.sin(Y * 0.6 + 1) + 0.2, 0, 1)
    near = patch("near", 0, 3.2, 7.5, 5.5, 60, zf, attrs={"fl": flowers}); near.hide_render = True; near.hide_viewport = True
    mid = patch("mid", 0, 16, 30, 20, 60, zf); mid.hide_render = True; mid.hide_viewport = True
    gm1 = variants(col("grass_medium_01", "LOD0")); gm2 = variants(col("grass_medium_02"))
    scatter(near, gm1, 110.0, (0.9, 1.5), 1, "grass1", wind="bend", height=0.5)
    scatter(near, gm2, 40.0, (0.9, 1.4), 2, "grass2", wind="bend", height=0.5)
    scatter(near, variants(col("celandine_01", "LOD0")), 14.0, (0.9, 1.3), 3, "celandine", wind="bend", height=0.35, mask="fl")
    scatter(near, variants(col("dandelion_01", "LOD0")), 3.0, (1.0, 1.5), 4, "dandelion", wind="bend", height=0.3, mask="fl")
    scatter(mid, variants(col("grass_medium_01", "LOD1")), 60.0, (1.0, 1.7), 6, "grass_mid", gain=0.9)
    edge = patch("edge", 0, 58, 160, 24, 30); edge.hide_render = True; edge.hide_viewport = True
    scatter(edge, variants(col("fir_tree_01", "LOD0")), 0.045, (0.8, 1.25), 7, "firs", gain=0.05)
    scatter(edge, variants(col("pine_tree_01", "LOD1")), 0.015, (0.8, 1.2), 9, "pines", gain=0.05)
    scatter(edge, variants(col("shrub_02", "LOD1")), 0.25, (1.2, 2.2), 8, "shrubs", gain=0.2)
    scatter(edge, variants(col("fir_sapling_medium", "LOD1")), 0.05, (0.5, 1.0), 10, "saplings", gain=0.1)
    camera((0.0, 0.0, 0.42), (0.0, 12.0, 0.9), lens=35, focus=2.6, fstop=2.8)

{"tree_below": look_tree_below, "canopy": look_canopy, "sun_flecks": look_sun_flecks, "meadow_low": look_meadow_low}[LOOK]()

# ------------------------------------------------------------------ render
t0 = time.time()
if os.environ.get("PROBE"):
    dg = bpy.context.evaluated_depsgraph_get()
    for o in sc.objects:
        if o.type == "MESH" and o.modifiers:
            me = o.evaluated_get(dg).data
            print("PROBE", o.name, len(o.data.vertices), "verts in", len(me.vertices), "verts out", flush=True)
    t1 = time.time()
    for k in range(10):
        sc.frame_set(k); bpy.context.evaluated_depsgraph_get()
    print("PROBE eval", round((time.time() - t1) / 10, 2), "s per frame", flush=True)
    sys.exit(0)
if NFRAMES:
    sc.frame_start, sc.frame_end = 0, NFRAMES - 1
    sc.render.fps = int(FPS)
    sc.render.use_motion_blur = os.environ.get("MBLUR", "1") == "1"; sc.render.motion_blur_shutter = 0.5
    sc.render.use_persistent_data = os.environ.get("PERSIST", "1") == "1"
    os.makedirs(OUT, exist_ok=True)
    sc.render.filepath = os.path.join(OUT, "f")
    bpy.ops.render.render(animation=True)
else:
    sc.render.filepath = OUT
    bpy.ops.render.render(write_still=True)
print("RENDER", round(time.time() - t0, 1), "s", flush=True)
json.dump(dict(look=LOOK, U=U.tolist(), light=LIGHT.tolist(), fps=FPS), open(OUT.rstrip("/\\") + ".drive.json", "w"))
