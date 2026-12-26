"""Natural wind for a scanned tree: rigid leaves, resonant branches, a swaying trunk (Blender side).

The motion is built like a real tree's. The trunk is a damped oscillator that
leans with the wind. Branches are a few damped oscillators at their own
frequencies, each loaded by its own gusts, mixed with weights that vary
smoothly over the crown, so neighbouring twigs move together and distant
ones differently. Every leaf is a rigid body: it rides with its branch at its
own centre and twists about a random axis at a flutter rate that rises with
the wind, with its own phase. Nothing in the mesh is stretched by noise.

Static per-vertex weights are computed once in numpy and stored on a copy of
the mesh. The per-frame state lives on empties keyframed from the drive, so
the Geometry Nodes graph per frame is a few multiply-adds and one rotation.
"""
import bpy
import numpy as np

U_REF = 4.0


def _keys(ob, path, values, index):
    """Keyframe ``ob.<path>[index]`` with one value per frame, linearly interpolated."""
    if ob.animation_data is None:
        ob.animation_data_create()
    if ob.animation_data.action is None:
        ob.animation_data.action = bpy.data.actions.new(ob.name + "_act")
    act = ob.animation_data.action
    try:
        fc = act.fcurves.new(path, index=index)
    except Exception:                                    # layered actions (Blender 4.4+)
        fc = act.fcurve_ensure_for_datablock(ob, path, index=index)
    n = len(values)
    fc.keyframe_points.add(n)
    co = np.empty(2 * n, np.float32); co[0::2] = np.arange(n); co[1::2] = values
    fc.keyframe_points.foreach_set("co", co)
    fc.keyframe_points.foreach_set("interpolation", np.full(n, 1, np.int32))   # LINEAR
    fc.update()


def _islands(mesh):
    """Island index per vertex, through a throwaway Geometry Nodes evaluation."""
    sc = bpy.context.scene
    ob = bpy.data.objects.new("_isl", mesh); sc.collection.objects.link(ob)
    ng = bpy.data.node_groups.new("_isl", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = "INT"; st.domain = "POINT"
    st.inputs["Name"].default_value = "isl"
    L.new(gi.outputs[0], st.inputs["Geometry"]); L.new(N.new("GeometryNodeInputMeshIsland").outputs["Island Index"], st.inputs["Value"])
    L.new(st.outputs[0], go.inputs[0])
    ob.modifiers.new("_isl", "NODES").node_group = ng
    dg = bpy.context.evaluated_depsgraph_get()
    me = ob.evaluated_get(dg).to_mesh()
    isl = np.empty(len(me.vertices), np.int32); me.attributes["isl"].data.foreach_get("value", isl)
    ob.evaluated_get(dg).to_mesh_clear()
    bpy.data.objects.remove(ob); bpy.data.node_groups.remove(ng)
    return isl


def _field(p, rng, n_osc, wavelength):
    """``n_osc`` smooth random scalar fields of unit variance at points ``p`` (sum of plane waves)."""
    out = np.zeros((len(p), n_osc), np.float32)
    for k in range(n_osc):
        acc = np.zeros(len(p), np.float64)
        for _ in range(6):
            d = rng.normal(size=3); d /= np.linalg.norm(d)
            lam = wavelength * rng.uniform(0.6, 1.6)
            acc += np.cos(2 * np.pi * (p @ d) / lam + rng.uniform(0, 2 * np.pi))
        out[:, k] = acc / np.sqrt(3.0)
    return out


def prepare(src_mesh, seed=0, leaf_mat="leaves", wavelength=1.6):
    """Copy of ``src_mesh`` with the static wind weights stored as attributes."""
    rng = np.random.default_rng(seed)
    me = src_mesh.copy(); me.name = src_mesh.name + f"_wind{seed}"
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(np.float64)
    isl = _islands(me)
    cnt = np.bincount(isl).astype(np.float64)
    ctr = np.stack([np.bincount(isl, co[:, k]) / cnt for k in range(3)], 1)
    # leaf vertices: those of faces with the leaf material
    mats = [m.name if m else "" for m in me.materials]
    leaf_idx = [i for i, m in enumerate(mats) if leaf_mat in m]
    pm = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", pm)
    ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", lt)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
    face_of_loop = np.repeat(np.arange(len(pm)), lt)
    is_leaf = np.zeros(n, bool); is_leaf[lv[np.isin(pm[face_of_loop], leaf_idx)]] = True
    trunk = isl == np.argmax(cnt)
    H = float(co[:, 2].max()); R = float(np.percentile(np.hypot(co[:, 0], co[:, 1]), 98))
    # a leaf moves with its own centre, wood with its own position
    anchor = np.where(is_leaf[:, None], ctr[isl], co)
    hrel = np.clip(anchor[:, 2] / H, 0, 1.2)
    rrel = np.clip(np.hypot(anchor[:, 0], anchor[:, 1]) / R, 0, 1)
    wb = np.where(trunk, 0.0, rrel ** 1.2 * np.clip(hrel / 0.5, 0, 1))
    ax = _field(anchor, rng, 3, wavelength) * wb[:, None]
    ay = _field(anchor + 17.0, rng, 3, wavelength) * wb[:, None]
    n_isl = cnt.size
    lph = rng.uniform(0, 2 * np.pi, n_isl)[isl]
    lk = rng.uniform(0.7, 1.35, n_isl)[isl]
    axis = rng.normal(size=(n_isl, 3)); axis[:, 2] *= 0.5
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    la = np.where(is_leaf, 0.55 + 0.45 * rrel, 0.0)

    def put(name, vals, kind):
        a = me.attributes.new(name, kind, "POINT")
        a.data.foreach_set("vector" if kind == "FLOAT_VECTOR" else "value", np.asarray(vals, np.float32).ravel())
    put("w_c", ctr[isl], "FLOAT_VECTOR"); put("w_ax", ax, "FLOAT_VECTOR"); put("w_ay", ay, "FLOAT_VECTOR")
    put("w_h2", np.clip(co[:, 2] / H, 0, 1.2) ** 2, "FLOAT"); put("w_la", la, "FLOAT")
    put("w_lph", lph, "FLOAT"); put("w_lk", lk, "FLOAT"); put("w_lax", axis[isl], "FLOAT_VECTOR")
    return me, dict(H=H, R=R, n_islands=int(n_isl), leaf_share=float(is_leaf.mean()))


def state(U, fps, H_world, dr, seed=0, sub=8, osc=None):
    """Per-frame state of one tree from the wind speed ``U`` (m/s, one value per frame).

    Returns trunk (n, 2) in metres, branch x and y (n, 3) in metres, leaf phase
    (rad) and leaf angle amplitude (rad).
    """
    n_out = len(U)
    pre = int(round(12 * fps))                         # pre-roll so every oscillator starts in its steady state
    U = np.r_[np.full(pre, float(np.mean(U[: int(2 * fps) + 1]))), U]
    n = len(U); fs = fps * sub
    Uf = np.interp(np.arange(n * sub) / fs, np.arange(n) / fps, U)
    o = dict(trunk_zeta=0.25, branch_f=(0.85, 1.2, 1.7), branch_zeta=0.4, branch_gain=0.05, gust=0.08,
             leaf_amp=0.30, leaf_f0=1.0, leaf_fu=0.55)
    o.update(osc or {})
    g = lambda s, c=0.05, h=3.0: dr.gust_noise(len(Uf) + 64, fs, s, c, h)[:len(Uf)]
    F = lambda s: (Uf * (1 + o["gust"] * g(s)) / U_REF) ** 2
    f0 = 0.45 * 5.0 / max(H_world, 2.0) + 0.25
    tx = dr._oscillators(F(seed)[:, None], [f0], o["trunk_zeta"], 0.012 * H_world, fs)[:, 0]
    ty = dr._oscillators((0.4 * g(seed + 1) * F(seed))[:, None], [f0 * 1.07], o["trunk_zeta"], 0.008 * H_world, fs)[:, 0]
    bf = np.asarray(o["branch_f"], float)
    bx = dr._oscillators(np.stack([F(seed + 10 + k) for k in range(3)], 1), bf, o["branch_zeta"], o["branch_gain"], fs)
    by = dr._oscillators(np.stack([0.6 * g(seed + 20 + k) * F(seed + 10 + k) for k in range(3)], 1), bf * 1.08,
                         o["branch_zeta"], o["branch_gain"], fs)
    # leaves: flutter rate and angle grow with the local wind, no resonance
    ul = Uf * (1 + 0.5 * o["gust"] * g(seed + 30, 0.3, 4.0))
    rate = o["leaf_f0"] + o["leaf_fu"] * np.maximum(ul, 0)
    lph = 2 * np.pi * np.cumsum(rate) / fs
    lamp = o["leaf_amp"] * np.clip(ul / U_REF, 0, 2.0)
    d = lambda x: x[::sub][:n][pre:pre + n_out]
    if o.get("mode", "physical") == "am":
        return _state_am(Uf, fs, f0, H_world, dr, seed, o, g, d)
    return dict(trunk=np.stack([d(tx), d(ty)], 1), bx=d(bx), by=d(by), leaf_phase=d(lph), leaf_amp=d(lamp))


def _flat(x, fs, win_s=2.0):
    """``x`` divided by its own smoothed envelope: the same motion at a steady strength."""
    n = len(x)
    H = np.zeros(n); H[0] = 1                            # analytic-signal envelope
    if n % 2 == 0: H[n // 2] = 1; H[1:n // 2] = 2
    else: H[1:(n + 1) // 2] = 2
    env = np.abs(np.fft.ifft(np.fft.fft(x) * H))
    k = int(win_s * fs); ker = np.ones(k) / k
    env = np.convolve(np.r_[np.full(k, env[:k].mean()), env, np.full(k, env[-k:].mean())], ker, "same")[k:-k]
    return x / (env + 1e-9) * env.mean()


def _state_am(Uf, fs, f0, H_world, dr, seed, o, g, d):
    """Carrier and envelope. The trees move as in a steady gusty wind (the carrier),
    held at a steady strength, and the drive sets how strongly they move (the
    envelope), the way the 1/f stimuli of Waschke et al. modulate a carrier."""
    Ub = float(np.mean(Uf))
    env = Uf / Ub
    gc = o.get("carrier_gust", 0.35)
    Fc = lambda s: (Ub * (1 + gc * g(s)) / U_REF) ** 2
    bf = np.asarray(o["branch_f"], float)
    cx = dr._oscillators(np.stack([Fc(seed + 10 + k) for k in range(3)], 1), bf, o["branch_zeta"], o["branch_gain"], fs)
    cy = dr._oscillators(np.stack([0.6 * g(seed + 20 + k) * Fc(seed + 10 + k) for k in range(3)], 1), bf * 1.08,
                         o["branch_zeta"], o["branch_gain"], fs)
    cx = cx - cx.mean(0); cy = cy - cy.mean(0)
    bx = np.stack([_flat(cx[:, k], fs) for k in range(3)], 1) * env[:, None]
    by = np.stack([_flat(cy[:, k], fs) for k in range(3)], 1) * env[:, None]
    tc = dr._oscillators(Fc(seed)[:, None], [f0], o["trunk_zeta"], 0.012 * H_world, fs)[:, 0]
    lean = tc.mean()
    tx = lean + _flat(tc - lean, fs) * env
    ty = _flat(dr._oscillators((0.4 * g(seed + 1) * Fc(seed))[:, None], [f0 * 1.07], o["trunk_zeta"],
                               0.008 * H_world, fs)[:, 0], fs) * env
    rate = o["leaf_f0"] + o["leaf_fu"] * Ub * env ** 0.3
    lph = 2 * np.pi * np.cumsum(rate) / fs
    lamp = o["leaf_amp"] * (Ub / U_REF) * env
    return dict(trunk=np.stack([d(tx), d(ty)], 1), bx=d(bx), by=d(by), leaf_phase=d(lph), leaf_amp=d(lamp))


def build(ob, state, name):
    """Empties keyframed from ``state`` and the Geometry Nodes modifier that reads them."""
    sc = bpy.context.scene
    mk = lambda tag: (lambda e: (sc.collection.objects.link(e), e)[1])(bpy.data.objects.new(f"{name}_{tag}", None))
    e_t, e_x, e_y, e_l = mk("trunk"), mk("bx"), mk("by"), mk("leaf")
    s = ob.scale[0]                                      # metres of motion -> object units
    for i in range(2): _keys(e_t, "location", state["trunk"][:, i] / s, i)
    for i in range(3):
        _keys(e_x, "location", state["bx"][:, i] / s, i); _keys(e_y, "location", state["by"][:, i] / s, i)
    _keys(e_l, "location", state["leaf_phase"], 0); _keys(e_l, "location", state["leaf_amp"], 1)

    ng = bpy.data.node_groups.new(name + "_wind", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")

    def loc(e):
        oi = N.new("GeometryNodeObjectInfo"); oi.inputs["Object"].default_value = e; oi.transform_space = "ORIGINAL"
        return oi.outputs["Location"]

    def attr(nm, kind="FLOAT"):
        a = N.new("GeometryNodeInputNamedAttribute"); a.data_type = kind; a.inputs["Name"].default_value = nm
        return a.outputs[0]

    def vm(op, a, b=None, **kw):
        m = N.new("ShaderNodeVectorMath"); m.operation = op
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (tuple, list)): m.inputs[i].default_value = x
            else: L.new(x, m.inputs[i])
        for k, v in kw.items():
            if isinstance(v, (int, float)): m.inputs[k].default_value = v
            else: L.new(v, m.inputs[k])
        return m.outputs["Value" if op in ("DOT_PRODUCT", "LENGTH") else "Vector"]

    def fm(op, a, b=None):
        m = N.new("ShaderNodeMath"); m.operation = op
        for i, x in enumerate((a, b)):
            if x is None: continue
            if isinstance(x, (int, float)): m.inputs[i].default_value = x
            else: L.new(x, m.inputs[i])
        return m.outputs[0]

    def xyz(x, y, z):
        c = N.new("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            if isinstance(v, (int, float)): c.inputs[i].default_value = v
            else: L.new(v, c.inputs[i])
        return c.outputs[0]

    pos = N.new("GeometryNodeInputPosition").outputs[0]
    trunk = vm("SCALE", loc(e_t), None, Scale=attr("w_h2"))
    bx = vm("DOT_PRODUCT", attr("w_ax", "FLOAT_VECTOR"), loc(e_x))
    by = vm("DOT_PRODUCT", attr("w_ay", "FLOAT_VECTOR"), loc(e_y))
    sag = fm("MULTIPLY", fm("ADD", fm("ABSOLUTE", bx), fm("ABSOLUTE", by)), -0.3)
    branch = xyz(bx, by, sag)
    # leaf twist about its centre
    sl = N.new("ShaderNodeSeparateXYZ"); L.new(loc(e_l), sl.inputs[0])
    th = fm("ADD", fm("MULTIPLY", sl.outputs[0], attr("w_lk")), attr("w_lph"))
    wav = fm("ADD", fm("SINE", th), fm("MULTIPLY", fm("SINE", fm("ADD", fm("MULTIPLY", th, 2.3), attr("w_lph"))), 0.35))
    ang = fm("MULTIPLY", fm("MULTIPLY", wav, sl.outputs[1]), attr("w_la"))
    vr = N.new("ShaderNodeVectorRotate"); vr.rotation_type = "AXIS_ANGLE"
    L.new(pos, vr.inputs["Vector"]); L.new(attr("w_c", "FLOAT_VECTOR"), vr.inputs["Center"])
    L.new(attr("w_lax", "FLOAT_VECTOR"), vr.inputs["Axis"]); L.new(ang, vr.inputs["Angle"])
    twist = vm("SUBTRACT", vr.outputs[0], pos)
    off = vm("ADD", vm("ADD", trunk, branch), twist)
    sp = N.new("GeometryNodeSetPosition")
    L.new(gi.outputs[0], sp.inputs["Geometry"]); L.new(off, sp.inputs["Offset"]); L.new(sp.outputs[0], go.inputs[0])
    ob.modifiers.new("wind", "NODES").node_group = ng
    return ng
