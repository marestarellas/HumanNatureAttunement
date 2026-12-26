"""Wind for scanned plants in Geometry Nodes, driven by per-frame values from the toolbox.

A control empty carries the wind state of each frame, keyframed from Python:
location.x  distance the gust field has travelled (m), the integral of wind speed
location.y  bend of a plant under a full gust (fraction of its height)
location.z  flutter amplitude (fraction of its height)
rotation.x  time (s), which lets the gust pattern evolve as it travels

``bend`` deforms realized geometry: every point moves downwind by an amount
that grows with the square of its height above the plant's base, scaled by
the gust at its place, plus a small fast flutter. ``rotate`` tilts whole
instances about their base by the gust at their place. Both read the same
gust field, so the near plants and the far ones move with one wind.
"""
import bpy

GUST_SCALE = 9.0       # metres per gust feature
EVOLVE = 0.06          # how fast the gust pattern changes while it travels (per s)


CTRL2 = None          # second control empty: location = (time s, grass oscillation phase rad, its amplitude)


def _loc(N, L, ob):
    oi = N.new("GeometryNodeObjectInfo"); oi.inputs["Object"].default_value = ob; oi.transform_space = "ORIGINAL"
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(oi.outputs["Location"], sep.inputs[0])
    return sep.outputs


def _ctrl_nodes(N, L, ctrl):
    """phase, amp, flutter, time. Time is read from a location channel: a rotation channel
    goes through a rotation socket and wraps at pi."""
    a = _loc(N, L, ctrl); b = _loc(N, L, CTRL2)
    return a[0], a[1], a[2], b[0]


def _math(N, L, op, a, b=None, value=None):
    m = N.new("ShaderNodeMath"); m.operation = op
    for i, x in enumerate((a, b)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            m.inputs[i].default_value = x
        else:
            L.new(x, m.inputs[i])
    return m.outputs[0]


def _gust(N, L, pos, phase, time):
    """Gust strength in [0, 1] at ``pos``: 4D noise over (x - phase, y) and time."""
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(pos, sep.inputs[0])
    x = _math(N, L, "SUBTRACT", sep.outputs[0], phase)
    comb = N.new("ShaderNodeCombineXYZ"); L.new(x, comb.inputs[0]); L.new(sep.outputs[1], comb.inputs[1])
    nz = N.new("ShaderNodeTexNoise"); nz.noise_dimensions = "4D"
    nz.inputs["Scale"].default_value = 1.0 / GUST_SCALE; nz.inputs["Detail"].default_value = 3.0
    L.new(comb.outputs[0], nz.inputs["Vector"])
    L.new(_math(N, L, "MULTIPLY", time, EVOLVE), nz.inputs["W"])
    mr = N.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = 0.38; mr.inputs["From Max"].default_value = 0.72
    mr.clamp = True
    L.new(nz.outputs["Fac"], mr.inputs["Value"])
    return _math(N, L, "POWER", mr.outputs["Result"], 1.5)


def bend_group(ctrl, name="wind_bend"):
    """Group: Geometry, Height (m), Base Z attribute name in 'base_z' (0 if absent), Sway (object) -> Geometry."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    io = ng.interface
    io.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    h_s = io.new_socket("Height", in_out="INPUT", socket_type="NodeSocketFloat"); h_s.default_value = 0.6
    s_s = io.new_socket("Sway", in_out="INPUT", socket_type="NodeSocketObject")
    g_s = io.new_socket("Gain", in_out="INPUT", socket_type="NodeSocketFloat"); g_s.default_value = 1.0
    b_s = io.new_socket("Branch", in_out="INPUT", socket_type="NodeSocketFloat"); b_s.default_value = 0.0
    r_s = io.new_socket("Radius", in_out="INPUT", socket_type="NodeSocketFloat"); r_s.default_value = 3.0
    l_s = io.new_socket("Leaf", in_out="INPUT", socket_type="NodeSocketFloat"); l_s.default_value = 0.0
    io.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    phase, amp, flutter, time = _ctrl_nodes(N, L, ctrl)
    pos = N.new("GeometryNodeInputPosition").outputs[0]
    base = N.new("GeometryNodeInputNamedAttribute"); base.data_type = "FLOAT"; base.inputs["Name"].default_value = "base_z"
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(pos, sep.inputs[0])
    hrel = _math(N, L, "DIVIDE", _math(N, L, "SUBTRACT", sep.outputs[2], base.outputs[0]), gi.outputs["Height"])
    hrel = _math(N, L, "MINIMUM", _math(N, L, "MAXIMUM", hrel, 0.0), 1.2)
    w = _math(N, L, "POWER", hrel, 2.0)
    g = _gust(N, L, pos, phase, time)
    lean = _math(N, L, "MULTIPLY", _math(N, L, "ADD", g, 0.25), amp)                  # fraction of height
    lean = _math(N, L, "MULTIPLY", lean, gi.outputs["Gain"])
    dx = _math(N, L, "MULTIPLY", _math(N, L, "MULTIPLY", lean, w), gi.outputs["Height"])
    dz = _math(N, L, "MULTIPLY", _math(N, L, "MULTIPLY", dx, lean), -0.5)
    # flutter: fast small noise, stronger in gusts and higher up
    fl = N.new("ShaderNodeTexNoise"); fl.noise_dimensions = "4D"; fl.inputs["Scale"].default_value = 1.3
    fl.inputs["Detail"].default_value = 1.0
    L.new(pos, fl.inputs["Vector"]); L.new(_math(N, L, "MULTIPLY", time, 1.6), fl.inputs["W"])
    fl_c = N.new("ShaderNodeVectorMath"); fl_c.operation = "SUBTRACT"; L.new(fl.outputs["Color"], fl_c.inputs[0])
    fl_c.inputs[1].default_value = (0.5, 0.5, 0.5)
    fl_amp = _math(N, L, "MULTIPLY", _math(N, L, "MULTIPLY", flutter, gi.outputs["Height"]),
                   _math(N, L, "MULTIPLY", hrel, _math(N, L, "ADD", g, 0.5)))
    fl_s = N.new("ShaderNodeVectorMath"); fl_s.operation = "SCALE"; L.new(fl_c.outputs[0], fl_s.inputs[0])
    L.new(_math(N, L, "MULTIPLY", fl_amp, gi.outputs["Gain"]), fl_s.inputs["Scale"])
    comb = N.new("ShaderNodeCombineXYZ"); L.new(dx, comb.inputs[0]); L.new(dz, comb.inputs[2])
    add = N.new("ShaderNodeVectorMath"); add.operation = "ADD"; L.new(comb.outputs[0], add.inputs[0]); L.new(fl_s.outputs[0], add.inputs[1])
    # trunk sway of a single tree: the location of its sway empty, times w
    so = N.new("GeometryNodeObjectInfo"); L.new(gi.outputs["Sway"], so.inputs["Object"]); so.transform_space = "ORIGINAL"
    sw = N.new("ShaderNodeVectorMath"); sw.operation = "SCALE"; L.new(so.outputs["Location"], sw.inputs[0]); L.new(w, sw.inputs["Scale"])
    add2 = N.new("ShaderNodeVectorMath"); add2.operation = "ADD"; L.new(add.outputs[0], add2.inputs[0]); L.new(sw.outputs[0], add2.inputs[1])
    # branches: slow, spatially coherent sway that grows away from the trunk axis
    sxy = N.new("ShaderNodeSeparateXYZ"); L.new(pos, sxy.inputs[0])
    rr = _math(N, L, "SQRT", _math(N, L, "ADD", _math(N, L, "MULTIPLY", sxy.outputs[0], sxy.outputs[0]),
                                    _math(N, L, "MULTIPLY", sxy.outputs[1], sxy.outputs[1])))
    rrel = _math(N, L, "MINIMUM", _math(N, L, "DIVIDE", rr, gi.outputs["Radius"]), 1.0)
    br = N.new("ShaderNodeTexNoise"); br.noise_dimensions = "4D"; br.inputs["Scale"].default_value = 0.8
    br.inputs["Detail"].default_value = 1.0
    L.new(pos, br.inputs["Vector"]); L.new(_math(N, L, "MULTIPLY", time, 0.55), br.inputs["W"])
    br_c = N.new("ShaderNodeVectorMath"); br_c.operation = "SUBTRACT"; L.new(br.outputs["Color"], br_c.inputs[0])
    br_c.inputs[1].default_value = (0.5, 0.5, 0.5)
    br_amp = _math(N, L, "MULTIPLY", _math(N, L, "MULTIPLY", amp, gi.outputs["Branch"]),
                   _math(N, L, "MULTIPLY", rrel, _math(N, L, "ADD", g, 0.4)))
    br_s = N.new("ShaderNodeVectorMath"); br_s.operation = "SCALE"; L.new(br_c.outputs[0], br_s.inputs[0])
    L.new(_math(N, L, "MULTIPLY", br_amp, gi.outputs["Radius"]), br_s.inputs["Scale"])
    # leaves: fast small flutter, in the outer crown
    lf = N.new("ShaderNodeTexNoise"); lf.noise_dimensions = "4D"; lf.inputs["Scale"].default_value = 7.0
    lf.inputs["Detail"].default_value = 0.0
    L.new(pos, lf.inputs["Vector"]); L.new(_math(N, L, "MULTIPLY", time, 3.5), lf.inputs["W"])
    lf_c = N.new("ShaderNodeVectorMath"); lf_c.operation = "SUBTRACT"; L.new(lf.outputs["Color"], lf_c.inputs[0])
    lf_c.inputs[1].default_value = (0.5, 0.5, 0.5)
    lf_s = N.new("ShaderNodeVectorMath"); lf_s.operation = "SCALE"; L.new(lf_c.outputs[0], lf_s.inputs[0])
    L.new(_math(N, L, "MULTIPLY", _math(N, L, "MULTIPLY", flutter, gi.outputs["Leaf"]), rrel), lf_s.inputs["Scale"])
    add3 = N.new("ShaderNodeVectorMath"); add3.operation = "ADD"; L.new(add2.outputs[0], add3.inputs[0]); L.new(br_s.outputs[0], add3.inputs[1])
    add4 = N.new("ShaderNodeVectorMath"); add4.operation = "ADD"; L.new(add3.outputs[0], add4.inputs[0]); L.new(lf_s.outputs[0], add4.inputs[1])
    sp = N.new("GeometryNodeSetPosition"); L.new(gi.outputs["Geometry"], sp.inputs["Geometry"]); L.new(add4.outputs[0], sp.inputs["Offset"])
    L.new(sp.outputs[0], go.inputs[0])
    return ng


def rotate_group(ctrl, name="wind_rotate"):
    """Group: Instances, Gain -> Instances tilted downwind about their base by the local gust."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    io = ng.interface
    io.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g_s = io.new_socket("Gain", in_out="INPUT", socket_type="NodeSocketFloat"); g_s.default_value = 1.0
    io.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    phase, amp, flutter, time = _ctrl_nodes(N, L, ctrl)
    pos = N.new("GeometryNodeInputPosition").outputs[0]
    g = _gust(N, L, pos, phase, time)
    ang = _math(N, L, "MULTIPLY", _math(N, L, "MULTIPLY", _math(N, L, "ADD", g, 0.25), amp), gi.outputs["Gain"])
    # flutter as a small wobble per instance
    idx = N.new("GeometryNodeInputIndex")
    wob = N.new("ShaderNodeTexNoise"); wob.noise_dimensions = "4D"; wob.inputs["Scale"].default_value = 0.37
    L.new(pos, wob.inputs["Vector"]); L.new(_math(N, L, "MULTIPLY", time, 1.1), wob.inputs["W"])
    wb = _math(N, L, "MULTIPLY", _math(N, L, "SUBTRACT", wob.outputs["Fac"], 0.5), _math(N, L, "MULTIPLY", flutter, gi.outputs["Gain"]))
    comb = N.new("ShaderNodeCombineXYZ"); L.new(wb, comb.inputs[0]); L.new(ang, comb.inputs[1])
    rot = N.new("GeometryNodeRotateInstances"); rot.inputs["Local Space"].default_value = False
    L.new(gi.outputs["Geometry"], rot.inputs["Instances"]); L.new(comb.outputs[0], rot.inputs["Rotation"])
    L.new(pos, rot.inputs["Pivot Point"])
    L.new(rot.outputs[0], go.inputs[0])
    return ng


def bend2_group(ctrl, name="wind_bend2"):
    """Grass and herbs, natural version. Per-instance attributes stored before realizing:
    base_z, ig (gust at the plant), iph and ik (phase and rate of its own sway).
    Each plant leans with the gust at its place and sways at its own rate, so it
    moves as one piece and its neighbours move out of step."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    io = ng.interface
    io.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    h_s = io.new_socket("Height", in_out="INPUT", socket_type="NodeSocketFloat"); h_s.default_value = 0.6
    g_s = io.new_socket("Gain", in_out="INPUT", socket_type="NodeSocketFloat"); g_s.default_value = 1.0
    io.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    a = _loc(N, L, ctrl); b = _loc(N, L, CTRL2)
    amp, theta, oamp = a[1], b[1], b[2]

    def attr(nm):
        n = N.new("GeometryNodeInputNamedAttribute"); n.data_type = "FLOAT"; n.inputs["Name"].default_value = nm
        return n.outputs[0]
    M = lambda op, x, y=None: _math(N, L, op, x, y)
    pos = N.new("GeometryNodeInputPosition").outputs[0]
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(pos, sep.inputs[0])
    hrel = M("DIVIDE", M("SUBTRACT", sep.outputs[2], attr("base_z")), gi.outputs["Height"])
    w = M("POWER", M("MINIMUM", M("MAXIMUM", hrel, 0.0), 1.2), 2.0)
    th = M("ADD", M("MULTIPLY", theta, attr("ik")), attr("iph"))
    sway = M("ADD", M("SINE", th), M("MULTIPLY", M("SINE", M("ADD", M("MULTIPLY", th, 2.1), M("MULTIPLY", attr("iph"), 1.7))), 0.3))
    side = M("SINE", M("ADD", M("MULTIPLY", th, 1.13), M("MULTIPLY", attr("iph"), 2.0)))
    lean = M("MULTIPLY", M("MULTIPLY", M("ADD", attr("ig"), 0.25), amp), gi.outputs["Gain"])
    osc = M("MULTIPLY", M("MULTIPLY", oamp, gi.outputs["Gain"]), M("ADD", attr("ig"), 0.5))
    fx = M("ADD", lean, M("MULTIPLY", osc, sway))
    dx = M("MULTIPLY", M("MULTIPLY", fx, w), gi.outputs["Height"])
    dy = M("MULTIPLY", M("MULTIPLY", M("MULTIPLY", M("MULTIPLY", osc, side), 0.45), w), gi.outputs["Height"])
    dz = M("MULTIPLY", M("MULTIPLY", dx, fx), -0.5)
    comb = N.new("ShaderNodeCombineXYZ"); L.new(dx, comb.inputs[0]); L.new(dy, comb.inputs[1]); L.new(dz, comb.inputs[2])
    sp = N.new("GeometryNodeSetPosition"); L.new(gi.outputs[0], sp.inputs["Geometry"]); L.new(comb.outputs[0], sp.inputs["Offset"])
    L.new(sp.outputs[0], go.inputs[0])
    return ng


def store_plant_attrs(N, L, points, ctrl, seed):
    """On scatter points: base_z, gust at the point this frame (ig), own phase (iph) and rate (ik)."""
    def store(geom, nm, val, kind="FLOAT"):
        st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = kind; st.domain = "POINT"
        st.inputs["Name"].default_value = nm
        L.new(geom, st.inputs["Geometry"]); L.new(val, st.inputs["Value"])
        return st.outputs[0]
    pos = N.new("GeometryNodeInputPosition").outputs[0]
    sp = N.new("ShaderNodeSeparateXYZ"); L.new(pos, sp.inputs[0])
    phase, amp, flutter, time = _ctrl_nodes(N, L, ctrl)
    g = _gust(N, L, pos, phase, time)
    r1 = N.new("FunctionNodeRandomValue"); r1.data_type = "FLOAT"; r1.inputs["Min"].default_value = 0.0
    r1.inputs["Max"].default_value = 6.2832; r1.inputs["Seed"].default_value = seed + 21
    r2 = N.new("FunctionNodeRandomValue"); r2.data_type = "FLOAT"; r2.inputs["Min"].default_value = 0.75
    r2.inputs["Max"].default_value = 1.3; r2.inputs["Seed"].default_value = seed + 22
    points = store(points, "base_z", sp.outputs[2])
    points = store(points, "ig", g)
    points = store(points, "iph", r1.outputs[0])
    return store(points, "ik", r2.outputs[0])
