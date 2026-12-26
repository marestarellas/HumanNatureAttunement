"""Report mesh islands and materials of the tree assets (Blender side)."""
import bpy, sys, numpy as np
ROOT = "C:/Users/skite/tools/assets/polyhaven"
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
for asset, lods in (("tree_small_02", ("LOD0", "LOD1", "LOD2")), ("island_tree_01", ("LOD0", "LOD1")), ("island_tree_02", ("LOD0", "LOD1"))):
    for lod in lods:
        name = f"{asset}_{lod}"
        with bpy.data.libraries.load(f"{ROOT}/models/{asset}/{asset}_2k.blend", link=True) as (src, dst):
            dst.collections = [n for n in src.collections if n == name]
        c = dst.collections[0]
        src_o = [o for o in c.all_objects if o.type == "MESH" and "geometry_nodes" not in o.name][0]
        ob = bpy.data.objects.new("probe", src_o.data); sc.collection.objects.link(ob)
        ng = bpy.data.node_groups.new("isl", "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        N, L = ng.nodes, ng.links
        gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
        mi = N.new("GeometryNodeInputMeshIsland")
        st = N.new("GeometryNodeStoreNamedAttribute"); st.data_type = "INT"; st.domain = "POINT"
        st.inputs["Name"].default_value = "isl"
        L.new(gi.outputs[0], st.inputs["Geometry"]); L.new(mi.outputs["Island Index"], st.inputs["Value"])
        L.new(st.outputs[0], go.inputs[0])
        ob.modifiers.new("isl", "NODES").node_group = ng
        dg = bpy.context.evaluated_depsgraph_get()
        me = ob.evaluated_get(dg).to_mesh()
        n = len(me.vertices)
        isl = np.empty(n, np.int32); me.attributes["isl"].data.foreach_get("value", isl)
        co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        cnt = np.bincount(isl)
        mats = [m.name if m else None for m in src_o.data.materials]
        pm = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", pm)
        print("ISL", name, "verts", n, "islands", cnt.size, "sizes p50/p90/max", int(np.median(cnt)), int(np.percentile(cnt, 90)), int(cnt.max()),
              "mats", mats, "faces per mat", np.bincount(pm).tolist(), "dims", [round(v, 2) for v in src_o.dimensions], flush=True)
        big = np.argsort(cnt)[::-1][:3]
        for b in big:
            p = co[isl == b]
            print("   big island", int(b), int(cnt[b]), "z", round(float(p[:, 2].min()), 2), round(float(p[:, 2].max()), 2), flush=True)
        ob.evaluated_get(dg).to_mesh_clear()
        bpy.data.objects.remove(ob)
