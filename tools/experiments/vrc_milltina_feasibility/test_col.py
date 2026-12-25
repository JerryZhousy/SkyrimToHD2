import bpy, numpy as np
me = bpy.data.meshes.new("t")
me.from_pydata([(0,0,0),(1,0,0),(0,1,0),(1,1,0)], [], [(0,1,2),(1,3,2)])
me.update()
print("verts", len(me.vertices), "loops", len(me.loops))
ca = me.color_attributes.new(name="dist", type='FLOAT_COLOR', domain='POINT')
print("type", ca.data_type, "domain", ca.domain, "len", len(ca.data))
arr = np.ones((4,4), dtype=np.float32)
try:
    ca.data.foreach_set("color", arr.reshape(-1)); print("foreach_set color ok")
except Exception as e:
    print("foreach_set color fail", e)
try:
    ca.data.foreach_set("color_srgb", arr.reshape(-1)); print("foreach_set color_srgb ok")
except Exception as e:
    print("foreach_set color_srgb fail", e)
try:
    me.attributes["dist"].data.foreach_set("color", arr.reshape(-1)); print("attr foreach_set ok")
except Exception as e:
    print("attr fail", e)
for i in range(len(ca.data)):
    try:
        ca.data[i].color = (1.0, 0.0, 0.0, 1.0)
    except Exception as e:
        print("item set fail", i, e); break
print("color0", tuple(ca.data[0].color))
