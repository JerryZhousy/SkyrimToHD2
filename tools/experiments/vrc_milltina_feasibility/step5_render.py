import bpy, sys, math
from pathlib import Path
import numpy as np
from mathutils import Vector

OUT = Path(r"D:/Projects/SkyrimToHD2/_work/_vrc_inspect")
PDIR = OUT / "panels"
PDIR.mkdir(exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.render.film_transparent = False
sc.render.image_settings.file_format = 'PNG'
sc.view_settings.view_transform = 'Standard'
world = bpy.data.worlds.new("W"); sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs[0].default_value = (0.93, 0.94, 0.97, 1.0)
bg.inputs[1].default_value = 0.42

def make_mat_clay(name, color=(0.55, 0.57, 0.62, 1.0), rough=0.58):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = rough
    return m

def make_mat_tex(name, img_path):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.85
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.12
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(img_path))
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m

def make_mat_emission_attr(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "dist"
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], outn.inputs["Surface"])
    return m

def make_mat_alpha(name, color=(0.10, 0.72, 0.85, 1.0), alpha=0.32):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = 0.4
    bsdf.inputs["Alpha"].default_value = alpha
    m.surface_render_method = 'BLENDED'
    return m

def add_mesh(name, verts, tris, mat=None, uvs=None, colors=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], [tuple(int(x) for x in t) for t in tris])
    me.update()
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32).reshape(-1))
    if colors is not None:
        ca = me.color_attributes.new("dist", 'FLOAT_COLOR', 'POINT')
        cols_np = np.asarray(colors, dtype=np.float32)
        try:
            ca.data.foreach_set("color", cols_np.reshape(-1))
        except Exception:
            for i, c in enumerate(cols_np):
                ca.data[i].color = (float(c[0]), float(c[1]), float(c[2]), float(c[3]))
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    if mat is not None:
        me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    return ob

def heat_colors(d):
    stops = [(0.0, (0.12, 0.35, 0.95)), (0.010, (0.12, 0.35, 0.95)), (0.020, (0.10, 0.80, 0.85)),
             (0.040, (0.98, 0.82, 0.15)), (0.060, (0.90, 0.15, 0.12)), (0.20, (0.90, 0.15, 0.12))]
    xs = [s[0] for s in stops]
    cols = np.zeros((len(d), 4), dtype=np.float32)
    for c in range(3):
        ys = [s[1][c] for s in stops]
        cols[:, c] = np.interp(d, xs, ys)
    cols[:, 3] = 1.0
    return cols

# ---------- build objects ----------
mat_clay = make_mat_clay("clay")
mat_body_tex = make_mat_tex("body_tex", OUT / "Milltina_Body.png")
mat_face_tex = make_mat_tex("face_tex", OUT / "Milltina_Face.png")
mat_heat = make_mat_emission_attr("heat")
mat_alpha = make_mat_alpha("vrc_alpha")

# HD2 body units 0..4
hd2_objs = []
off = 0
for i in range(5):
    d = np.load(OUT / f"hd2_mesh_{i}.npz")
    ob = add_mesh(f"hd2_body_{i}", d["pts"], d["tris"], mat_clay)
    hd2_objs.append(ob)
# HD2 head+hair unit 5
d5 = np.load(OUT / "hd2_mesh_5.npz")
hd2_head = add_mesh("hd2_head", d5["pts"], d5["tris"], mat_clay)

# VRC body warped textured
rb = np.load(OUT / "vrc_body_render.npz")
vrc_tex = add_mesh("vrc_body_tex", rb["pts"], rb["tris"], mat_body_tex, uvs=rb["tri_uv"])
# heat
ds = np.load(OUT / "dist_stats.npz")
cols = heat_colors(ds["d_w"].astype(np.float64))
vrc_heat = add_mesh("vrc_body_heat", rb["pts"], rb["tris"], mat_heat, colors=cols)
# overlay alpha
vrc_alpha = add_mesh("vrc_body_alpha", rb["pts"], rb["tris"], mat_alpha)

# VRC face warped
rf = np.load(OUT / "vrc_face_warped.npz", allow_pickle=True)
lv, lt, ls, uvs, mi = rf["loop_verts"], rf["loop_total"], rf["loop_start"], rf["uvs"], rf["mat_idx"]
ftris, fuv = [], []
for st, tt in zip(ls, lt):
    if tt == 3:
        ftris.append(lv[st:st + 3]); fuv.append(uvs[st:st + 3])
    elif tt == 4:
        a, b, c, d = lv[st:st + 4]
        ftris.append((a, b, c)); fuv.append(uvs[[st, st + 1, st + 2]])
        ftris.append((a, c, d)); fuv.append(uvs[[st, st + 2, st + 3]])
ftris = np.array(ftris, np.int64); fuv = np.array(fuv, np.float32)
vrc_face = add_mesh("vrc_face", rf["pts"], ftris, mat_face_tex, uvs=fuv)

# ---------- camera & light ----------
cam_data = bpy.data.cameras.new("Cam"); cam_data.type = 'ORTHO'
cam = bpy.data.objects.new("Cam", cam_data)
bpy.context.collection.objects.link(cam); sc.camera = cam
sun_data = bpy.data.lights.new("Sun", 'SUN'); sun_data.energy = 1.5
sun = bpy.data.objects.new("Sun", sun_data)
bpy.context.collection.objects.link(sun)
fill_data = bpy.data.lights.new("Fill", 'SUN'); fill_data.energy = 0.45
fill = bpy.data.objects.new("Fill", fill_data)
bpy.context.collection.objects.link(fill)

VIEW_DIR = {"front": Vector((0, 1, 0)), "side": Vector((1, 0, 0)), "back": Vector((0, -1, 0))}

def set_view(view, center, ortho):
    d = VIEW_DIR[view]
    cam.location = Vector(center) + d * 6.0
    cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    cam_data.ortho_scale = ortho
    # key light: from camera side, up-left
    side = Vector((-d.y, d.x, 0))
    key_dir = (d * 1.0 + Vector((0, 0, 0.55)) + side * 0.45).normalized()
    sun.rotation_euler = (-key_dir).to_track_quat('-Z', 'Y').to_euler()
    fill_dir = (d * 1.0 + Vector((0, 0, 0.2)) - side * 0.7).normalized()
    fill.rotation_euler = (-fill_dir).to_track_quat('-Z', 'Y').to_euler()

ALL = [o for o in bpy.data.objects if o.type == 'MESH']
def show(objs):
    for o in ALL:
        o.hide_render = o not in objs

def render(name, objs, view, center, ortho, res):
    show(objs)
    set_view(view, center, ortho)
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = str(PDIR / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", name)

BC = (0, 0.02, 0.83); BO = 1.93; BRES = (480, 840)
HC = (0, 0.0, 1.78); HO = 0.52; HRES = (480, 520)

for v in ("front", "side", "back"):
    render(f"hd2_{v}", hd2_objs, v, BC, BO, BRES)
    render(f"vrc_{v}", [vrc_tex], v, BC, BO, BRES)
    render(f"heat_{v}", [vrc_heat], v, BC, BO, BRES)
    render(f"overlay_{v}", hd2_objs + [vrc_alpha], v, BC, BO, BRES)
for v in ("front", "side"):
    render(f"hd2head_{v}", [hd2_head], v, HC, HO, HRES)
    render(f"vrcface_{v}", [vrc_face], v, HC, HO, HRES)
print("DONE")
