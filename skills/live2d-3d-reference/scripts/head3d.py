"""3D head proxy fitted to the 2D art, rendered at the rig's head angles (S3 ears, owner 2026-11-23).

The front view of the proxy IS the art: every vertex sits at its canvas (x, y) and carries a depth from standard head
proportions scaled by the pupil spacing (63 mm IPD). The face texture is projected from the front; the ears are bent
boards that carry the ear art, hinged where they meet the head, flared so their front projection is exactly the drawing.
Rotating it gives what a real head with these ears would show; ID renders give masks to measure.

usage: blender -b --factory-startup -P work/s3/ear3d/head3d.py -- <data_dir> <out_dir> <poses.json>
poses.json: [{"name": "X+45Y+0", "yaw": 49.9, "pitch": 0.0}, ...]   (deg; yaw + = turn to screen right, pitch + = look up)
writes <out>/<name>_ref.png (art wrapped on the head) and <out>/<name>_id.png (R face art, G ear_r, B ear_l, yellow pupils)
"""
import bpy, json, math, sys
from pathlib import Path
import numpy as np

a = sys.argv[sys.argv.index("--") + 1:]
DATA, OUT, POSES = Path(a[0]), Path(a[1]), json.loads(Path(a[2]).read_text())
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((DATA / "rest.json").read_text())
BOX = R["box"]
RB = (-100, 100, 2300, 1400)   # rendered canvas region (wider than the texture box: turned heads move ~350 px)
E = R["eyes"]
FACE = {int(k): v for k, v in R["face_rows"].items()}
X0 = (E["r"]["cx"] + E["l"]["cx"]) / 2          # canvas x of the pupils' midpoint
Y0 = (E["r"]["cy"] + E["l"]["cy"]) / 2
K = (E["l"]["cx"] - E["r"]["cx"]) / 63.0          # px per mm
U = 100.0                                         # px per Blender unit

# depths in mm behind the pupil plane, by canvas row (standard head, Loomis/anthropometric averages)
def lerp(pts, y):
    ys, vs = zip(*pts)
    return float(np.interp(y, ys, vs))
SIL = [(293, 45), (785, 45), (900, 48), (1000, 58), (1100, 40), (1180, 20), (1235, 8)]   # front-view silhouette (cheek/jaw)
FRONT = [(293, -8), (600, -14), (785, -12), (1000, -8), (1235, -6)]                       # face centre line
EAR_ATTACH = 70.0        # tragus / helix root
EAR_WH = 0.58            # side-view ear width / height
SIDE_END = EAR_ATTACH + 25.0
BACK = [(293, 185), (950, 185), (1060, 110), (1235, 90)]


def P(x, y, depth_mm):   # canvas px + depth -> Blender (x right, y depth away from camera, z up)
    return ((x - X0) / U, depth_mm * K / U, -(y - Y0) / U)


def uv(x, y):
    return ((x - BOX[0]) / BOX[2], 1 - (y - BOX[1]) / BOX[3])


def head_mesh():
    rows = sorted(y for y in FACE if y % 4 == 1 or y in (min(FACE), max(FACE)))
    NF, NS, NB = 48, 8, 24
    verts, uvs, ring = [], [], []
    for y in rows:
        xl, xr = FACE[y]; xc = (xl + xr) / 2; al, ar = xc - xl, xr - xc
        ys, yf = lerp(SIL, y), lerp(FRONT, y); yse = max(ys + 10, SIDE_END if y < 1060 else ys + 10); yb = max(yse + 15, lerp(BACK, y))
        pts = []
        for i in range(NF + 1):                        # front cap, left silhouette -> right silhouette
            f = math.pi * (1 - i / NF); c, s = math.cos(f), math.sin(f)
            x = xc + (ar if c > 0 else al) * math.copysign(abs(c) ** (2 / 2.4), c)
            pts.append((x, ys - (ys - yf) * abs(s) ** (2 / 2.4)))
        for i in range(1, NS):                          # right side, straight back
            pts.append((xr, ys + (yse - ys) * i / NS))
        for i in range(NB + 1):                         # back cap
            f = -math.pi * i / NB; c, s = math.cos(f), math.sin(f)
            pts.append((xc + (ar if c > 0 else al) * c, yse + (yb - yse) * abs(s)))
        for i in range(NS - 1, 0, -1):                  # left side
            pts.append((xl, ys + (yse - ys) * i / NS))
        ring.append(len(verts))
        for x, d in pts:
            verts.append(P(x, y, d)); uvs.append(uv(x, y))
        n = len(pts)
    faces, front = [], []   # front: the face art goes on the front cap only (silhouette to silhouette), skin elsewhere
    for r in range(len(rows) - 1):
        a0, b0 = ring[r], ring[r + 1]
        for i in range(n):
            j = (i + 1) % n
            faces.append((a0 + i, a0 + j, b0 + j, b0 + i)); front.append(i < NF)
    for r, y in ((0, rows[0]), (len(rows) - 1, rows[-1])):   # caps
        c = len(verts); xs = [verts[ring[r] + i] for i in range(n)]
        verts.append(tuple(sum(v[k] for v in xs) / n for k in range(3))); uvs.append(uv(X0, y))
        faces += [(ring[r] + i, ring[r] + (i + 1) % n, c) for i in range(n)]; front += [False] * n
    ob = build("head", verts, faces, uvs)
    ob["front"] = [int(f) for f in front]
    return ob


def ear_rows(s):
    img = bpy.data.images.load(str(DATA / f"rest_ear_{s}.png"))
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1]   # top row first
    alpha = px[..., 3] > 0.5
    out = {}
    for yy in range(h):
        xs = np.nonzero(alpha[yy])[0]
        if len(xs):
            out[yy + BOX[1]] = (xs.min() + BOX[0], xs.max() + BOX[0])
    return out, img


def ear_obj(s):
    rows, img = ear_rows(s)
    face_side = 1 if s == "r" else 0                     # r ear is screen-left: the face is to its right
    ys = sorted(rows)
    H = ys[-1] - ys[0]
    W = EAR_WH * H
    attach = {}
    for y in ys:
        lo, hi = rows[y]
        inner = hi if s == "r" else lo
        edge = FACE.get(y, [None, None])[0 if s == "r" else 1]
        if edge is None:
            attach[y] = inner
        else:
            attach[y] = min(inner, edge) if s == "r" else max(inner, edge)   # art under the face is inside the head
    prot = max(abs((rows[y][0] if s == "r" else rows[y][1]) - attach[y]) for y in ys)
    psi = math.asin(min(1.0, prot / W))
    verts, uvs, faces, NC = [], [], [], 16
    sel = [y for y in ys if (y - ys[0]) % 3 == 0] + ([ys[-1]] if (ys[-1] - ys[0]) % 3 else [])
    for y in sel:
        outer = rows[y][0] if s == "r" else rows[y][1]
        for i in range(NC + 1):
            x = attach[y] + (outer - attach[y]) * i / NC
            verts.append(P(x, y, EAR_ATTACH + abs(x - attach[y]) / math.tan(psi) / K)); uvs.append(uv(x, y))
    for r in range(len(sel) - 1):
        for i in range(NC):
            a0, b0 = r * (NC + 1), (r + 1) * (NC + 1)
            faces.append((a0 + i, a0 + i + 1, b0 + i + 1, b0 + i))
    print(f"ear_{s}: height {H} px, true width {W:.0f} px, sticks out {prot} px -> flare {math.degrees(psi):.1f} deg from the head side")
    return build(f"ear_{s}", verts, faces, uvs), img, math.degrees(psi)


def build(name, verts, faces, uvs):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces); me.update()
    layer = me.uv_layers.new()
    for poly in me.polygons:
        for li in poly.loop_indices:
            layer.data[li].uv = uvs[me.loops[li].vertex_index]
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def disc(name, x, y, r=8):
    n = 16
    d = 0.0   # on the pupil plane; measured in the "ears" pass, where the head is hidden
    verts = [P(x, y, d)] + [P(x + r * math.cos(2 * math.pi * i / n), y + r * math.sin(2 * math.pi * i / n), d) for i in range(n)]
    return build(name, verts, [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], [(0, 0)] * (n + 1))


def mat(name, color=None, image=None, alpha_clip=False):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    if color is not None:
        em.inputs["Color"].default_value = (*color, 1.0)
    if image is None:
        nt.links.new(em.outputs[0], out.inputs["Surface"]); return m
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = image
    tex.interpolation = "Closest" if alpha_clip else "Linear"
    if color is None:
        nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mix = nt.nodes.new("ShaderNodeMixShader")
    if alpha_clip:
        gt = nt.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.5
        nt.links.new(tex.outputs["Alpha"], gt.inputs[0]); nt.links.new(gt.outputs[0], mix.inputs[0])
    else:
        nt.links.new(tex.outputs["Alpha"], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def main():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0; sc.cycles.transparent_max_bounces = 16
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = RB[2], RB[3], 100
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = "ORTHO"; cam.data.ortho_scale = max(RB[2], RB[3]) / U
    cx, cy = RB[0] + RB[2] / 2, RB[1] + RB[3] / 2
    cam.location = ((cx - X0) / U, -30.0, -(cy - Y0) / U); cam.rotation_euler = (math.pi / 2, 0, 0)

    pivot = bpy.data.objects.new("pivot", None); sc.collection.objects.link(pivot)
    pivot.location = (0.0, 85.0 * K / U, -(1050 - Y0) / U)   # neck top, mid-depth of the head
    pivot.rotation_mode = "XYZ"   # pitch about the head's own x, then yaw about the vertical
    bpy.context.view_layer.update()   # else matrix_world is still identity below and every child shifts by the pivot's location
    head = head_mesh()
    # skin colour: the face art just inside its edge at ear height
    tex = bpy.data.images.load(str(DATA / "rest_headtex.png"))
    tw, th = tex.size
    tp = np.array(tex.pixels[:], dtype=np.float32).reshape(th, tw, 4)[::-1]
    samp = [tp[y - BOX[1], FACE[y][0] - BOX[0] + 25, :3] for y in range(850, 950, 5) if y in FACE]
    skin = tuple(float(v) for v in np.median(samp, 0))
    # project the face art onto front-facing polygons, plain skin elsewhere
    import bmesh
    bm = bmesh.new(); bm.from_mesh(head.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(head.data); bm.free(); head.data.update()
    head.data.materials.append(None); head.data.materials.append(None)
    for poly, f in zip(head.data.polygons, head["front"]):   # recalc_face_normals keeps polygon order
        poly.material_index = 0 if f else 1
    faceimg = bpy.data.images.load(str(DATA / "rest_face.png"))
    ears, flare = {}, {}
    for s in "rl":
        ears[s], img, flare[s] = ear_obj(s)
        ears[s].data.materials.append(None)
        ears[s]["img"] = img.name
    eyes = [disc(f"pupil_{s}", E[s]["cx"], E[s]["cy"]) for s in "rl"]
    for ob in [head, *ears.values(), *eyes]:
        ob.parent = pivot
        ob.matrix_parent_inverse = pivot.matrix_world.inverted()
    M = {"ref": {"head": [mat("face_ref", image=tex), mat("skin_ref", color=skin)],
                 **{s: mat(f"ear_{s}_ref", image=bpy.data.images[ears[s]["img"]]) for s in "rl"}, "eye": None},
         "id": {"head": [mat("face_id", color=(1, 0, 0), image=faceimg, alpha_clip=True), mat("skin_id", color=(0, 0, 0))],
                "r": mat("ear_r_id", color=(0, 1, 0), image=bpy.data.images[ears["r"]["img"]], alpha_clip=True),
                "l": mat("ear_l_id", color=(0, 0, 1), image=bpy.data.images[ears["l"]["img"]], alpha_clip=True),
                "eye": mat("eye_id", color=(1, 1, 0))}}
    M["ears"] = M["id"]
    # face_id: the art region in red, but the skin under it must still be opaque black -> mix over black instead of transparent
    nt = M["id"]["head"][0].node_tree
    tr = next(n for n in nt.nodes if n.type == "BSDF_TRANSPARENT"); blk = nt.nodes.new("ShaderNodeEmission")
    blk.inputs["Color"].default_value = (0, 0, 0, 1)
    mix = next(n for n in nt.nodes if n.type == "MIX_SHADER"); nt.links.new(blk.outputs[0], mix.inputs[1]); nt.nodes.remove(tr)
    for p in POSES:
        pivot.rotation_euler = (-math.radians(p["pitch"]), 0.0, math.radians(p["yaw"]))
        for kind in ("ref", "id", "ears"):   # ears: the ID pass with the head hidden (whole ears, unoccluded)
            head.hide_render = kind == "ears"
            kind_m = "id" if kind == "ears" else kind
            head.data.materials[0], head.data.materials[1] = M[kind_m]["head"]
            for s in "rl":
                ears[s].data.materials[0] = M[kind_m][s]
            for e in eyes:
                e.hide_render = M[kind_m]["eye"] is None
                if M[kind_m]["eye"] is not None:
                    e.data.materials.clear(); e.data.materials.append(M[kind_m]["eye"])
            sc.cycles.samples = 16 if kind == "ref" else 1
            try:
                sc.cycles.filter_width = 1.5 if kind == "ref" else 0.01
            except AttributeError:
                pass
            sc.render.filepath = str(OUT / f"{p['name']}_{kind}.png")
            bpy.ops.render.render(write_still=True)
        print("rendered", p["name"], flush=True)
    (OUT / "proxy.json").write_text(json.dumps({"render_box": RB, "px_per_mm": K, "flare_deg": flare, "skin": skin, "ear_attach_mm": EAR_ATTACH,
                                                "sil_mm": SIL, "front_mm": FRONT}, indent=1))


main()
