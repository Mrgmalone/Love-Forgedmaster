"""
KEEPERS OF THE WAY — 3D logo production scene (Blender / Cycles, run via the `bpy` module).
Usage: python3 build_logo.py <out_prefix> <width> <samples>
Geometry is traced from reference/official_logo_with_text.png (pixel space 1024x1536).
"""
import sys, math, os
import numpy as np
import cv2
import bpy, bmesh
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from scipy.spatial import Delaunay, cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "test")
WIDTH = int(sys.argv[2]) if len(sys.argv) > 2 else 600
SAMPLES = int(sys.argv[3]) if len(sys.argv) > 3 else 48
HEIGHT = WIDTH * 3 // 2
S = 0.01


def X(px): return (px - 512) * S
def Z(py): return (768 - py) * S


# ------------------------------------------------------------------ scene reset
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# ------------------------------------------------------------------ geometry helpers
def catmull(pts, n=22, closed=True):
    pts = np.array(pts, float)
    N = len(pts)
    out = []
    rng = range(N) if closed else range(N - 1)
    for i in rng:
        if closed:
            p0 = pts[(i - 1) % N]; p1 = pts[i]; p2 = pts[(i + 1) % N]; p3 = pts[(i + 2) % N]
        else:
            p0 = pts[max(i - 1, 0)]; p1 = pts[i]; p2 = pts[min(i + 1, N - 1)]; p3 = pts[min(i + 2, N - 1)]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(pts[-1])
    return np.array(out)


def get_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m


def mesh_from_tris(name, verts, faces, flat=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    me.update()
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free()
    for p in me.polygons:
        p.use_smooth = not flat
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def tri_poly(poly, step):
    """Return (points Nx2, tris, d-distance-to-boundary, nb) for a shapely polygon."""
    ext = poly.exterior
    L = ext.length
    nb = max(int(L / (step * 0.5)), 16)
    b = np.array([ext.interpolate(t).coords[0] for t in np.linspace(0, L, nb, endpoint=False)])
    for h in poly.interiors:
        Lh = h.length
        nh = max(int(Lh / (step * 0.5)), 8)
        b = np.vstack([b, np.array([h.interpolate(t).coords[0] for t in np.linspace(0, Lh, nh, endpoint=False)])])
    nb = len(b)
    minx, miny, maxx, maxy = poly.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, step), np.arange(miny, maxy, step))
    gx[1::2] += step * 0.5
    gx = gx.ravel(); gy = gy.ravel()
    inner = poly.buffer(-step * 0.45)
    keep = shapely.contains_xy(inner, gx, gy)
    P = np.vstack([b, np.stack([gx[keep], gy[keep]], 1)])
    # dense boundary for distance
    dense = []
    for ring in [poly.exterior] + list(poly.interiors):
        Lr = ring.length
        dense.append(np.array([ring.interpolate(t).coords[0] for t in np.linspace(0, Lr, int(Lr) * 2, endpoint=False)]))
    dense = np.vstack(dense)
    d = cKDTree(dense).query(P)[0]
    d[:nb] = 0
    tri = Delaunay(P)
    cen = P[tri.simplices].mean(1)
    ok = shapely.contains_xy(poly.buffer(0.01), cen[:, 0], cen[:, 1])
    return P, tri.simplices[ok], d, nb


def poisson_dome(P, T, d, nb, rmax):
    """Solve  laplace(h) = -1, h=0 on boundary (cotangent weights); return normalised dome profile sqrt(h/hmax) in 0..1.
    Thickness therefore follows local width: wide bodies get deep, thin tips get shallow - a true rounded 'pillow'."""
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    n = len(P)
    I = []; J = []; W = []
    area = np.zeros(n)
    for tri in T:
        a, b, c = tri
        pa, pb, pc = P[a], P[b], P[c]
        ar = 0.5 * abs((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pc[0] - pa[0]) * (pb[1] - pa[1])) + 1e-9
        for (i, j, k) in ((a, b, c), (b, c, a), (c, a, b)):
            u = P[i] - P[k]; v = P[j] - P[k]
            cot = np.dot(u, v) / (2 * ar)
            cot = max(cot, 0.02)
            I += [i, j]; J += [j, i]; W += [cot * 0.5, cot * 0.5]
        for v_ in tri:
            area[v_] += ar / 3
    Wm = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    Lm = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    inner = np.where(d > 1e-6)[0]
    inner = inner[inner >= nb] if len(inner) else inner
    Lii = Lm[inner][:, inner]
    h = np.zeros(n)
    h[inner] = sla.spsolve(Lii.tocsc(), area[inner])
    h = np.maximum(h, 0)
    return np.sqrt(h / h.max())


def inflate(name, poly, H, rmax, back=0.7, step=4.0, profile="round", flat=False, dep=0.0, base=0.0):
    """Solid inflated (pillow) mesh from a pixel-space polygon. Front faces toward camera (-Y)."""
    P, T, d, nb = tri_poly(poly, step)
    t = np.clip(d / rmax, 0, 1)
    if profile == "round":
        f = H * poisson_dome(P, T, d, nb, rmax)
    else:  # linear facets
        f = H * t
    n = len(P)
    verts = []
    for i, (x, y) in enumerate(P):
        verts.append((X(x), -(base + f[i]), Z(y)))
    backidx = {}
    for i in range(n):
        if i < nb or d[i] < 1e-6:
            backidx[i] = i
        else:
            backidx[i] = len(verts)
            verts.append((X(P[i][0]), -(base - f[i] * back), Z(P[i][1])))
    faces = [tuple(s) for s in T]
    faces += [tuple(backidx[i] for i in s[::-1]) for s in T]
    ob = mesh_from_tris(name, verts, faces, flat=flat)
    ob.location.y = -dep
    return ob


def prism(name, poly, depth, dep=0.0, bevel=0.03):
    """Extruded flat prism from polygon with chamfered edges, via curve object."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "2D"
    cu.extrude = depth / 2
    cu.bevel_depth = bevel
    cu.bevel_resolution = 1
    cu.fill_mode = "BOTH"
    rings = [poly.exterior] + list(poly.interiors)
    for r in rings:
        c = np.array(r.coords)[:-1]
        sp = cu.splines.new("POLY")
        sp.points.add(len(c) - 1)
        for i, (x, y) in enumerate(c):
            sp.points[i].co = (X(x), Z(y), 0, 1)
        sp.use_cyclic_u = True
    ob = bpy.data.objects.new(name, cu)
    scene.collection.objects.link(ob)
    ob.rotation_euler = (math.pi / 2, 0, 0)  # curve XY -> world XZ
    ob.location.y = -dep
    return ob


def L(r, g, b):
    f = lambda c: ((c / 255 + 0.055) / 1.055) ** 2.4 if c / 255 > 0.04045 else c / 255 / 12.92
    return (f(r), f(g), f(b))

# ------------------------------------------------------------------ materials
def principled(m):
    return m.node_tree.nodes["Principled BSDF"]


def mat_gold(name="Gold", rough=0.18, tint=(1.0, 0.72, 0.28)):
    m = get_mat(name); p = principled(m)
    p.inputs["Base Color"].default_value = (*tint, 1)
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = rough
    return m


def mat_black(name="BlackGloss"):
    m = get_mat(name); p = principled(m)
    p.inputs["Base Color"].default_value = (0.006, 0.007, 0.012, 1)
    p.inputs["Metallic"].default_value = 0.85
    p.inputs["Roughness"].default_value = 0.07
    p.inputs["Coat Weight"].default_value = 1.0
    p.inputs["Coat Roughness"].default_value = 0.02
    return m


def mat_silver(name="Gem", tint=(0.66, 0.72, 0.86)):
    m = get_mat(name); p = principled(m)
    p.inputs["Base Color"].default_value = (*tint, 1)
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = 0.17
    return m


def mat_navy(name="NavyMetal"):
    m = get_mat(name); p = principled(m)
    p.inputs["Base Color"].default_value = (0.01, 0.06, 0.55, 1)
    p.inputs["Metallic"].default_value = 0.55
    p.inputs["Roughness"].default_value = 0.16
    p.inputs["Coat Weight"].default_value = 0.6
    p.inputs["Emission Color"].default_value = (0.02, 0.10, 0.9, 1); p.inputs["Emission Strength"].default_value = 0.5
    return m


def mat_text_gold(name="TextGold"):
    """Gold with vertical light->deep gradient like the reference lettering."""
    m = get_mat(name); nt = m.node_tree; p = principled(m)
    g = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs[1].default_value = Z(1480); mr.inputs[2].default_value = Z(1175)
    cr = nt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.0; cr.color_ramp.elements[0].color = (0.50, 0.11, 0.005, 1)
    e = cr.color_ramp.elements.new(0.45); e.color = (0.92, 0.27, 0.015, 1)
    cr.color_ramp.elements[-1].position = 1.0; cr.color_ramp.elements[-1].color = (1.0, 0.50, 0.05, 1)
    nt.links.new(g.outputs["Position"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mr.inputs[0])
    nt.links.new(mr.outputs[0], cr.inputs[0])
    nt.links.new(cr.outputs[0], p.inputs["Base Color"])
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = 0.26
    return m


def mat_flame(name, stops, ymin_px, ymax_px, emis=1.4, axis="Z", edge_alpha=0.35, gloss=0.07):
    """Self-luminous glossy flame: colour ramp along the flame, edge-lit and softly translucent edges."""
    m = get_mat(name); nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pr = nt.nodes.new("ShaderNodeBsdfPrincipled")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    cr = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(geo.outputs["Position"], sep.inputs[0])
    if axis == "Z":
        mr.inputs[1].default_value = Z(ymin_px); mr.inputs[2].default_value = Z(ymax_px)  # top -> 0 .. bottom -> 1
        mr.inputs[3].default_value = 0.0; mr.inputs[4].default_value = 1.0
        nt.links.new(sep.outputs["Z"], mr.inputs[0])
    else:
        mr.inputs[1].default_value = X(ymin_px); mr.inputs[2].default_value = X(ymax_px)
        nt.links.new(sep.outputs["X"], mr.inputs[0])
    nt.links.new(mr.outputs[0], cr.inputs[0])
    cre = cr.color_ramp
    while len(cre.elements) > 1:
        cre.elements.remove(cre.elements[-1])
    cre.elements[0].position = stops[0][0]; cre.elements[0].color = (*stops[0][1], 1)
    for pos, col in stops[1:]:
        e = cre.elements.new(pos); e.color = (*col, 1)
    # edge term
    fr = nt.nodes.new("ShaderNodeFresnel"); fr.inputs["IOR"].default_value = 1.35
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 2.2; noise.inputs["Detail"].default_value = 3
    nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
    # strength = emis*(0.8+0.4*noise) + 1.6*fresnel
    m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = "MULTIPLY_ADD"
    nt.links.new(noise.outputs["Fac"], m1.inputs[0]); m1.inputs[1].default_value = 0.5 * emis; m1.inputs[2].default_value = 0.75 * emis
    m2 = nt.nodes.new("ShaderNodeMath"); m2.operation = "MULTIPLY_ADD"
    nt.links.new(fr.outputs["Fac"], m2.inputs[0]); m2.inputs[1].default_value = 0.7; nt.links.new(m1.outputs[0], m2.inputs[2])
    nt.links.new(m2.outputs[0], pr.inputs["Emission Strength"])
    nt.links.new(cr.outputs[0], pr.inputs["Emission Color"])
    dk = nt.nodes.new("ShaderNodeMix"); dk.data_type = "RGBA"; dk.inputs[0].default_value = 0.88
    dk.inputs[6].default_value = (1, 1, 1, 1); dk.inputs[7].default_value = (0, 0, 0, 1)
    nt.links.new(cr.outputs[0], dk.inputs[6]); dk.inputs[7].default_value = (0.0, 0.0, 0.0, 1)
    nt.links.new(dk.outputs[2], pr.inputs["Base Color"])
    pr.inputs["Roughness"].default_value = gloss
    pr.inputs["Coat Weight"].default_value = 0.55
    pr.inputs["Coat Roughness"].default_value = 0.03
    pr.inputs["Specular IOR Level"].default_value = 0.5
    pr.inputs["Subsurface Weight"].default_value = 0.0
    pr.inputs["Subsurface Radius"].default_value = (0.6, 0.6, 0.6)
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mm = nt.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; mm.inputs[1].default_value = edge_alpha
    mp = nt.nodes.new("ShaderNodeMath"); mp.operation = "POWER"; mp.inputs[1].default_value = 2.0
    nt.links.new(fr.outputs["Fac"], mp.inputs[0]); nt.links.new(mp.outputs[0], mm.inputs[0])
    nt.links.new(mm.outputs[0], mix.inputs[0])
    nt.links.new(pr.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m


def assign(ob, mat):
    ob.data.materials.append(mat)


# ------------------------------------------------------------------ LETTERING (traced from the reference)
ref = cv2.imread(os.path.join(HERE, "reference", "official_logo_with_text.png"))[:, :, :3]
b_, g_, r_ = [ref[:, :, i].astype(int) for i in range(3)]
mask = (((r_ > 140) & (g_ > 90) & (r_ > b_ + 45)) | ((r_ > 210) & (g_ > 190))).astype(np.uint8)
mask[:1166] = 0
mask[:, :20] = 0
# the "A" of WAY: rebuild its solid strokes, keep the counter open for the flame
cv2.fillPoly(mask, [np.array([(430, 1477), (535, 1295), (592, 1295), (682, 1477), (628, 1477), (562, 1362), (480, 1477)], np.int32)], 1)
cv2.fillPoly(mask, [np.array([(562, 1366), (486, 1474), (624, 1474)], np.int32)], 0)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
for i in range(1, n):
    if st[i, 4] < 300:
        mask[lab == i] = 0


def mask_to_polys(m, grow=0, up=4, eps=1.1):
    if grow:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    big = cv2.resize((m * 255).astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), 5)
    _, big = cv2.threshold(big, 127, 255, cv2.THRESH_BINARY)
    cnts, hier = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    hier = hier[0]
    for i, c in enumerate(cnts):
        if hier[i][3] != -1 or cv2.contourArea(c) < 400:
            continue
        ext = cv2.approxPolyDP(c, eps * up * 0.5, True)[:, 0, :] / up
        holes = []
        ch = hier[i][2]
        while ch != -1:
            if cv2.contourArea(cnts[ch]) > 120:
                holes.append(cv2.approxPolyDP(cnts[ch], eps * up * 0.5, True)[:, 0, :] / up)
            ch = hier[ch][0]
        polys.append(Polygon(ext, [h for h in holes if len(h) >= 3]).buffer(0))
    return polys


letter_polys = mask_to_polys(mask, grow=0)
plate_polys = mask_to_polys(mask, grow=5)

# ------------------------------------------------------------------ materials instances
GOLD = mat_gold(); BLACK = mat_black(); SILVER = mat_silver(); NAVY = mat_navy(); TGOLD = mat_text_gold()

# ------------------------------------------------------------------ FLAMES
# Big right sweep (blue -> magenta -> red)
R_pts = [(575, 22), (575, 22), (520, 62), (470, 115), (446, 190), (456, 262), (500, 325), (580, 392), (655, 458), (722, 545), (765, 645),
         (780, 755), (765, 860), (722, 960), (640, 1050), (540, 1120), (470, 1165), (470, 1165), (560, 1150), (665, 1112), (770, 1040), (851, 940),
         (901, 820), (919, 690), (912, 570), (870, 450), (800, 340), (720, 232), (640, 112)]
S_pts = [(572, 26), (572, 26), (520, 80), (484, 150), (475, 215), (492, 275), (535, 335), (590, 385), (568, 372), (535, 345),
         (508, 300), (492, 250), (500, 190), (526, 130), (552, 78)]
L_pts = [(355, 235), (355, 235), (290, 268), (240, 330), (222, 410), (240, 505), (298, 592), (360, 660), (392, 735), (385, 810), (350, 895),
         (298, 980), (255, 1060), (238, 1115), (240, 1142), (240, 1142), (252, 1110), (285, 1030), (338, 960), (395, 888), (428, 828), (446, 752),
         (436, 690), (405, 630), (360, 560), (318, 485), (300, 410), (306, 335)]
M_pts = [(455, 372), (455, 372), (488, 398), (522, 450), (545, 535), (556, 660), (550, 830), (535, 960), (505, 1055), (472, 1105), (472, 1105), (456, 1050), (453, 960),
         (455, 860), (458, 760), (456, 650), (449, 560), (440, 480), (443, 420)]
A_pts = [(568, 1362), (568, 1362), (576, 1395), (566, 1428), (544, 1455), (520, 1478), (500, 1490), (498, 1465), (508, 1430), (532, 1408), (553, 1392), (558, 1375)]


def flame(name, pts, H, rmax, dep, mat, n=18, step=4.0, back=0.8):
    poly = Polygon(catmull(pts, n=n)).buffer(0)
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    ob = inflate(name, poly, H, rmax, back=back, step=step, dep=dep)
    assign(ob, mat)
    return ob


blue_top = (0.05, 0.55, 1.0)
mR = mat_flame("Flame_R", [(0.0, L(30, 150, 255)), (0.18, L(10, 90, 255)), (0.45, L(8, 40, 225)), (0.66, L(35, 20, 215)), (0.75, L(165, 15, 190)), (0.83, L(235, 10, 45)), (1.0, L(250, 6, 8))], 22, 1165, emis=0.55)
mS = mat_flame("Flame_S", [(0.0, L(150, 225, 255)), (0.5, L(60, 175, 255)), (1.0, L(25, 110, 255))], 22, 390, emis=0.8)
mL = mat_flame("Flame_L", [(0.0, L(60, 170, 255)), (0.28, L(20, 90, 255)), (0.5, L(70, 50, 245)), (0.58, L(160, 30, 225)), (0.70, L(225, 15, 110)), (0.83, L(250, 8, 20)), (1.0, L(255, 35, 8))], 235, 1142, emis=0.6)
mM = mat_flame("Flame_M", [(0.0, L(40, 160, 255)), (0.5, L(15, 70, 240)), (1.0, L(30, 40, 215))], 375, 1100, emis=0.55)
mA = mat_flame("Flame_A", [(0.0, L(255, 150, 30)), (0.45, L(255, 70, 10)), (0.55, L(25, 90, 255)), (1.0, L(20, 70, 240))], 498, 576, emis=1.0, axis="X")

fR = flame("Flame_R", R_pts, 0.46, 0.55, -0.35, mR, step=5.0)
fS = flame("Flame_S", S_pts, 0.20, 0.17, 0.0, mS, step=2.5)
fM = flame("Flame_M", M_pts, 0.34, 0.40, -0.15, mM, step=3.5)
fL = flame("Flame_L", L_pts, 0.40, 0.45, 0.95, mL, step=4.0)  # passes IN FRONT of the cross
fA = flame("Flame_A", A_pts, 0.14, 0.14, 0.15, mA, step=1.6)

# ------------------------------------------------------------------ CROSS
V = unary_union([box(465, 593, 548, 1140), box(377, 707, 636, 778)])
V_out = V.buffer(2, join_style=2)
V_blk = V.buffer(-9, join_style=2)
V_gem = V.buffer(-17, join_style=2)
cross_frame = prism("Cross_GoldFrame", V_out, 0.50, dep=0.0, bevel=0.06); assign(cross_frame, GOLD)
cross_blk = prism("Cross_BlackInlay", V_blk, 0.22, dep=0.36, bevel=0.02); assign(cross_blk, BLACK)
cross_blk.location.y = -0.03
# black plate sits proud of frame; gem rises above it
gem = inflate("Cross_Gem", V_gem, 0.17, 33, back=0.0, step=3.0, profile="linear", flat=True, dep=0.0, base=0.27)
gem.location.y = 0.0; assign(gem, SILVER)

# ------------------------------------------------------------------ GOLD ARC + SPHERES (recede upward)
arc_pts = np.array([(528, 403), (556, 424), (594, 452), (636, 488), (672, 535), (697, 600), (705, 680), (695, 760), (670, 835), (630, 900), (585, 970), (535, 1045), (495, 1100), (478, 1122)], float)
arc_dense = catmull(arc_pts, n=24, closed=False)
cu = bpy.data.curves.new("Arc", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.055; cu.bevel_resolution = 6
sp = cu.splines.new("POLY"); sp.points.add(len(arc_dense) - 1)
# arc recedes upward: dep goes from +0.35 (low) to -0.45 (top)
ys = arc_dense[:, 1]
for i, (x, y) in enumerate(arc_dense):
    tdep = np.interp(y, [403, 1122], [-0.45, 0.35])
    sp.points[i].co = (X(x), -tdep, Z(y), 1)
arc = bpy.data.objects.new("Arc", cu); scene.collection.objects.link(arc); assign(arc, GOLD)
spheres = [((606, 951), 34), ((668, 835), 26), ((694, 655), 18)]
for i, ((sx, sy), r) in enumerate(spheres):
    # snap onto arc
    k = np.argmin(((arc_dense - (sx, sy)) ** 2).sum(1)); sx, sy = arc_dense[k]
    tdep = np.interp(sy, [403, 1122], [-0.45, 0.35])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=r * S, location=(X(sx), -tdep, Z(sy)))
    ob = bpy.context.object; ob.name = f"Sphere_{i+1}"
    bpy.ops.object.shade_smooth()
    # progressively lighter / softer as they recede
    m = mat_gold(f"SphereGold_{i+1}", rough=0.12 + 0.09 * i, tint=(1.0, 0.78 + 0.04 * i, 0.34 + 0.10 * i))
    assign(ob, m)

# ------------------------------------------------------------------ COMPASS STAR (behind, metallic gold + polished black)
cx, cy = 632, 548
tips = {"N": (0, -108), "E": (94, 0), "S": (2, 110), "W": (-94, 5)}
wr = 26
verts = []; faces = []; fmat = []
hc = 0.34
ctr_f = len(verts); verts.append((X(cx), -hc, Z(cy)))
ctr_b = len(verts); verts.append((X(cx), +0.08, Z(cy)))
wp = []
for ang in (45, 135, 225, 315):
    a = math.radians(ang)
    wp.append(len(verts)); verts.append((X(cx + wr * math.cos(a)), -0.07, Z(cy - wr * math.sin(a))))
tp = {}
for k, (dx, dy) in tips.items():
    tp[k] = len(verts); verts.append((X(cx + dx), -0.0, Z(cy + dy)))
# waist points order NE(45),NW(135),SW(225),SE(315)
NE, NW, SW, SE = wp
star_faces = [("N", NW, NE), ("E", NE, SE), ("S", SE, SW), ("W", SW, NW)]
cmat = []
for k, a, b in star_faces:
    t = tp[k]
    faces.append((ctr_f, a, t)); cmat.append(0)   # gold half
    faces.append((ctr_f, t, b)); cmat.append(1)   # black half
    faces.append((ctr_b, t, a)); cmat.append(0)
    faces.append((ctr_b, b, t)); cmat.append(0)
star = mesh_from_tris("Compass", verts, faces, flat=True)
star.data.materials.append(GOLD); star.data.materials.append(BLACK)
for p, mi in zip(star.data.polygons, cmat):
    p.material_index = mi
star.location.y = 0.35  # behind the cross plane (negative depth = away from camera)
star.location.y = 0.0
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.17, location=(X(cx), 0.0 - 0.33, Z(cy)))
orb = bpy.context.object; orb.name = "Compass_Orb"; bpy.ops.object.shade_smooth(); assign(orb, GOLD)
bpy.ops.mesh.primitive_torus_add(major_radius=0.27, minor_radius=0.035, major_segments=64, minor_segments=16,
                                 location=(X(cx), 0.0 - 0.30, Z(cy)), rotation=(math.pi / 2, 0, 0))
ring = bpy.context.object; ring.name = "Compass_Ring"; bpy.ops.object.shade_smooth(); assign(ring, BLACK)

# ------------------------------------------------------------------ LETTERING (extruded from traced silhouettes)
for i, p in enumerate(plate_polys):
    ob = prism(f"Letter_Outline_{i}", p, 0.22, dep=-0.04, bevel=0.04); assign(ob, NAVY)
for i, p in enumerate(letter_polys):
    ob = prism(f"Letter_{i}", p, 0.34, dep=0.04, bevel=0.05); assign(ob, TGOLD)

# ------------------------------------------------------------------ REAR RADIANCE (generated image, alpha-only plane)
RN = 1536
yy, xx = np.mgrid[0:RN, 0:RN].astype(np.float32)
u = (xx / RN - 0.5) * 2; v = (0.5 - yy / RN) * 2  # centred on the cross
ex, ez = 507, 742  # cross centre in px, plane covers px: centre -> centre
Wpx = 1300.0  # plane width in px
px = u * Wpx / 2; pz = v * Wpx / 2
rr = np.sqrt(px ** 2 + pz ** 2) + 1e-3
ang = np.arctan2(pz, px)
rays = np.zeros_like(rr)
rng = np.random.default_rng(7)
nrays = 16
for k in range(nrays):
    a0 = 2 * math.pi * k / nrays + rng.uniform(-0.06, 0.06)
    da = np.angle(np.exp(1j * (ang - a0)))
    width = 0.018 + 0.010 * rng.random() + 0.012 * (rr / 600)
    ln = rng.uniform(240, 420)
    bias = 0.18 + 0.95 * np.clip(np.cos(ang - math.radians(57)), 0, 1) ** 2.0 + 0.2 * np.clip(np.sin(ang), 0, 1)
    rays += np.exp(-(da / width) ** 2) * np.exp(-(rr / ln) ** 2) * bias * rng.uniform(0.6, 1.0)
halo = np.exp(-(rr / 230) ** 2) * 0.55
inten = np.clip(rays * 0.8 + halo, 0, 1) * np.clip((rr - 40) / 80, 0.35, 1)
inten = np.clip(inten * (1 - np.exp(-(rr / 25) ** 2) * 0.0), 0, 1)
col = np.stack([np.ones_like(inten), 0.74 - 0.18 * (1 - inten), 0.26 - 0.1 * (1 - inten)], -1)
rgba = np.dstack([col, inten ** 1.2 * 0.85]).astype(np.float32)
print("RADIANCE alpha stats",rgba[:,:,3].min(),rgba[:,:,3].max(),rgba[:,:,3].mean())
def load_rgba(name, arr):
    path = os.path.join(HERE, "assets", name + ".png")
    u16 = (np.clip(arr, 0, 1) * 65535).astype(np.uint16)
    cv2.imwrite(path, u16[:, :, [2, 1, 0, 3]])
    im = bpy.data.images.load(path); im.colorspace_settings.name = "Non-Color"; im.alpha_mode = "STRAIGHT"; im.pack()
    return im
img = load_rgba("radiance_pulse", rgba)
rm = get_mat("RadianceMat"); nt = rm.node_tree
for n_ in list(nt.nodes): nt.nodes.remove(n_)
o = nt.nodes.new("ShaderNodeOutputMaterial"); ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = img; ti.interpolation = "Linear"; ti.extension = "CLIP"
em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 2.6
tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(ti.outputs["Color"], em.inputs["Color"]); nt.links.new(ti.outputs["Alpha"], mx.inputs[0])
nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0])
rm.blend_method = "BLEND" if hasattr(rm, "blend_method") else None
bpy.ops.mesh.primitive_plane_add(size=Wpx * S, location=(X(ex), 1.6, Z(ez)), rotation=(math.pi / 2, 0, 0))
rad = bpy.context.object; rad.name = "RearRadiance"; assign(rad, rm)
rad.visible_shadow = False

# ------------------------------------------------------------------ central cross starburst (small, controlled)
SB = 512
yy, xx = np.mgrid[0:SB, 0:SB].astype(np.float32)
u = (xx / SB - 0.5) * 2; v = (0.5 - yy / SB) * 2
r = np.sqrt(u * u + v * v) + 1e-4
a = np.arctan2(v, u)
star_i = np.exp(-(r / 0.07) ** 2) * 1.0 + np.exp(-(r / 0.22) ** 2) * 0.35
for k in range(8):
    da = np.angle(np.exp(1j * (a - k * math.pi / 4)))
    w = 0.035 if k % 2 == 0 else 0.022
    L_ = 0.85 if k % 2 == 0 else 0.5
    star_i += np.exp(-(da / w) ** 2) * np.exp(-(r / (L_ * 0.5)) ** 2) * (0.9 if k % 2 == 0 else 0.6)
star_i = np.clip(star_i, 0, 1)
sc = np.dstack([np.ones_like(star_i), 0.95 * np.ones_like(star_i), 0.75 * np.ones_like(star_i), star_i]).astype(np.float32)
img2 = load_rgba("cross_starburst", sc)
sm = get_mat("StarburstMat"); nt = sm.node_tree
for n_ in list(nt.nodes): nt.nodes.remove(n_)
o = nt.nodes.new("ShaderNodeOutputMaterial"); ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = img2
em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 3.0
tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(ti.outputs["Color"], em.inputs["Color"]); nt.links.new(ti.outputs["Alpha"], mx.inputs[0])
nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0])
bpy.ops.mesh.primitive_plane_add(size=1.25, location=(X(507), -0.68, Z(742)), rotation=(math.pi / 2, 0, 0))
sb = bpy.context.object; sb.name = "CrossStarburst"; assign(sb, sm)
sb.visible_shadow = False

# ------------------------------------------------------------------ LIGHTING
def area(name, loc, target, size, power, color=(1, 1, 1), shape="RECTANGLE"):
    ld = bpy.data.lights.new(name, "AREA"); ld.shape = shape; ld.size = size; ld.size_y = size
    ld.energy = power; ld.color = color
    ob = bpy.data.objects.new(name, ld); scene.collection.objects.link(ob); ob.location = loc
    d = np.array(target) - np.array(loc)
    ob.rotation_euler = bpy.context.scene.camera.rotation_euler if False else (0, 0, 0)
    from mathutils import Vector
    ob.rotation_euler = Vector(d).to_track_quat("-Z", "Y").to_euler()
    return ob

tgt = (0, 0, 1.0)
area("Key", (-14, -18, 14), tgt, 14, 9000, (1.0, 0.93, 0.82))
area("Fill", (16, -16, -2), tgt, 18, 3500, (0.80, 0.88, 1.0))
area("RimTop", (4, -6, 22), tgt, 10, 5200, (1, 0.9, 0.8))
area("WarmLow", (-10, -14, -10), tgt, 14, 2600, (1.0, 0.72, 0.45))
area("TextKey", (0, -12, -6), (0, 0, -5.5), 12, 2600, (1.0, 0.92, 0.8))
def clight(name, px_, py_, dep, col, power, size=2.5):
    ld = bpy.data.lights.new(name, "AREA"); ld.size = size; ld.size_y = size; ld.energy = power; ld.color = col
    ob = bpy.data.objects.new(name, ld); scene.collection.objects.link(ob); ob.location = (X(px_), -dep, Z(py_))
    ob.rotation_euler = (math.pi / 2, 0, 0)
    ob.rotation_euler = (-math.pi / 2 * 0 + math.pi / 2 * 0, 0, 0)
    from mathutils import Vector
    ob.rotation_euler = Vector((0, 1, 0)).to_track_quat("-Z", "Y").to_euler()
    ob.visible_glossy = False; ob.visible_camera = False
    return ob
clight("Glow_L_blue", 300, 520, 2.2, (0.1, 0.35, 1.0), 260)
clight("Glow_L_red", 290, 960, 2.2, (1.0, 0.1, 0.1), 220)
clight("Glow_R_blue", 800, 500, 2.4, (0.1, 0.4, 1.0), 300)
clight("Glow_R_red", 700, 1060, 2.4, (1.0, 0.08, 0.08), 240)
clight("Glow_M_blue", 505, 430, 2.0, (0.1, 0.5, 1.0), 120)

# soft reflection cards (visible only in reflections of gold / silver)
def card(name, loc, size, strength, color):
    bpy.ops.mesh.primitive_plane_add(size=1, location=loc)
    ob = bpy.context.object; ob.name = name; ob.scale = size
    from mathutils import Vector
    ob.rotation_euler = Vector(np.array((0, 0, 1.0)) - np.array(loc)).to_track_quat("Z", "Y").to_euler()
    m = get_mat(name); nt = m.node_tree
    for n_ in list(nt.nodes): nt.nodes.remove(n_)
    o = nt.nodes.new("ShaderNodeOutputMaterial"); e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Strength"].default_value = strength; e.inputs["Color"].default_value = (*color, 1)
    nt.links.new(e.outputs[0], o.inputs[0]); assign(ob, m)
    ob.visible_camera = False
    return ob
card("CardTL", (-12, -9, 9), (6, 9, 1), 4.0, (1, 0.95, 0.85))
card("CardR", (13, -8, 3), (4, 12, 1), 3.0, (0.7, 0.85, 1.0))
card("CardBottom", (0, -9, -9), (12, 3, 1), 2.0, (1, 0.8, 0.55))
card("CardTop", (3, -8, 14), (10, 3, 1), 3.0, (1, 1, 1))

# world: procedurally generated studio HDRI (softboxes + gradient) so polished metals reflect rich, controlled light
EW, EH = 2048, 1024
uu = (np.arange(EW) + 0.5) / EW; vv = (np.arange(EH) + 0.5) / EH
U, Vv = np.meshgrid(uu, vv)
phi = (U - 0.5) * 2 * math.pi
th = (Vv - 0.5) * math.pi            # v=0 -> -90deg elevation
th = -th                             # image row 0 is top
# image rows go bottom->top in Blender buffers; build with elevation = (v-0.5)*pi directly (v=0 bottom)
el = (Vv - 0.5) * math.pi
dx = -np.cos(el) * np.cos(phi) * -1.0
# Blender equirect: u = atan2(dir.y, -dir.x)/(2pi)+0.5 ; v = atan2(dir.z, hypot)/pi+0.5
# => dir.y = cos(el)*sin(phi), dir.x = -cos(el)*cos(phi), dir.z = sin(el)
Dx = -np.cos(el) * np.cos(phi); Dy = np.cos(el) * np.sin(phi); Dz = np.sin(el)
az = np.arctan2(Dx, -Dy)             # azimuth as seen from camera side: 0 = straight behind camera, +right
ele = np.arcsin(np.clip(Dz, -1, 1))
def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
def softbox(az0, el0, waz, wel, soft, inten, col):
    waz = math.radians(waz); wel = math.radians(wel)
    ma = 1 - sstep(waz / 2 - soft, waz / 2 + soft, np.abs(np.angle(np.exp(1j * (az - math.radians(az0))))))
    me = 1 - sstep(wel / 2 - soft, wel / 2 + soft, np.abs(ele - math.radians(el0)))
    m = (ma * me)[..., None]
    return m * inten * np.array(col)[None, None, :]
t_ = (Dz * 0.5 + 0.5)[..., None]
bot = np.array([0.10, 0.065, 0.04]); mid = np.array([0.20, 0.19, 0.20]); top = np.array([0.55, 0.60, 0.75])
env = np.where(t_ < 0.5, bot + (mid - bot) * (t_ / 0.5), mid + (top - mid) * ((t_ - 0.5) / 0.5)) * 1.0
rad_ = math.radians
env = env + softbox(-38, 34, 46, 40, rad_(8), 4.0, (1.0, 0.93, 0.82))      # key (upper left, warm white)
env = env + softbox(58, 12, 18, 60, rad_(6), 4.0, (0.75, 0.86, 1.0))        # rim (right, cool)
env = env + softbox(8, 68, 70, 16, rad_(6), 3.5, (1.0, 1.0, 1.0))          # top strip
env = env + softbox(-22, -30, 70, 14, rad_(6), 2.4, (1.0, 0.72, 0.45))      # low warm fill
env = env + softbox(0, 4, 150, 5, rad_(2.5), 0.6, (1.0, 0.95, 0.9))         # horizon strip
env = env + softbox(32, -8, 26, 40, rad_(7), 2.0, (1.0, 0.8, 0.6))          # right warm kicker
envimg = bpy.data.images.new("StudioEnv", EW, EH, alpha=False, float_buffer=True)
rgba_env = np.dstack([env, np.ones((EH, EW))]).astype(np.float32)
envimg.pixels.foreach_set(rgba_env.ravel())
envimg.pack()
w = bpy.data.worlds.new("World"); scene.world = w; w.use_nodes = True
wn = w.node_tree
for n_ in list(wn.nodes): wn.nodes.remove(n_)
wo = wn.nodes.new("ShaderNodeOutputWorld"); wb = wn.nodes.new("ShaderNodeBackground"); et = wn.nodes.new("ShaderNodeTexEnvironment")
et.image = envimg; et.interpolation = "Linear"
wn.links.new(et.outputs["Color"], wb.inputs["Color"]); wb.inputs["Strength"].default_value = 1.0
wn.links.new(wb.outputs[0], wo.inputs[0])

# ------------------------------------------------------------------ CAMERA / RENDER
cam = bpy.data.cameras.new("Cam"); cam.lens = 90; cam.sensor_width = 24; cam.sensor_fit = "HORIZONTAL"
camo = bpy.data.objects.new("Cam", cam); scene.collection.objects.link(camo); scene.camera = camo
camo.location = (0, -39.5, 0.0); camo.rotation_euler = (math.pi / 2, 0, 0)

scene.render.engine = "CYCLES"
cy_ = scene.cycles
cy_.device = "CPU"; cy_.samples = SAMPLES; cy_.use_denoising = True
try:
    cy_.denoiser = "OPENIMAGEDENOISE"
except Exception:
    pass
cy_.max_bounces = 12; cy_.glossy_bounces = 8; cy_.transmission_bounces = 8; cy_.transparent_max_bounces = 16
cy_.caustics_reflective = False; cy_.caustics_refractive = False
cy_.sample_clamp_indirect = 6.0
scene.render.resolution_x = WIDTH; scene.render.resolution_y = HEIGHT; scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"; scene.render.image_settings.color_mode = "RGBA"; scene.render.image_settings.color_depth = "16"
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = -0.15
scene.render.filepath = OUT + ".png"
bpy.ops.wm.save_as_mainfile(filepath=OUT + ".blend")
bpy.ops.render.render(write_still=True)
print("DONE", OUT)
