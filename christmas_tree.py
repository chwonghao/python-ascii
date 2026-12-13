import math
import random
import sys
import numpy as np
import pygame

GRID_W = 112
GRID_H = 56
CELL_W = 9
CELL_H = 14
WIN_W = GRID_W * CELL_W
WIN_H = GRID_H * CELL_H
FPS = 30

ASPECT = CELL_W / CELL_H
RAMP = np.array(list(" .:-=+*#%@"))
BG_COLOR = (2, 3, 7)

GROUND_Y = -1.62
TREE_BASE_Y = -1.52
TREE_TOP_Y = 1.62


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


class PointCloud:
    """Stores a 3D point cloud (positions, normals, colors, specularity, and appear times)."""

    def __init__(self):
        self.pts = []
        self.nrm = []
        self.col = []
        self.spec = []
        self.emissive = []
        self.appear = []
        self.group = []  # 0: tree, 1: ground, 2: star, 3: garland, 4: gifts, 5: ornaments, 6: lights

    def add(self, pts, nrm, col, appear, group, spec=0.25, emissive=0.0):
        n = len(pts)
        if n == 0:
            return
        self.pts.append(np.asarray(pts, dtype=np.float32))
        self.nrm.append(np.asarray(nrm, dtype=np.float32))
        col_arr = np.asarray(col, dtype=np.float32)
        if col_arr.ndim == 1:
            col_arr = np.tile(col_arr, (n, 1))
        self.col.append(col_arr)

        app_arr = np.asarray(appear, dtype=np.float32)
        if app_arr.ndim == 0:
            app_arr = np.full(n, float(app_arr), dtype=np.float32)
        self.appear.append(app_arr)

        self.spec.append(np.full(n, spec, dtype=np.float32))
        self.emissive.append(np.full(n, emissive, dtype=np.float32))
        self.group.append(np.full(n, group, dtype=np.int32))

    def build(self):
        self.pts = np.vstack(self.pts)
        self.nrm = np.vstack(self.nrm)
        norms = np.linalg.norm(self.nrm, axis=1, keepdims=True)
        self.nrm = self.nrm / np.maximum(norms, 1e-6)
        self.col = np.vstack(self.col)
        self.appear = np.concatenate(self.appear)
        self.spec = np.concatenate(self.spec)
        self.emissive = np.concatenate(self.emissive)
        self.group = np.concatenate(self.group)
        # Random blink phase for fairy lights
        rng = np.random.default_rng(77)
        self.phase = rng.uniform(0.0, math.tau, size=len(self.pts)).astype(np.float32)


def tree_radius_at(u: float) -> float:
    """Tree canopy radius at normalized height u in [0, 1] (0 = base, 1 = top)."""
    base = 1.28 * (1.0 - u) ** 0.92
    # Subtle tiered pine foliage ripples
    tiers = 1.0 + 0.11 * math.sin(u * 7.0 * math.tau) * (1.0 - 0.35 * u)
    return max(0.03, base * tiers)


def build_tree(cloud: PointCloud, rng: np.random.Generator):
    n_pts = 4800
    # Even surface-area distribution along the cone
    u = 1.0 - np.sqrt(rng.uniform(0.0, 1.0, size=n_pts))
    theta = rng.uniform(0.0, math.tau, size=n_pts)

    y = TREE_BASE_Y + u * (TREE_TOP_Y - TREE_BASE_Y)
    r_outer = np.array([tree_radius_at(float(val)) for val in u], dtype=np.float32)
    # Dense outer needles plus some interior points for depth
    depth_bias = rng.uniform(0.68, 1.04, size=n_pts)
    r = r_outer * depth_bias

    x = r * np.cos(theta)
    z = r * np.sin(theta)
    y += rng.uniform(-0.045, 0.045, size=n_pts)

    # Outward-facing normals tilted slightly upward
    nx = np.cos(theta)
    nz = np.sin(theta)
    ny = np.full(n_pts, 0.38, dtype=np.float32)

    # Pine green gradient: darker inside, brighter on outer tips
    shade = np.clip((depth_bias - 0.65) / 0.4, 0.0, 1.0)
    cols = np.stack(
        [
            18.0 + 38.0 * shade + rng.uniform(-6, 6, size=n_pts),
            95.0 + 125.0 * shade + rng.uniform(-12, 12, size=n_pts),
            30.0 + 48.0 * shade + rng.uniform(-6, 6, size=n_pts),
        ],
        axis=1,
    )
    cols = np.clip(cols, 0, 255)

    # Reveal gradually from top (u=1) to base (u=0) during 0.1s -> 2.8s
    appear = 0.15 + (1.0 - u) * 2.55 + rng.uniform(-0.06, 0.06, size=n_pts)
    pts = np.stack([x, y, z], axis=1)
    nrm = np.stack([nx, ny, nz], axis=1)
    cloud.add(pts, nrm, cols, appear, group=0, spec=0.18, emissive=0.04)


def build_ground(cloud: PointCloud, rng: np.random.Generator):
    # Circular snow disc beneath the tree
    pts_list = []
    nrm_list = []
    col_list = []
    app_list = []

    rings = 20
    max_r = 1.68
    for i in range(1, rings + 1):
        rad = (i / rings) * max_r
        count = max(12, int(2 * math.pi * rad * 18))
        ang = np.linspace(0, math.tau, count, endpoint=False) + (i * 0.21)
        x = rad * np.cos(ang)
        z = rad * np.sin(ang)
        y = np.full(count, GROUND_Y, dtype=np.float32) + 0.02 * np.sin(rad * 4.0)

        pts_list.append(np.stack([x, y, z], axis=1))
        nrm_list.append(np.tile([0.0, 1.0, 0.0], (count, 1)))

        # Bright white at the rim, soft icy blue toward the center
        edge = rad / max_r
        c = np.tile([165 + 75 * edge, 200 + 50 * edge, 235 + 20 * edge], (count, 1))
        col_list.append(c)
        # Expand outward from center to rim (2.3s -> 3.3s)
        app_list.append(np.full(count, 2.3 + edge * 0.95, dtype=np.float32))

    cloud.add(
        np.vstack(pts_list),
        np.vstack(nrm_list),
        np.vstack(col_list),
        np.concatenate(app_list),
        group=1,
        spec=0.35,
        emissive=0.12,
    )


def build_star(cloud: PointCloud):
    """3D five-pointed star perched on top of the Christmas tree."""
    cy = TREE_TOP_Y + 0.20
    r_out = 0.28
    r_in = 0.115
    depth = 0.085

    verts = []
    for k in range(10):
        ang = math.pi / 2.0 + k * (math.pi / 5.0)
        rad = r_out if k % 2 == 0 else r_in
        verts.append((rad * math.cos(ang), cy + rad * math.sin(ang)))

    pts, nrm = [], []
    # Sample triangles forming the front and back faces of the 3D star
    for side in (-1.0, 1.0):
        apex = np.array([0.0, cy, side * depth], dtype=np.float32)
        for k in range(10):
            v1 = np.array([verts[k][0], verts[k][1], 0.0], dtype=np.float32)
            v2 = np.array([verts[(k + 1) % 10][0], verts[(k + 1) % 10][1], 0.0], dtype=np.float32)
            face_n = np.cross(v1 - apex, v2 - apex) * (-side)
            for a in np.linspace(0.0, 1.0, 5):
                for b in np.linspace(0.0, 1.0 - a, max(1, int(5 * (1.0 - a)))):
                    c = 1.0 - a - b
                    p = apex * a + v1 * b + v2 * c
                    pts.append(p)
                    nrm.append(face_n)

    cloud.add(pts, nrm, [255.0, 222.0, 65.0], appear=3.25, group=2, spec=0.85, emissive=0.55)


def build_garland(cloud: PointCloud):
    """Red ribbon garland spiraling from the top of the tree to the base."""
    turns = 3.6
    steps = 360
    pts, nrm, app = [], [], []
    tube_r = 0.042

    for i in range(steps):
        u = 1.0 - (i / (steps - 1)) * 0.90  # from u=0.95 down to u=0.05
        u = 0.06 + u * 0.88
        ang = (1.0 - u) * turns * math.tau
        rad = tree_radius_at(u) + 0.065
        cx = rad * math.cos(ang)
        cz = rad * math.sin(ang)
        cy = TREE_BASE_Y + u * (TREE_TOP_Y - TREE_BASE_Y)

        # Give the garland 3-point tube thickness for crisp visibility
        for phi in (0.0, 2.1, 4.2):
            ox = tube_r * math.cos(phi) * math.cos(ang)
            oz = tube_r * math.cos(phi) * math.sin(ang)
            oy = tube_r * math.sin(phi)
            pts.append([cx + ox, cy + oy, cz + oz])
            nrm.append([math.cos(ang), 0.25 + math.sin(phi) * 0.4, math.sin(ang)])
            # Wrap downward from top to bottom (3.8s -> 6.8s)
            app.append(3.8 + (1.0 - u) * 2.9)

    cloud.add(pts, nrm, [245.0, 48.0, 55.0], appear=app, group=3, spec=0.5, emissive=0.28)


def add_gift_box(cloud: PointCloud, cx, cz, sx, sy, sz, rot_y, box_col, rib_col, appear_t):
    """Create a 3D gift box with 5 visible faces, cross ribbon, and a bow on top."""
    pts, nrm, cols = [], [], []
    step = 0.058
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    cy = GROUND_Y + hy + 0.01

    def sample_face(u_len, v_len, make_pt, normal, is_top=False):
        nu = max(4, int(u_len / step))
        nv = max(4, int(v_len / step))
        us = np.linspace(-u_len * 0.5, u_len * 0.5, nu)
        vs = np.linspace(-v_len * 0.5, v_len * 0.5, nv)
        for u in us:
            for v in vs:
                p = make_pt(u, v)
                pts.append(p)
                nrm.append(normal)
                # Ribbon along the center of each face
                if is_top:
                    is_rib = (abs(u) < 0.055) or (abs(v) < 0.055)
                else:
                    is_rib = abs(u) < 0.055
                cols.append(rib_col if is_rib else box_col)

    # 4 side faces and the top lid
    sample_face(sx, sy, lambda u, v: [u, v, hz], [0, 0, 1])
    sample_face(sx, sy, lambda u, v: [u, v, -hz], [0, 0, -1])
    sample_face(sz, sy, lambda u, v: [hx, v, u], [1, 0, 0])
    sample_face(sz, sy, lambda u, v: [-hx, v, u], [-1, 0, 0])
    sample_face(sx, sz, lambda u, v: [u, hy, v], [0, 1, 0], is_top=True)

    # Small bow on the box lid
    for side in (-1.0, 1.0):
        for a in np.linspace(0.0, math.tau, 10, endpoint=False):
            bx = side * 0.075 + 0.055 * math.cos(a)
            by = hy + 0.055 + 0.04 * math.sin(a)
            bz = 0.03 * math.sin(a)
            pts.append([bx, by, bz])
            nrm.append([side * 0.3, 0.9, 0.2])
            cols.append(rib_col)

    pts_arr = np.asarray(pts, dtype=np.float32)
    nrm_arr = np.asarray(nrm, dtype=np.float32)

    # Rotate gift box around Y axis and place it around the tree base
    c, s = math.cos(rot_y), math.sin(rot_y)
    rot_m = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    pts_arr = pts_arr @ rot_m.T + np.array([cx, cy, cz], dtype=np.float32)
    nrm_arr = nrm_arr @ rot_m.T

    cloud.add(pts_arr, nrm_arr, cols, appear=appear_t, group=4, spec=0.45, emissive=0.12)


def build_gifts(cloud: PointCloud):
    # (angle around tree, radius, sx, sy, sz, box yaw, box color, ribbon color, appear time)
    specs = [
        (-0.55, 1.24, 0.44, 0.36, 0.42, 0.35, [42, 118, 255], [255, 215, 55], 3.5),
        (0.45, 1.32, 0.46, 0.34, 0.44, -0.25, [235, 52, 58], [255, 220, 75], 4.3),
        (1.55, 1.26, 0.42, 0.40, 0.40, 0.50, [165, 72, 235], [255, 210, 85], 5.1),
        (2.55, 1.30, 0.45, 0.35, 0.42, -0.40, [48, 195, 115], [245, 65, 75], 5.9),
        (-2.55, 1.26, 0.40, 0.38, 0.38, 0.20, [250, 145, 42], [255, 240, 190], 6.6),
        (-1.55, 1.32, 0.38, 0.32, 0.38, -0.55, [235, 75, 165], [115, 235, 255], 7.3),
    ]
    for ang, rad, sx, sy, sz, rot_y, b_col, r_col, t_app in specs:
        cx = rad * math.cos(ang)
        cz = rad * math.sin(ang)
        add_gift_box(cloud, cx, cz, sx, sy, sz, rot_y, b_col, r_col, t_app)


def build_ornaments(cloud: PointCloud, rng: np.random.Generator):
    """Glossy 3D ornaments scattered around the tree canopy."""
    palette = [
        [248, 52, 62],    # Red
        [255, 205, 48],   # Gold
        [58, 188, 255],   # Bright blue
        [255, 98, 185],   # Pink
        [255, 138, 45],   # Orange
    ]

    # Build a unit sphere template for each ornament
    phi = np.linspace(0.25, math.pi - 0.25, 6)
    th = np.linspace(0.0, math.tau, 10, endpoint=False)
    pp, tt = np.meshgrid(phi, th)
    sx = (np.sin(pp) * np.cos(tt)).ravel()
    sy = np.cos(pp).ravel()
    sz = (np.sin(pp) * np.sin(tt)).ravel()
    unit_sphere = np.stack([sx, sy, sz], axis=1).astype(np.float32)

    n_balls = 34
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_balls):
        frac = (i + 0.5) / n_balls
        u = 0.09 + frac * 0.80
        ang = i * golden_angle + 0.4
        rad = tree_radius_at(u) + 0.055
        cx = rad * math.cos(ang)
        cz = rad * math.sin(ang)
        cy = TREE_BASE_Y + u * (TREE_TOP_Y - TREE_BASE_Y)

        ball_r = 0.095 if u < 0.55 else 0.082
        pts = unit_sphere * ball_r + np.array([cx, cy, cz], dtype=np.float32)
        col = palette[i % len(palette)]
        # Reveal sequentially from 6.8s to 9.8s
        t_app = 6.8 + (i / n_balls) * 2.9
        cloud.add(pts, unit_sphere, col, appear=t_app, group=5, spec=0.95, emissive=0.22)


def build_fairy_lights(cloud: PointCloud, rng: np.random.Generator):
    """Twinkling fairy lights scattered across the canopy (appearing from 9.5s)."""
    n_lights = 115
    u = 1.0 - np.sqrt(rng.uniform(0.04, 0.96, size=n_lights))
    ang = rng.uniform(0.0, math.tau, size=n_lights)
    r = np.array([tree_radius_at(float(v)) + 0.075 for v in u], dtype=np.float32)
    x = r * np.cos(ang)
    z = r * np.sin(ang)
    y = TREE_BASE_Y + u * (TREE_TOP_Y - TREE_BASE_Y)

    light_palette = np.array(
        [
            [255, 248, 210],
            [255, 220, 95],
            [135, 235, 255],
            [255, 145, 215],
        ],
        dtype=np.float32,
    )
    cols = light_palette[rng.integers(0, len(light_palette), size=n_lights)]
    nrm = np.stack([np.cos(ang), np.full(n_lights, 0.3), np.sin(ang)], axis=1)
    appear = 9.4 + rng.uniform(0.0, 1.8, size=n_lights)
    cloud.add(
        np.stack([x, y, z], axis=1),
        nrm,
        cols,
        appear=appear,
        group=6,
        spec=0.0,
        emissive=1.0,
    )


class ChristmasTreeScene:
    def __init__(self):
        self.rng = np.random.default_rng(2026)
        self.py_rng = random.Random(2026)

        self.cloud = PointCloud()
        build_tree(self.cloud, self.rng)
        build_ground(self.cloud, self.rng)
        build_star(self.cloud)
        build_garland(self.cloud)
        build_gifts(self.cloud)
        build_ornaments(self.cloud, self.rng)
        build_fairy_lights(self.cloud, self.rng)
        self.cloud.build()

        # Background falling snow
        self.snowflakes = [
            {
                "x": self.py_rng.uniform(0, GRID_W),
                "y": self.py_rng.uniform(0, GRID_H),
                "vy": self.py_rng.uniform(3.2, 8.8),
                "vx": self.py_rng.uniform(-1.0, 1.0),
                "phase": self.py_rng.uniform(0, math.tau),
                "ch": self.py_rng.choice([".", ".", "*", "+"]),
                "bright": self.py_rng.uniform(0.55, 1.0),
            }
            for _ in range(110)
        ]

        self.chars = np.full((GRID_H, GRID_W), " ", dtype="<U1")
        self.colors = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)

        # Light vector (from front-left-top) and view direction
        l_vec = np.array([-0.42, 0.55, -0.72], dtype=np.float32)
        self.light_dir = l_vec / np.linalg.norm(l_vec)
        v_vec = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        h_vec = self.light_dir + v_vec
        self.half_vec = h_vec / np.linalg.norm(h_vec)

    def draw_watermark(self, text: str = "@chwong.hawf"):
        r = GRID_H - 2
        start_c = GRID_W - len(text) - 2
        # Clear a small dark margin behind the handle for readability
        for rr in range(max(0, r - 1), min(GRID_H, r + 2)):
            for cc in range(max(0, start_c - 1), min(GRID_W, start_c + len(text) + 1)):
                self.chars[rr, cc] = " "
                self.colors[rr, cc] = BG_COLOR
        for i, ch in enumerate(text):
            c = start_c + i
            if 0 <= r < GRID_H and 0 <= c < GRID_W:
                self.chars[r, c] = ch
                self.colors[r, c] = (235, 245, 255)

    def render(self, t: float, dt: float):
        self.chars.fill(" ")
        self.colors.fill(0)

        # 1. Draw background falling snow layer
        for fl in self.snowflakes:
            fl["y"] += fl["vy"] * dt
            fl["x"] += (fl["vx"] + 0.9 * math.sin(t * 1.1 + fl["phase"])) * dt
            if fl["y"] >= GRID_H:
                fl["y"] = 0.0
                fl["x"] = self.py_rng.uniform(0, GRID_W)
            fl["x"] %= GRID_W
            r_i, c_i = int(fl["y"]), int(fl["x"])
            b = int(230 * fl["bright"])
            self.chars[r_i, c_i] = fl["ch"]
            self.colors[r_i, c_i] = (b, b, min(255, b + 15))

        # 2. Filter points that have reached their appear time
        c = self.cloud
        vis = t >= c.appear
        if not np.any(vis):
            self.draw_watermark("@chwong.hawf")
            return

        pts = c.pts[vis].copy()
        nrm = c.nrm[vis]
        col = c.col[vis].copy()
        spec = c.spec[vis]
        emis = c.emissive[vis]
        grp = c.group[vis]
        app = c.appear[vis]
        ph = c.phase[vis]

        # Subtle pop-in bounce for the star and gift boxes when they first appear
        age = t - app
        pop_mask = (grp == 2) | (grp == 4)
        if np.any(pop_mask):
            pop_u = np.clip(age[pop_mask] / 0.45, 0.0, 1.0)
            lift = (1.0 - pop_u) ** 2 * 0.25
            pts[pop_mask, 1] += lift

        # 3. Rotate the entire 3D scene around the Y axis
        yaw = t * 0.58
        cy, sy = math.cos(yaw), math.sin(yaw)
        x1 = pts[:, 0] * cy + pts[:, 2] * sy
        y1 = pts[:, 1]
        z1 = -pts[:, 0] * sy + pts[:, 2] * cy

        nx1 = nrm[:, 0] * cy + nrm[:, 2] * sy
        ny1 = nrm[:, 1]
        nz1 = -nrm[:, 0] * sy + nrm[:, 2] * cy

        # Tilt camera slightly downward (~13 deg) to show the snow disc and gift lids
        pitch = 0.23
        cp, sp = math.cos(pitch), math.sin(pitch)
        x2 = x1
        y2 = y1 * cp + z1 * sp
        z2 = -y1 * sp + z1 * cp

        nx2 = nx1
        ny2 = ny1 * cp + nz1 * sp
        nz2 = -ny1 * sp + nz1 * cp

        cam_dist = 5.15
        z_cam = z2 + cam_dist
        in_front = z_cam > 0.6

        x2, y2, z_cam = x2[in_front], y2[in_front], z_cam[in_front]
        nx2, ny2, nz2 = nx2[in_front], ny2[in_front], nz2[in_front]
        col = col[in_front]
        spec = spec[in_front]
        emis = emis[in_front]
        grp = grp[in_front]
        age = age[in_front]
        ph = ph[in_front]

        # 4. Perspective projection onto the ASCII grid
        fov = 60.0
        sx = np.rint(GRID_W * 0.5 + (x2 / z_cam) * (fov / ASPECT)).astype(np.int32)
        sy_scr = np.rint(GRID_H * 0.51 - (y2 / z_cam) * fov).astype(np.int32)

        in_bounds = (sx >= 0) & (sx < GRID_W) & (sy_scr >= 0) & (sy_scr < GRID_H)
        sx = sx[in_bounds]
        sy_scr = sy_scr[in_bounds]
        z_cam = z_cam[in_bounds]
        nx2, ny2, nz2 = nx2[in_bounds], ny2[in_bounds], nz2[in_bounds]
        col = col[in_bounds]
        spec = spec[in_bounds]
        emis = emis[in_bounds]
        grp = grp[in_bounds]
        age = age[in_bounds]
        ph = ph[in_bounds]

        if len(sx) == 0:
            self.draw_watermark("@chwong.hawf")
            return

        # 5. Compute 3D lighting (Lambert + Specular + Twinkling lights)
        ndotl = np.maximum(0.0, nx2 * self.light_dir[0] + ny2 * self.light_dir[1] + nz2 * self.light_dir[2])
        ndoth = np.maximum(0.0, nx2 * self.half_vec[0] + ny2 * self.half_vec[1] + nz2 * self.half_vec[2])
        spec_val = (ndoth ** 18) * spec

        # Soft fade-in when points first appear
        fade_in = np.clip(age / 0.25, 0.2, 1.0)
        lum = (0.28 + 0.68 * ndotl + 0.55 * spec_val + emis * 0.65) * fade_in

        # Fairy lights (group 6) and star (group 2) twinkle over time
        light_mask = grp == 6
        if np.any(light_mask):
            twk = 0.35 + 0.65 * (np.sin(t * 5.8 + ph[light_mask]) ** 2)
            lum[light_mask] = twk * 1.15 * fade_in[light_mask]

        star_mask = grp == 2
        if np.any(star_mask):
            lum[star_mask] *= 0.92 + 0.18 * math.sin(t * 6.5)

        lum_clamped = np.clip(lum, 0.08, 1.0)
        char_idx = np.clip((1 + lum_clamped * 8.4).astype(np.int32), 1, 9)
        ch_arr = RAMP[char_idx]

        # Use brighter characters for fairy lights
        if np.any(light_mask):
            bright_l = light_mask & (lum > 0.72)
            ch_arr[bright_l] = "@"
            ch_arr[light_mask & ~bright_l] = "*"

        # Final RGB color with white specular highlight
        shade_mul = (0.32 + 0.85 * lum_clamped)[:, None]
        rgb = col * shade_mul + (spec_val[:, None] * 145.0)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        # 6. Sort back-to-front (Painter's Algorithm / Z-buffer)
        order = np.argsort(-z_cam)
        self.chars[sy_scr[order], sx[order]] = ch_arr[order]
        self.colors[sy_scr[order], sx[order]] = rgb[order]

        # 7. Channel watermark at bottom-right corner
        self.draw_watermark("@chwong.hawf")


def main():
    pygame.init()

    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Christmas Tree")
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("Consolas,Courier New,DejaVu Sans Mono", CELL_H, bold=True)
    glyph_cache = {}

    def get_glyph(ch: str, r: int, g: int, b: int):
        key = (ch, r & 0xF8, g & 0xF8, b & 0xF8)
        surf = glyph_cache.get(key)
        if surf is None:
            surf = font.render(ch, True, (key[1], key[2], key[3]))
            glyph_cache[key] = surf
        return surf

    scene = ChristmasTreeScene()
    elapsed = 0.0
    paused = False

    while True:
        dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                elif event.key == pygame.K_r:
                    elapsed = 0.0
                    paused = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused

        if not paused:
            elapsed += dt

        scene.render(elapsed, 0.0 if paused else dt)

        screen.fill(BG_COLOR)
        ys, xs = np.nonzero(scene.chars != " ")
        blits = []
        for r, c in zip(ys.tolist(), xs.tolist()):
            col = scene.colors[r, c]
            surf = get_glyph(scene.chars[r, c], int(col[0]), int(col[1]), int(col[2]))
            blits.append((surf, (c * CELL_W, r * CELL_H)))
        screen.blits(blits)

        pygame.display.flip()


if __name__ == "__main__":
    main()