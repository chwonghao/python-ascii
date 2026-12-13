import math
import random
import sys
import numpy as np
import pygame

GRID_W = 116
GRID_H = 58
CELL_W = 9
CELL_H = 14
WIN_W = GRID_W * CELL_W
WIN_H = GRID_H * CELL_H
FPS = 30

ASPECT = CELL_W / CELL_H
RAMP = np.array(list(" .:-=+*#%@"))
BG_COLOR = (3, 5, 13)

Y_GRID, X_GRID = np.mgrid[0:GRID_H, 0:GRID_W].astype(np.float32)


def ease_out_bounce(t: float) -> float:
    t = max(0.0, min(1.0, t))
    n1, d1 = 7.5625, 2.75
    if t < 1 / d1:
        return n1 * t * t
    elif t < 2 / d1:
        t -= 1.5 / d1
        return n1 * t * t + 0.75
    elif t < 2.5 / d1:
        t -= 2.25 / d1
        return n1 * t * t + 0.9375
    else:
        t -= 2.625 / d1
        return n1 * t * t + 0.984375


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def clamp_rgb(r, g, b):
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
    )


class AsciiBuffer:
    def __init__(self, w: int, h: int):
        self.w = w
        self.h = h
        self.chars = np.full((h, w), " ", dtype="<U1")
        self.colors = np.zeros((h, w, 3), dtype=np.uint8)

    def clear(self):
        self.chars.fill(" ")
        self.colors.fill(0)

    def put(self, r: int, c: int, ch: str, color):
        if 0 <= r < self.h and 0 <= c < self.w:
            self.chars[r, c] = ch
            self.colors[r, c] = color

    def draw_line(self, x0, y0, x1, y1, ch, color, thickness=0.65, progress=1.0):
        if progress <= 0.0:
            return
        ex = x0 + (x1 - x0) * progress
        ey = y0 + (y1 - y0) * progress
        steps = max(2, int(math.hypot(ex - x0, ey - y0) * 3))
        for i in range(steps + 1):
            u = i / steps
            px = x0 + (ex - x0) * u
            py = y0 + (ey - y0) * u
            r0, c0 = int(round(py)), int(round(px))
            rad = int(math.ceil(thickness))
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if math.hypot(dc * ASPECT, dr) <= thickness:
                        self.put(r0 + dr, c0 + dc, ch, color)


class SnowCoupleScene:
    def __init__(self):
        self.buf = AsciiBuffer(GRID_W, GRID_H)
        self.rng = random.Random(2026)

        # Background stars
        self.stars = [
            (
                self.rng.randint(1, 29),
                self.rng.randint(1, GRID_W - 2),
                self.rng.uniform(0, math.tau),
                self.rng.uniform(1.6, 4.0),
            )
            for _ in range(75)
        ]

        # Falling snowflakes
        self.snowflakes = [
            {
                "x": self.rng.uniform(0, GRID_W),
                "y": self.rng.uniform(0, GRID_H),
                "vy": self.rng.uniform(4.2, 11.5),
                "vx": self.rng.uniform(-1.8, 1.8),
                "phase": self.rng.uniform(0, math.tau),
                "ch": self.rng.choice([".", "*", "+", "."]),
                "bright": self.rng.uniform(0.6, 1.0),
            }
            for _ in range(115)
        ]

        # Twinkling lights on the two pine trees
        light_colors = [
            (255, 75, 95),
            (255, 220, 75),
            (80, 235, 255),
            (255, 130, 210),
        ]
        self.tree_lights = []
        for cx in (13.0, 102.0):
            for _ in range(16):
                ly = self.rng.uniform(22.0, 41.0)
                max_w = (ly - 19.0) * 0.42
                lx = cx + self.rng.uniform(-max_w, max_w)
                self.tree_lights.append(
                    (
                        int(round(ly)),
                        int(round(lx)),
                        self.rng.choice(light_colors),
                        self.rng.uniform(0, math.tau),
                        self.rng.uniform(3.0, 6.5),
                    )
                )

        # Shooting star schedule (t_start, duration, x0, y0, dx, dy)
        self.shooting_stars = [
            (1.2, 1.1, 18.0, 3.0, 38.0, 11.0),
            (7.4, 1.0, 88.0, 2.5, -36.0, 10.0),
            (12.2, 0.95, 28.0, 2.0, 42.0, 12.0),
            (18.6, 1.05, 84.0, 3.0, -40.0, 11.0),
        ]

        # ASCII fireworks schedule for the 13.5s - 20s+ climax
        fw_palettes = [
            [(255, 110, 175), (255, 190, 225), (255, 240, 160)],
            [(95, 225, 255), (175, 245, 255), (255, 255, 255)],
            [(255, 200, 75), (255, 120, 65), (255, 245, 180)],
            [(145, 255, 175), (90, 220, 255), (255, 255, 220)],
        ]
        self.fireworks = []
        fw_specs = [
            (13.0, 13.6, 26.0, 11.5, 0),
            (13.4, 14.0, 89.0, 10.5, 1),
            (14.5, 15.1, 58.0, 9.0, 2),
            (15.6, 16.2, 31.0, 12.5, 3),
            (16.3, 16.9, 83.0, 12.0, 0),
            (17.7, 18.3, 24.0, 10.0, 2),
            (18.5, 19.1, 91.0, 11.0, 1),
            (19.6, 20.2, 58.0, 10.5, 0),
            (21.4, 22.0, 30.0, 11.0, 1),
            (23.2, 23.8, 86.0, 10.5, 2),
        ]
        for launch_t, exp_t, fx, fy, pal_idx in fw_specs:
            sparks = []
            for k in range(30):
                ang = (k / 30.0) * math.tau + self.rng.uniform(-0.08, 0.08)
                spd = self.rng.uniform(7.5, 15.5)
                sparks.append((ang, spd, self.rng.choice(["*", "+", ".", "@"])))
            self.fireworks.append(
                {
                    "launch": launch_t,
                    "explode": exp_t,
                    "x": fx,
                    "y": fy,
                    "palette": fw_palettes[pal_idx],
                    "sparks": sparks,
                }
            )

        # Snow splash particles when snow spheres hit the ground
        self.impact_sparks = []
        for _ in range(26):
            ang = self.rng.uniform(-math.pi * 0.92, -math.pi * 0.08)
            spd = self.rng.uniform(7.0, 18.0)
            self.impact_sparks.append((ang, spd, self.rng.choice(["*", "+", "."])))

        self.ground_y = (
            47.2
            + 1.3 * np.sin(X_GRID[0] * 0.055)
            + 0.7 * np.cos(X_GRID[0] * 0.12 + 0.5)
        )

    def render_background(self, t: float):
        buf = self.buf
        buf.clear()

        # Aurora brightness fades in at intro and surges at 13.5s
        intro_fade = smoothstep(0.0, 2.2, t)
        climax_boost = 1.0 + 0.45 * smoothstep(13.2, 14.2, t)

        sky_mask = Y_GRID < (self.ground_y[None, :] - 1.0)
        wave1 = (
            10.5
            + 3.4 * np.sin(X_GRID * 0.065 + t * 0.75)
            + 1.6 * np.cos(X_GRID * 0.13 - t * 0.45)
        )
        wave2 = 17.0 + 2.8 * np.sin(X_GRID * 0.05 - t * 0.55 + 1.4)

        d1 = np.abs(Y_GRID - wave1)
        d2 = np.abs(Y_GRID - wave2)
        ribbon1 = np.exp(-(d1 ** 2) / 14.0)
        ribbon2 = np.exp(-(d2 ** 2) / 19.0)

        shimmer = 0.65 + 0.35 * np.sin(X_GRID * 0.22 - t * 2.1 + Y_GRID * 0.15)
        aurora = (
            (ribbon1 * 0.85 + ribbon2 * 0.68)
            * shimmer
            * np.clip(1.0 - Y_GRID / 32.0, 0.0, 1.0)
            * intro_fade
            * climax_boost
        )
        aur_mask = sky_mask & (aurora > 0.15)

        aur_idx = np.clip((aurora * 4.5).astype(int), 1, 4)
        aur_chars = np.array([" ", ".", ":", "~", "-"])
        buf.chars[aur_mask] = aur_chars[aur_idx[aur_mask]]

        # Shift aurora toward subtle pink-violet during the climax
        pink_shift = smoothstep(13.2, 14.5, t) * 55.0
        r_c = np.clip(18 + (38 + pink_shift) * ribbon2 * shimmer, 0, 255)
        g_c = np.clip(65 + 130 * aurora, 0, 255)
        b_c = np.clip(95 + 135 * aurora, 0, 255)
        buf.colors[aur_mask, 0] = r_c[aur_mask].astype(np.uint8)
        buf.colors[aur_mask, 1] = g_c[aur_mask].astype(np.uint8)
        buf.colors[aur_mask, 2] = b_c[aur_mask].astype(np.uint8)

        # Twinkling stars
        for sy, sx, phase, speed in self.stars:
            twk = (0.35 + 0.65 * (math.sin(t * speed + phase) ** 2)) * intro_fade
            ch = "." if twk < 0.62 else ("+" if twk < 0.86 else "*")
            col = clamp_rgb(180 * twk, 215 * twk, 255 * twk)
            buf.put(sy, sx, ch, col)

        # Shooting stars
        for s_t, dur, x0, y0, dx, dy in self.shooting_stars:
            if s_t <= t <= s_t + dur:
                u = (t - s_t) / dur
                hx = x0 + dx * u
                hy = y0 + dy * u
                for k in range(10):
                    tu = u - k * 0.025
                    if tu < 0:
                        continue
                    px = int(round(x0 + dx * tu))
                    py = int(round(y0 + dy * tu))
                    fade = (1.0 - k / 10.0) * math.sin(u * math.pi)
                    ch = "@" if k == 0 else ("*" if k < 3 else ("+" if k < 6 else "."))
                    buf.put(py, px, ch, clamp_rgb(255 * fade, 245 * fade, 200 * fade))

        # Crescent moon
        mx, my, mr = 96.0, 7.5, 4.3
        dx = (X_GRID - mx) * ASPECT
        dy = Y_GRID - my
        dist_main = np.hypot(dx, dy)
        dist_cut = np.hypot((X_GRID - (mx - 2.4)) * ASPECT, Y_GRID - (my - 0.8))

        halo = (dist_main >= mr) & (dist_main < mr + 2.3) & (dist_cut > mr * 0.85)
        buf.chars[halo] = "."
        buf.colors[halo] = (75, 95, 135)

        moon_mask = (dist_main <= mr) & (dist_cut > mr * 0.92)
        shade = np.clip(1.0 - dist_main / (mr + 0.5), 0.3, 1.0)
        idx = np.clip((5 + shade * 4).astype(int), 5, 9)
        buf.chars[moon_mask] = RAMP[idx[moon_mask]]
        buf.colors[moon_mask, 0] = np.clip(225 + 30 * shade[moon_mask], 0, 255).astype(np.uint8)
        buf.colors[moon_mask, 1] = np.clip(230 + 25 * shade[moon_mask], 0, 255).astype(np.uint8)
        buf.colors[moon_mask, 2] = np.clip(195 + 45 * shade[moon_mask], 0, 255).astype(np.uint8)

        # Snow-covered ground
        g_diff = Y_GRID - self.ground_y[None, :]
        ground_mask = g_diff >= 0.0
        depth = np.clip(g_diff / 10.0, 0.0, 1.0)
        wave_tex = 0.08 * np.sin(X_GRID * 0.35 + Y_GRID * 0.6)
        lum = np.clip(0.92 - 0.48 * depth + wave_tex, 0.2, 0.98)

        shadow = np.zeros_like(X_GRID)
        for cx, rx in [(39.0, 14.0), (76.0, 14.0), (13.0, 9.0), (102.0, 9.0)]:
            sx_d = (X_GRID - cx) / rx
            sy_d = (Y_GRID - (self.ground_y[None, :] + 1.8)) / 2.2
            shadow = np.maximum(shadow, np.exp(-(sx_d ** 2 + sy_d ** 2) * 1.4))

        lum = np.clip(lum - shadow * 0.42, 0.15, 0.98)
        g_idx = np.clip((lum * 8.5).astype(int), 1, 9)
        buf.chars[ground_mask] = RAMP[g_idx[ground_mask]]
        buf.colors[ground_mask, 0] = np.clip((110 + 135 * lum)[ground_mask], 0, 255).astype(np.uint8)
        buf.colors[ground_mask, 1] = np.clip((145 + 105 * lum)[ground_mask], 0, 255).astype(np.uint8)
        buf.colors[ground_mask, 2] = np.clip((195 + 60 * lum)[ground_mask], 0, 255).astype(np.uint8)

        # Two pine trees growing during 0.5s - 2.8s with blinking lights
        tree_growth = ease_out_cubic(smoothstep(0.5, 2.8, t))
        if tree_growth > 0.02:
            self.draw_pine_tree(cx=13.0, base_y=47.0, scale=1.0 * tree_growth)
            self.draw_pine_tree(cx=102.0, base_y=47.0, scale=1.05 * tree_growth)
            if tree_growth > 0.85:
                light_alpha = smoothstep(2.4, 3.2, t)
                for r, c, col, ph, spd in self.tree_lights:
                    blink = (0.35 + 0.65 * (math.sin(t * spd + ph) ** 2)) * light_alpha
                    if blink > 0.55:
                        ch = "@" if blink > 0.85 else "*"
                        buf.put(r, c, ch, clamp_rgb(col[0] * blink, col[1] * blink, col[2] * blink))

    def draw_pine_tree(self, cx: float, base_y: float, scale: float = 1.0):
        buf = self.buf
        trunk_h = max(1, int(4 * scale))
        for r in range(int(base_y - trunk_h), int(base_y + 1)):
            for c in range(int(cx - 1.5), int(cx + 2.5)):
                ch = "#" if abs(c - cx) < 1 else "|"
                buf.put(r, c, ch, (115, 72, 42))

        tiers = [
            (base_y - 4 * scale, 11.0 * scale, 9.5 * scale),
            (base_y - 10 * scale, 9.2 * scale, 8.5 * scale),
            (base_y - 16 * scale, 7.2 * scale, 7.5 * scale),
            (base_y - 21.5 * scale, 5.0 * scale, 6.2 * scale),
        ]
        for bottom_y, half_w, height in tiers:
            top_y = bottom_y - height
            for r in range(max(0, int(top_y)), min(GRID_H, int(bottom_y) + 1)):
                frac = (r - top_y) / max(1.0, height)
                w = half_w * frac
                for c in range(max(0, int(cx - w - 1)), min(GRID_W, int(cx + w + 2))):
                    dx = c - cx
                    if abs(dx) <= w:
                        light = 0.65 - 0.35 * (dx / max(1.0, w)) + 0.15 * (1.0 - frac)
                        edge_ratio = abs(dx) / max(0.5, w)
                        snow_chance = (1.0 - frac) * 0.8 + (edge_ratio ** 2) * 0.55
                        is_snow = (
                            (frac < 0.25)
                            or (edge_ratio > 0.72 and ((r * 7 + c * 13) % 5 != 0))
                            or (snow_chance > 0.95)
                        )
                        if is_snow:
                            ch = "@" if light > 0.75 else ("#" if light > 0.5 else "*")
                            col = clamp_rgb(200 + 50 * light, 225 + 30 * light, 250)
                        else:
                            idx = max(3, min(8, int(light * 7.5)))
                            ch = RAMP[idx]
                            col = clamp_rgb(18 + 25 * light, 85 + 95 * light, 55 + 50 * light)
                        buf.put(r, c, ch, col)

    def draw_impact_burst(self, cx: float, cy: float, dt: float):
        if dt <= 0.0 or dt > 1.1:
            return
        buf = self.buf
        fade = 1.0 - (dt / 1.1)
        for ang, spd, ch in self.impact_sparks:
            px = cx + math.cos(ang) * spd * dt / ASPECT
            py = cy + math.sin(ang) * spd * dt + 14.0 * dt * dt
            buf.put(int(round(py)), int(round(px)), ch, clamp_rgb(220 * fade, 240 * fade, 255 * fade))

    def draw_fireworks(self, t: float):
        buf = self.buf
        for fw in self.fireworks:
            if t < fw["launch"] or t > fw["explode"] + 1.85:
                continue
            if t < fw["explode"]:
                # Rising firework trail
                u = (t - fw["launch"]) / max(0.01, fw["explode"] - fw["launch"])
                cur_y = 46.0 + (fw["y"] - 46.0) * ease_out_cubic(u)
                for k in range(5):
                    py = int(round(cur_y + k * 0.9))
                    fade = 1.0 - k / 5.0
                    buf.put(py, int(round(fw["x"])), "|" if k > 0 else "*", clamp_rgb(255 * fade, 230 * fade, 160 * fade))
            else:
                # Firework burst in the sky
                dt = t - fw["explode"]
                fade = max(0.0, 1.0 - (dt / 1.85) ** 1.35)
                pal = fw["palette"]
                for i, (ang, spd, ch) in enumerate(fw["sparks"]):
                    drag = 1.0 - math.exp(-dt * 2.4)
                    px = fw["x"] + math.cos(ang) * spd * drag / ASPECT
                    py = fw["y"] + math.sin(ang) * spd * drag + 3.2 * dt * dt
                    base_col = pal[i % len(pal)]
                    twk = 0.75 + 0.25 * math.sin(t * 22.0 + i)
                    col = clamp_rgb(base_col[0] * fade * twk, base_col[1] * fade * twk, base_col[2] * fade * twk)
                    buf.put(int(round(py)), int(round(px)), ch, col)

    def draw_snow_sphere(self, cx: float, cy: float, radius: float):
        buf = self.buf
        nx = (X_GRID - cx) * ASPECT / radius
        ny = (Y_GRID - cy) / radius
        r2 = nx * nx + ny * ny
        mask = r2 <= 1.0
        if not np.any(mask):
            return

        nz = np.sqrt(np.maximum(0.0, 1.0 - r2[mask]))
        lx, ly, lz = -0.45, -0.52, 0.72
        diff = np.maximum(0.0, nx[mask] * lx + ny[mask] * ly + nz * lz)
        lum = np.clip(0.28 + 0.74 * diff + 0.12 * (diff ** 4), 0.18, 1.0)

        idx = np.clip((2 + lum * 7.5).astype(int), 2, 9)
        buf.chars[mask] = RAMP[idx]
        buf.colors[mask, 0] = np.clip(75 + 180 * (lum ** 1.15), 0, 255).astype(np.uint8)
        buf.colors[mask, 1] = np.clip(130 + 125 * (lum ** 1.05), 0, 255).astype(np.uint8)
        buf.colors[mask, 2] = np.clip(185 + 70 * lum, 0, 255).astype(np.uint8)

    def draw_face_and_buttons(self, cx: float, head_y: float, body_y: float, is_girl: bool, alpha: float, t: float):
        if alpha <= 0.05:
            return
        buf = self.buf

        def fade(col):
            return clamp_rgb(col[0] * alpha, col[1] * alpha, col[2] * alpha)

        # Natural eye blink every ~4 seconds
        blink_cycle = (t + (1.3 if is_girl else 0.0)) % 4.1
        is_blinking = blink_cycle > 3.92

        eye_y = int(round(head_y - 1.0))
        for ex_off in (-2.6, 2.6):
            ex = int(round(cx + ex_off))
            if is_blinking:
                buf.put(eye_y, ex, "^" if t > 13.5 else "-", fade((25, 30, 45)))
            else:
                buf.put(eye_y, ex, "@", fade((18, 22, 32)))
                buf.put(eye_y, ex + (1 if ex_off < 0 else -1), "#", fade((35, 42, 58)))
                if is_girl:
                    lash_x = ex + (-1 if ex_off < 0 else 1)
                    buf.put(eye_y - 1, lash_x, "'", fade((30, 30, 45)))

        # Slightly deeper blush during the climax
        blush_boost = 1.0 + 0.15 * smoothstep(13.5, 14.5, t)
        cheek_y = int(round(head_y + 0.8))
        for ch_off in (-4.4, 4.4):
            ch_x = int(round(cx + ch_off))
            buf.put(cheek_y, ch_x, "*", fade((255 * blush_boost, 120, 170)))
            buf.put(cheek_y, ch_x + (1 if ch_off < 0 else -1), ":", fade((255, 165, 195)))

        # Carrot nose
        nose_y = int(round(head_y + 0.5))
        dir_x = 1 if not is_girl else -1
        buf.put(nose_y, int(round(cx)), "@", fade((255, 125, 25)))
        buf.put(nose_y, int(round(cx + dir_x * 1)), "#", fade((255, 145, 35)))
        buf.put(nose_y, int(round(cx + dir_x * 2)), ">" if dir_x > 0 else "<", fade((245, 115, 20)))

        # Smiling mouth
        smile_pts = [(-2.5, 2.0), (-1.2, 2.7), (0.0, 2.9), (1.2, 2.7), (2.5, 2.0)]
        for sx_o, sy_o in smile_pts:
            buf.put(int(round(head_y + sy_o)), int(round(cx + sx_o)), "o", fade((35, 38, 52)))

        # Belly buttons
        btn_col = fade((235, 95, 155)) if is_girl else fade((28, 34, 48))
        for by_off in (-2.5, 0.5, 3.5):
            r = int(round(body_y + by_off))
            c = int(round(cx))
            buf.put(r, c, "@", btn_col)
            buf.put(r, c + 1, "#", btn_col)

    def draw_arms(self, cx_m: float, cx_g: float, body_y: float, progress: float, t: float):
        if progress <= 0.0:
            return
        buf = self.buf
        wood = (145, 92, 52)
        wood_hi = (175, 118, 72)
        mitten = (255, 115, 165)

        p = ease_out_cubic(progress)
        # Gentle outer-arm wave during the climax
        wave = 1.6 * math.sin(t * 5.2) * smoothstep(13.5, 14.5, t)

        # Left outer arm (snowman)
        lx0, ly0 = cx_m - 10.5, body_y - 3.5
        lx1, ly1 = cx_m - 21.0, body_y - 9.0 + wave
        buf.draw_line(lx0, ly0, lx1, ly1, "#", wood, thickness=0.6, progress=p)
        if p > 0.75:
            fp = (p - 0.75) / 0.25
            buf.draw_line(lx1 + 2.0, ly1 + 1.0, lx1 + 0.5, ly1 - 2.2, "*", wood_hi, thickness=0.45, progress=fp)
            buf.draw_line(lx1 + 2.0, ly1 + 1.0, lx1 - 2.2, ly1 + 0.5, "*", wood_hi, thickness=0.45, progress=fp)
            if fp > 0.6:
                buf.put(int(round(ly1)), int(round(lx1)), "@", mitten)
                buf.put(int(round(ly1)), int(round(lx1 - 1)), "#", mitten)

        # Right outer arm (snowgirl)
        rx0, ry0 = cx_g + 10.5, body_y - 3.5
        rx1, ry1 = cx_g + 21.0, body_y - 9.0 - wave
        buf.draw_line(rx0, ry0, rx1, ry1, "#", wood, thickness=0.6, progress=p)
        if p > 0.75:
            fp = (p - 0.75) / 0.25
            buf.draw_line(rx1 - 2.0, ry1 + 1.0, rx1 - 0.5, ry1 - 2.2, "*", wood_hi, thickness=0.45, progress=fp)
            buf.draw_line(rx1 - 2.0, ry1 + 1.0, rx1 + 2.2, ry1 + 0.5, "*", wood_hi, thickness=0.45, progress=fp)
            if fp > 0.6:
                buf.put(int(round(ry1)), int(round(rx1)), "@", mitten)
                buf.put(int(round(ry1)), int(round(rx1 + 1)), "#", mitten)

        # Inner arms reaching out to hold hands
        mid_x, mid_y = (cx_m + cx_g) * 0.5, body_y - 1.5
        buf.draw_line(cx_m + 10.5, body_y - 3.0, mid_x - 1.0, mid_y, "#", wood, thickness=0.6, progress=p)
        buf.draw_line(cx_g - 10.5, body_y - 3.0, mid_x + 1.0, mid_y, "#", wood, thickness=0.6, progress=p)

        if p > 0.85:
            for dc in (-2, -1, 0, 1, 2):
                buf.put(int(round(mid_y)), int(round(mid_x + dc)), "@", mitten)
            for dc in (-1, 0, 1):
                buf.put(int(round(mid_y - 1)), int(round(mid_x + dc)), "#", (255, 145, 185))

    def draw_scarves(self, cx_m: float, cx_g: float, neck_y: float, progress: float):
        if progress <= 0.0:
            return
        buf = self.buf
        p = ease_out_cubic(progress)

        m_palette = [(235, 55, 65), (45, 195, 95), (250, 175, 45)]
        half_w = 8.2 * p
        for r_off in range(0, 3):
            r = int(round(neck_y + r_off))
            for c in range(int(round(cx_m - half_w)), int(round(cx_m + half_w)) + 1):
                stripe = ((c + r_off * 2) // 2) % 3
                buf.put(r, c, "@" if r_off == 1 else "#", m_palette[stripe])

        if p > 0.45:
            tp = (p - 0.45) / 0.55
            tail_len = int(round(6.5 * tp))
            for i in range(tail_len):
                r = int(round(neck_y + 2 + i))
                c_base = int(round(cx_m - 4.2 - i * 0.25))
                for dc in range(3):
                    buf.put(r, c_base + dc, "|" if i == tail_len - 1 else "#", m_palette[(i + dc) % 3])

        g_palette = [(255, 110, 165), (255, 165, 200), (110, 225, 205)]
        for r_off in range(0, 3):
            r = int(round(neck_y + r_off))
            for c in range(int(round(cx_g - half_w)), int(round(cx_g + half_w)) + 1):
                stripe = ((c + r_off * 2) // 2) % 3
                buf.put(r, c, "@" if r_off == 1 else "#", g_palette[stripe])

        if p > 0.45:
            tp = (p - 0.45) / 0.55
            tail_len = int(round(7.0 * tp))
            for i in range(tail_len):
                r = int(round(neck_y + 2 + i))
                c_base = int(round(cx_g + 2.2 + i * 0.25))
                for dc in range(3):
                    buf.put(r, c_base + dc, "|" if i == tail_len - 1 else "#", g_palette[(i + dc) % 3])

    def draw_hats(self, cx_m: float, cx_g: float, head_y: float, progress: float):
        if progress <= 0.0:
            return
        buf = self.buf
        p = ease_out_bounce(progress)
        drop_off = (1.0 - p) * 14.0

        # Snowman's hat
        hat_base_y = head_y - 5.2 - drop_off
        for c in range(int(round(cx_m - 8.5)), int(round(cx_m + 9.0))):
            buf.put(int(round(hat_base_y)), c, "=", (75, 95, 125))
            buf.put(int(round(hat_base_y - 1)), c, "#", (95, 120, 155))
        for c in range(int(round(cx_m - 6.2)), int(round(cx_m + 6.8))):
            col = (235, 65, 75) if (c % 4 < 2) else (85, 210, 225)
            buf.put(int(round(hat_base_y - 2)), c, "@", col)
        for dy in range(3, 7):
            w = 6.2 - (dy - 3) * 0.55
            r = int(round(hat_base_y - dy))
            for c in range(int(round(cx_m - w)), int(round(cx_m + w)) + 1):
                if dy == 6:
                    buf.put(r, c, "*", (230, 245, 255))
                else:
                    light = 0.75 - 0.25 * ((c - cx_m) / max(1.0, w))
                    buf.put(r, c, "#" if light > 0.65 else "+", clamp_rgb(90 * light, 115 * light, 155 * light))

        # Pink earmuffs for the snowgirl
        ear_y = head_y - 5.4 - drop_off
        for c in range(int(round(cx_g - 6.0)), int(round(cx_g + 6.5))):
            arc = -0.06 * ((c - cx_g) ** 2) + 1.2
            r = int(round(ear_y - arc))
            buf.put(r, c, "=", (255, 110, 170))
            buf.put(r + 1, c, "#", (255, 145, 195))

        for side in (-1, 1):
            px = cx_g + side * 6.2
            py = ear_y - 1.2
            for dr in range(-3, 4):
                for dc in range(-4, 5):
                    dist = math.hypot(dc * ASPECT, dr)
                    if dist <= 2.35:
                        lum = 1.0 - dist / 2.6
                        ch = "@" if lum > 0.65 else ("#" if lum > 0.35 else "*")
                        buf.put(
                            int(round(py + dr)),
                            int(round(px + dc)),
                            ch,
                            clamp_rgb(235 + 20 * lum, 90 + 95 * lum, 155 + 75 * lum),
                        )

    def draw_love_heart(self, cx: float, cy: float, t: float, progress: float):
        if progress <= 0.0:
            return
        buf = self.buf
        # Expanding shockwave ring at the 13.5s climax
        ring_dt = t - 13.5
        if 0.0 < ring_dt < 1.2:
            rad = 2.0 + ring_dt * 18.0
            fade = 1.0 - ring_dt / 1.2
            for k in range(36):
                ang = (k / 36.0) * math.tau
                rx = int(round(cx + math.cos(ang) * rad / ASPECT))
                ry = int(round(cy + math.sin(ang) * rad))
                buf.put(ry, rx, "*" if k % 2 == 0 else ".", clamp_rgb(255 * fade, 130 * fade, 200 * fade))

        # Pulsing heart
        pulse = 1.0 + 0.16 * (math.sin(t * 5.8) ** 2)
        scale = ease_out_cubic(progress) * pulse

        for dr in range(-5, 6):
            for dc in range(-7, 8):
                x = (dc * ASPECT) / (2.4 * scale)
                y = -(dr) / (2.2 * scale)
                eq = (x * x + y * y - 1.0) ** 3 - (x * x) * (y ** 3)
                if eq <= 0.0:
                    lum = min(1.0, max(0.3, 1.0 - math.hypot(x, y) * 0.45))
                    ch = "@" if lum > 0.72 else "#"
                    buf.put(int(round(cy + dr)), int(round(cx + dc)), ch, clamp_rgb(255, 65 + 90 * lum, 130 + 70 * lum))

        # Rising heart sparkles
        if progress > 0.5:
            for i in range(7):
                rise = (t * 4.5 + i * 1.45) % 9.5
                sx = int(round(cx + math.sin(t * 2.4 + i * 1.9) * 6.5))
                sy = int(round(cy - 3.5 - rise))
                fade = max(0.0, 1.0 - rise / 9.5)
                ch = "*" if i % 2 == 0 else "+"
                buf.put(sy, sx, ch, clamp_rgb(255 * fade, 135 * fade, 200 * fade))

    def draw_title_banner(self, t: float):
        """Glowing title banner that reveals gradually in the finale (17.5s+)."""
        p = smoothstep(17.5, 19.6, t)
        if p <= 0.0:
            return
        buf = self.buf
        text = "*  S N O W M A N   &   M E  *"
        reveal = int(round(len(text) * p))
        start_c = (GRID_W - len(text)) // 2
        row = 4

        for i in range(reveal):
            ch = text[i]
            if ch == " ":
                continue
            wave = 0.72 + 0.28 * math.sin(t * 5.0 - i * 0.35)
            if ch == "*":
                col = clamp_rgb(255 * wave, 225 * wave, 110 * wave)
            else:
                col = clamp_rgb(255 * wave, 175 + 75 * wave, 220 + 35 * wave)
            buf.put(row, start_c + i, ch, col)

    def update_and_draw_snow(self, dt: float, t: float):
        buf = self.buf
        wind_boost = 1.0 + 0.8 * smoothstep(13.2, 14.5, t)
        for fl in self.snowflakes:
            fl["y"] += fl["vy"] * dt * (0.9 + 0.25 * wind_boost)
            fl["x"] += (fl["vx"] * wind_boost + 1.5 * math.sin(t * 1.4 + fl["phase"])) * dt
            if fl["y"] >= GRID_H:
                fl["y"] = 0.0
                fl["x"] = self.rng.uniform(0, GRID_W)
            fl["x"] %= GRID_W
            b = fl["bright"]
            buf.put(int(fl["y"]), int(fl["x"]), fl["ch"], clamp_rgb(215 * b, 235 * b, 255 * b))

    def draw_watermark(self, text: str = "@chwong.hawf"):
        buf = self.buf
        r = GRID_H - 2
        start_c = GRID_W - len(text) - 2
        # Clear a small dark margin behind the handle for readability over the snow ground
        for rr in range(r - 1, r + 2):
            for cc in range(start_c - 1, start_c + len(text) + 1):
                buf.put(rr, cc, " ", BG_COLOR)
        for i, ch in enumerate(text):
            buf.put(r, start_c + i, ch, (235, 245, 255))

    def render(self, t: float, dt: float):
        # 1. Aurora sky, stars, shooting stars, moon, snowy ground, and two lit pine trees
        self.render_background(t)

        # 2. ASCII fireworks behind the snowman couple
        self.draw_fireworks(t)

        # Snowman couple moves closer together as they hold hands (11.5s - 13.5s)
        close_in = ease_out_cubic(smoothstep(11.5, 13.5, t)) * 2.2
        cx_m = 39.0 + close_in
        cx_g = 76.0 - close_in
        target_body_y = 39.5
        target_head_y = 25.3

        # Gentle rhythmic bobbing after 13.5s
        dance_amp = smoothstep(13.5, 14.2, t)
        bob_m = 0.45 * math.sin(t * 5.2) * dance_amp
        bob_g = 0.45 * math.sin(t * 5.2 + 0.5) * dance_amp

        # 3. Lower bodies drop in (3.0s - 4.4s) with snow impact burst
        if t >= 3.0:
            p_body = smoothstep(3.0, 4.4, t)
            body_y_m = -10.0 + (target_body_y + 10.0) * ease_out_bounce(p_body) + bob_m
            body_y_g = -10.0 + (target_body_y + 10.0) * ease_out_bounce(p_body) + bob_g
            self.draw_snow_sphere(cx_m, body_y_m, radius=9.2)
            self.draw_snow_sphere(cx_g, body_y_g, radius=9.2)
            self.draw_impact_burst(cx_m, target_body_y + 7.5, t - 3.55)
            self.draw_impact_burst(cx_g, target_body_y + 7.5, t - 3.55)
        else:
            body_y_m = body_y_g = target_body_y

        # 4. Heads drop and stack on top (4.5s - 5.9s)
        if t >= 4.5:
            p_head = smoothstep(4.5, 5.9, t)
            head_y_m = -8.0 + (target_head_y + 8.0) * ease_out_bounce(p_head) + bob_m
            head_y_g = -8.0 + (target_head_y + 8.0) * ease_out_bounce(p_head) + bob_g
            self.draw_snow_sphere(cx_m, head_y_m, radius=6.1)
            self.draw_snow_sphere(cx_g, head_y_g, radius=6.1)
            self.draw_impact_burst(cx_m, target_head_y + 4.8, t - 5.05)
            self.draw_impact_burst(cx_g, target_head_y + 4.8, t - 5.05)
        else:
            head_y_m = head_y_g = target_head_y

        # 5. Faces & buttons (6.0s - 7.4s)
        p_face = smoothstep(6.0, 7.4, t)
        if p_face > 0.0:
            self.draw_face_and_buttons(cx_m, head_y_m, body_y_m, is_girl=False, alpha=p_face, t=t)
            self.draw_face_and_buttons(cx_g, head_y_g, body_y_g, is_girl=True, alpha=p_face, t=t)

        # 6. Stick arms grow & hold hands (7.5s - 9.2s)
        p_arms = smoothstep(7.5, 9.2, t)
        if p_arms > 0.0:
            self.draw_arms(cx_m, cx_g, (body_y_m + body_y_g) * 0.5, progress=p_arms, t=t)

        # 7. Scarves (9.3s - 10.9s)
        p_scarf = smoothstep(9.3, 10.9, t)
        if p_scarf > 0.0:
            self.draw_scarves(cx_m, cx_g, neck_y=(head_y_m + head_y_g) * 0.5 + 4.8, progress=p_scarf)

        # 8. Hat & pink earmuffs (11.0s - 12.6s)
        p_hat = smoothstep(11.0, 12.6, t)
        if p_hat > 0.0:
            self.draw_hats(cx_m, cx_g, head_y=(head_y_m + head_y_g) * 0.5, progress=p_hat)

        # 9. Climax glowing heart at 13.5s
        p_heart = smoothstep(13.5, 14.4, t)
        if p_heart > 0.0:
            self.draw_love_heart(
                (cx_m + cx_g) * 0.5,
                (body_y_m + body_y_g) * 0.5 - 6.5,
                t,
                progress=p_heart,
            )

        # 10. Finale title banner (17.5s+)
        self.draw_title_banner(t)

        # 11. Falling snow over the entire scene
        self.update_and_draw_snow(dt, t)

        # 12. Channel watermark at bottom-right corner
        self.draw_watermark("@chwong.hawf")


def main():
    pygame.init()

    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Snowman & Snowgirl")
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

    scene = SnowCoupleScene()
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
        chars = scene.buf.chars
        colors = scene.buf.colors

        ys, xs = np.nonzero(chars != " ")
        blits = []
        for r, c in zip(ys.tolist(), xs.tolist()):
            col = colors[r, c]
            surf = get_glyph(chars[r, c], int(col[0]), int(col[1]), int(col[2]))
            blits.append((surf, (c * CELL_W, r * CELL_H)))
        screen.blits(blits)

        pygame.display.flip()


if __name__ == "__main__":
    main()