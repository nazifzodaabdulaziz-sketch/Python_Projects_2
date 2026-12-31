import math
import numpy as np
import pygame

# --- Настройки окна и рендера ---
WIN_W, WIN_H = 720, 900       # Размер окна
RENDER_W, RENDER_H = 360, 450 # Внутреннее разрешение
FPS = 60
TAU = math.tau

# --- Параметры лент и нитей ---
NUM_RIBBONS = 14
HAIRS_PER_RIBBON = 10
RIBBON_LIGHT = 0.085
HAIR_LIGHT = 0.14
TWIST = 2.6
HAIR_SPREAD = 0.85


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def value_noise(x, y, seed=0):
    n1 = np.sin(x * 1.7 + y * 2.3 + seed * 13.1)
    n2 = np.cos(x * 3.1 - y * 1.9 + seed * 7.7)
    n3 = np.sin((x + y) * 5.3 + seed * 3.3)
    return 0.5 + 0.25 * n1 + 0.15 * n2 + 0.10 * n3


class RibbonHeartRenderer:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.k = min(width, height) / 360.0
        self.rng = np.random.default_rng(42)
        self.ribbons = []
        self.sparkles = []
        self._build_scene()

    def _heart_curve(self, t, scale=1.0, phase=0.0, freq=1.0, amp=0.0):
        x = 16.0 * (np.sin(t) ** 3)
        y = -(13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t))

        base_scale = 8.4 * self.k * scale
        px = self.w * 0.5 + x * base_scale
        py = self.h * 0.48 + y * base_scale

        if len(px) > 1:
            dx = np.gradient(px)
            dy = np.gradient(py)
            length = np.hypot(dx, dy) + 1e-8
            nx, ny = -dy / length, dx / length
        else:
            nx, ny = np.zeros_like(px), np.zeros_like(py)

        wave = amp * self.k * np.sin(freq * t + phase)
        px += nx * wave
        py += ny * wave
        return px, py, nx, ny

    def _build_scene(self):
        for _ in range(NUM_RIBBONS):
            count = 260
            u = np.linspace(0.0, 1.0, count, dtype=np.float32)

            span = self.rng.uniform(0.55, 1.15)
            start_angle = self.rng.uniform(0, TAU)
            t = start_angle + u * TAU * span

            scale = self.rng.uniform(0.76, 1.06)
            freq = self.rng.choice([2.0, 3.0, 4.0])
            amp = self.rng.uniform(6.0, 18.0)
            phase = self.rng.uniform(0, TAU)

            px, py, nx, ny = self._heart_curve(t, scale=scale, phase=phase, freq=freq, amp=amp)
            path = np.stack([px, py], axis=-1)
            side = np.stack([nx, ny], axis=-1)

            width = self.rng.uniform(10.0, 24.0) * self.k
            light = self.rng.uniform(0.7, 1.25)
            profile = np.maximum(0.0, np.sin(np.pi * u)) ** 0.65

            twist, phase_r, lean = (
                self.rng.uniform(0, TAU),
                self.rng.uniform(0, TAU),
                self.rng.choice((-1.0, 1.0)),
            )
            seed, grain = int(self.rng.integers(1000)), self.rng.uniform(0, 50)
            columns = max(4, math.ceil(width * 0.75))

            v = np.linspace(-1.0, 1.0, columns, dtype=np.float32)
            across, along = np.meshgrid(v, u)
            length = count * 1.2

            streak = value_noise(across * width * 0.16 + grain, along * length / 90.0 + grain, seed)
            fine = value_noise(across * width * 0.50 + grain, along * length / 160.0 + grain, seed + 1)

            edge = (
                np.exp(-((across * lean - 0.90) / 0.10) ** 2)
                + 0.45 * np.exp(-((across * lean + 0.93) / 0.08) ** 2)
            )
            paint = 0.22 + 0.95 * (streak ** 2) + 0.55 * smoothstep(0.55, 0.9, fine) + 1.10 * edge
            paint = (
                paint
                * (0.30 + 0.70 * smoothstep(-1.1, 0.9, across * lean))
                * smoothstep(0.0, 0.08, along)
                * smoothstep(1.0, 0.90, along)
            )

            pts = path[:, None, :] + side[:, None, :] * (across * 0.5 * width * profile[:, None])[:, :, None]
            intensity = RIBBON_LIGHT * light * paint
            twist_phase = phase_r + TWIST * TAU * along
            speed = self.rng.uniform(0.7, 1.3) * lean

            self.ribbons.append({
                "pts": pts.reshape(-1, 2),
                "intensity": intensity.reshape(-1),
                "twist": twist_phase.reshape(-1),
                "speed": speed,
            })

            for _ in range(HAIRS_PER_RIBBON):
                spot = self.rng.uniform(-HAIR_SPREAD, HAIR_SPREAD)
                wander = 0.32 * np.sin(TAU * self.rng.uniform(0.4, 1.3) * u + self.rng.uniform(0, TAU))
                begin, end = np.sort(self.rng.uniform(-0.15, 1.15, 2))
                begin, end = min(begin, 0.45), max(end, 0.60)
                fade = smoothstep(begin, begin + 0.15, u) * smoothstep(end, end - 0.15, u)

                hair_offset = (0.5 * width + 5.0 * self.k) * (spot + wander) * (0.25 + 0.75 * profile)
                strength = HAIR_LIGHT * light * (self.rng.uniform(0.25, 1.0) ** 1.5) * fade

                h_pts = path + side * hair_offset[:, None]
                h_twist = phase_r + spot + TWIST * TAU * u

                self.ribbons.append({
                    "pts": h_pts,
                    "intensity": strength,
                    "twist": h_twist,
                    "speed": self.rng.uniform(0.4, 1.0) * lean,
                })

        for _ in range(55):
            ang = self.rng.uniform(0, TAU)
            px, py, _, _ = self._heart_curve(np.array([ang]), scale=self.rng.uniform(0.72, 1.12))
            self.sparkles.append({
                "x": float(px[0]) + self.rng.uniform(-12, 12),
                "y": float(py[0]) + self.rng.uniform(-12, 12),
                "phase": self.rng.uniform(0, TAU),
                "freq": self.rng.uniform(2.0, 5.0),
                "size": int(self.rng.choice([2, 3, 4])),
            })

    def render_frame(self, time_sec, trail_buffer):
        trail_buffer *= 0.84
        reveal = min(1.0, time_sec / 3.5)

        for item in self.ribbons:
            pts = item["pts"]
            n_total = len(pts)
            visible_count = int(n_total * reveal)
            if visible_count < 2:
                continue

            sub_pts = pts[:visible_count]
            sub_int = item["intensity"][:visible_count]
            sub_twist = item["twist"][:visible_count]

            shimmer = 0.55 + 0.45 * np.sin(sub_twist - time_sec * 3.2 * item["speed"])
            brightness = sub_int * shimmer

            pulse = 1.0 + 0.015 * math.sin(time_sec * 2.2)
            cx, cy = self.w * 0.5, self.h * 0.48
            xs = np.round((sub_pts[:, 0] - cx) * pulse + cx).astype(np.int32)
            ys = np.round((sub_pts[:, 1] - cy) * pulse + cy).astype(np.int32)

            mask = (xs >= 0) & (xs < self.w) & (ys >= 0) & (ys < self.h)
            xs, ys, b = xs[mask], ys[mask], brightness[mask]

            np.add.at(trail_buffer[:, :, 0], (xs, ys), b * 1.15)
            np.add.at(trail_buffer[:, :, 1], (xs, ys), b * 0.24)
            np.add.at(trail_buffer[:, :, 2], (xs, ys), b * 0.62)

        for sp in self.sparkles:
            glow = max(0.0, math.sin(time_sec * sp["freq"] + sp["phase"])) ** 3 * reveal
            if glow < 0.05:
                continue
            sx, sy = int(sp["x"]), int(sp["y"])
            sz = sp["size"]
            for d in range(-sz, sz + 1):
                falloff = (1.0 - abs(d) / (sz + 1)) * glow * 0.65
                if 0 <= sx + d < self.w and 0 <= sy < self.h:
                    trail_buffer[sx + d, sy] += np.array([1.0, 0.75, 0.90]) * falloff
                if 0 <= sx < self.w and 0 <= sy + d < self.h:
                    trail_buffer[sx, sy + d] += np.array([1.0, 0.75, 0.90]) * falloff

        mapped = 1.0 - np.exp(-trail_buffer * 1.65)
        rgb = np.clip(mapped * 255.0, 0, 255).astype(np.uint8)
        return rgb


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Glowing Ribbon Heart")
    clock = pygame.time.Clock()

    renderer = RibbonHeartRenderer(RENDER_W, RENDER_H)
    trail_buffer = np.zeros((RENDER_W, RENDER_H, 3), dtype=np.float32)

    scanline_overlay = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
    for x in range(0, WIN_W, 2):
        pygame.draw.line(scanline_overlay, (0, 0, 0, 45), (x, 0), (x, WIN_H))
    for y in range(0, WIN_H, 2):
        pygame.draw.line(scanline_overlay, (0, 0, 0, 45), (0, y), (WIN_W, y))

    start_ticks = pygame.time.get_ticks()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    renderer = RibbonHeartRenderer(RENDER_W, RENDER_H)
                    trail_buffer.fill(0.0)
                    start_ticks = pygame.time.get_ticks()

        elapsed = (pygame.time.get_ticks() - start_ticks) / 1000.0
        frame_rgb = renderer.render_frame(elapsed, trail_buffer)

        surf = pygame.surfarray.make_surface(frame_rgb)
        scaled = pygame.transform.smoothscale(surf, (WIN_W, WIN_H))

        screen.blit(scaled, (0, 0))
        screen.blit(scanline_overlay, (0, 0))
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
