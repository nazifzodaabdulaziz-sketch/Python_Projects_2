import os
import sys
import glob
import random
import math
import cv2
import numpy as np
import pygame

# --- НАСТРОЙКИ ---
COLOR_MODE = True                # True = цветное видео, False = классическое черно-белое
COLS = 140                       # Количество символов по ширине (больше = четче, но тяжелее для ПК)
CELL_W = 8                       # Ширина ячейки (пиксели)
CELL_H = 12                      # Высота ячейки (пиксели)
INTRO_DURATION = 2.8             # Длительность слетания осколков (сек)
CHARS = " .:-=+*#%@"             # Символы от темного к светлому
FPS = 30                         # Частота кадров

def find_latest_video():
    """Автоматически находит самое свежее видео в папке со скриптом."""
    folder = os.path.dirname(os.path.abspath(__file__))
    extensions = ("*.mp4", "*.mov", "*.mkv", "*.avi", "*.webm", "*.m4v")
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder, ext)))
        files.extend(glob.glob(os.path.join(folder, ext.upper())))

    if not files:
        print("Ошибка: в папке Python_Projects не найдено ни одного видео!")
        sys.exit(1)

    latest_file = max(files, key=os.path.getmtime)
    print(f"Запускаем новое видео: {os.path.basename(latest_file)}")
    return latest_file

def find_content_bounds(cap, threshold=15, sample_step=15):
    """Определяет границы контента, чтобы обрезать черные полосы сверху и снизу."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    top, bot = None, None
    h = None

    for idx in range(0, max(total_frames, 1), sample_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if h is None:
            h = gray.shape[0]
        nz = np.where(gray.max(axis=1) > threshold)[0]
        if len(nz):
            f_top, f_bot = int(nz[0]), int(nz[-1])
            top = f_top if top is None else min(top, f_top)
            bot = f_bot if bot is None else max(bot, f_bot)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if top is None or bot is None or bot <= top:
        return 0, h if h else 0
    return top, bot + 1

def load_video_frames(path, cols):
    """Загружает кадры видео и переводит их в матрицу символов и цветов."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Ошибка: не удалось открыть видео '{path}'")
        sys.exit(1)

    top, bot = find_content_bounds(cap)
    raw_gray = []
    raw_rgb = []
    rows = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if bot > top:
            frame = frame[top:bot, :]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if rows is None:
            h, w = gray.shape
            aspect = h / w
            rows = max(1, int(cols * aspect * (CELL_W / CELL_H)))

        small_g = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        raw_gray.append(small_g.astype(np.float32))

        if COLOR_MODE:
            small_c = cv2.resize(frame, (cols, rows), interpolation=cv2.INTER_AREA)
            # Квантуем цвета (округляем с шагом 16), чтобы видео работало плавно без тормозов
            quantized = (cv2.cvtColor(small_c, cv2.COLOR_BGR2RGB) // 16) * 16
            raw_rgb.append(quantized)

    cap.release()

    if not raw_gray:
        print("Ошибка: в видео не найдены кадры.")
        sys.exit(1)

    stack = np.stack(raw_gray, axis=0)
    lo, hi = np.percentile(stack, 5), np.percentile(stack, 95)
    if hi - lo < 1e-5:
        hi = lo + 1.0

    ascii_frames = []
    num_chars = len(CHARS) - 1

    for frame in raw_gray:
        normalized = np.clip((frame - lo) / (hi - lo), 0.0, 1.0)
        indices = (normalized * num_chars).astype(np.int32)
        ascii_frames.append(indices)

    return ascii_frames, raw_rgb, rows

def ease_out_expo(t):
    return 1.0 if t >= 1.0 else 1.0 - pow(2.0, -10.0 * t)

def main():
    video_path = find_latest_video()
    print("Загрузка и обработка кадров видео...")
    frames, rgb_frames, rows = load_video_frames(video_path, COLS)

    width = COLS * CELL_W
    height = rows * CELL_H

    pygame.init()
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("ASCII Video Assembly")
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("consolas", CELL_H, bold=True)
    bw_surfaces = [font.render(ch, True, (240, 240, 245)) for ch in CHARS]
    color_cache = {}

    def get_char_surface(char_idx, color_tuple=None):
        if not COLOR_MODE or color_tuple is None:
            return bw_surfaces[char_idx]
        key = (char_idx, color_tuple)
        surf = color_cache.get(key)
        if surf is None:
            surf = font.render(CHARS[char_idx], True, color_tuple)
            color_cache[key] = surf
        return surf

    # Генерируем разлёт осколков по кругу с задержкой, как в фото-версии
    start_positions = np.zeros((rows, COLS, 2), dtype=np.float32)
    delays = np.zeros((rows, COLS), dtype=np.float32)
    center_x, center_y = width / 2, height / 2

    for r in range(rows):
        for c in range(COLS):
            angle = random.uniform(0, 2 * math.pi)
            dist = random.uniform(width * 0.4, width * 1.1)
            sx = center_x + math.cos(angle) * dist
            sy = center_y + math.sin(angle) * dist
            start_positions[r, c] = (sx, sy)
            delays[r, c] = random.uniform(0.0, 0.25)

    start_ticks = pygame.time.get_ticks()
    frame_idx = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    start_ticks = pygame.time.get_ticks()

        screen.fill((8, 8, 10))
        elapsed = (pygame.time.get_ticks() - start_ticks) / 1000.0
        current_grid = frames[frame_idx]
        current_rgb = rgb_frames[frame_idx] if COLOR_MODE else None

        for r in range(rows):
            for c in range(COLS):
                char_idx = current_grid[r, c]
                if char_idx == 0:
                    continue

                tx = c * CELL_W
                ty = r * CELL_H
                delay = delays[r, c]

                if elapsed < INTRO_DURATION:
                    t = max(0.0, (elapsed - delay) / (INTRO_DURATION - delay))
                    eased = ease_out_expo(t)
                    sx, sy = start_positions[r, c]
                    x = sx + (tx - sx) * eased
                    y = sy + (ty - sy) * eased
                else:
                    x, y = tx, ty

                color = tuple(int(v) for v in current_rgb[r, c]) if COLOR_MODE else None
                screen.blit(get_char_surface(char_idx, color), (int(x), int(y)))

        pygame.display.flip()
        frame_idx = (frame_idx + 1) % len(frames)
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()
