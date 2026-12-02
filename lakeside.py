import argparse
import ctypes
import math
import time
import tkinter as tk
import winsound
from bisect import bisect_right
from functools import cache
from pathlib import Path
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageChops, ImageTk

from seed_scene import DURATION as SEED_DURATION
from seed_scene import SeedStory


ASSETS = Path(__file__).resolve().parent / "assets"
WIDTH, HEIGHT = 576, 692
COLS, ROWS = 135, 162
FPS = 60
LOOP = 21.0
CREDIT = "@Nhatnam1712"
SCENES = {
    "lake": "Hồ qua ba mùa",
    "room": "Phòng đêm Giáng sinh",
    "santa": "Xe trượt tuyết đêm Noel",
    "seed": "Hạt giống",
}
MENU_TILES = (246, 174)
MENU_CARDS = ((30, 138), (296, 138), (30, 374), (296, 374))
CARD_WIDTH, CARD_HEIGHT = 250, 212
LIGHT_TIMES = (0, 1.5, 3.5, 5.4, 6.3, 8, 9.4, 10.5, 11.6, 12.8, 13.4, 14.2,
               16.8, 18.2, 19.3, 19.8, 20.3, 20.7, LOOP)
LIGHT_ENERGY = (.54, .68, .73, 1, .87, .54, .34, .39, .60, .48, .24, .05,
                .10, .07, .07, .19, .31, .57, .54)


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def progress(t, start, end):
    value = min(1, max(0, (t - start) / (end - start)))
    return value * value * (3 - 2 * value)


@cache
def dot_mask():
    py, px = np.indices((HEIGHT, WIDTH), dtype=np.float32)
    pitch = 64 / 15
    dx = (px + .5) % pitch - pitch / 2
    dy = (py + .5) % pitch - pitch / 2
    radius = np.hypot(dx, dy)
    profile = (1.0, 1.0, 1.0, 1.0, .99, .965, .90, .82, .72, .55, .45, .41)
    dots = np.interp(radius, np.arange(len(profile)) / 4 + .125, profile)
    return Image.fromarray((dots * 255).astype(np.uint8)).convert("RGB")


def render_dots(cells):
    return ImageChops.multiply(cells.resize((WIDTH, HEIGHT), Image.Resampling.NEAREST), dot_mask())


class Lake:
    duration = LOOP
    credit_y, stats_y = 644, 664
    hud_color = "#f0f1d6"
    clock_color = hud_color

    def __init__(self):
        with np.load(ASSETS / "seasonal-light.npz") as atlas:
            self.times = atlas["times"].tolist()
            self.plates = atlas["colors"].astype(np.float32)
        self.changes = np.diff(self.plates, axis=0)

        y, x = np.indices((ROWS, COLS), dtype=np.float32)
        rng = np.random.default_rng(712)
        self.water_rows = slice(82, 120)
        wr = self.water_rows
        by, bx = y[wr], x[wr]
        sample = self.plates[3][wr]
        shore = smooth((sample[:, :, 2] - sample[:, :, 1] * .79 + 5) / 18)
        self.water = shore * smooth((118 - bx) / 4) * smooth((120 - by) / 3)
        self.waves = by * 1.28 + bx * .075 + .85 * np.sin(bx * .135)

        u, v, phase, speed = rng.random((4, 560), dtype=np.float32)
        gx = np.rint(np.where(u < .68, 42 + (u / .68 - .5) * 49, (u - .68) / .32 * 116))
        gy = np.rint(84 + v * 34)
        self.glint_x, self.glint_y = gx, gy
        self.glint_phase = phase * math.tau
        self.glint_speed = 5 + (speed * 13).astype(int)
        self.glint_water = self.water[gy.astype(int) - wr.start, gx.astype(int)]
        self.glint_core = np.exp(-((gx - 43) / 24) ** 2 - ((gy - 100) / 17) ** 2)
        self.two_cell_glint = speed > .92
        self.winter_glint = speed > .79

        birth = np.r_[
            [.77, 1.42, 2.02, 2.63, 3.24, 3.89, 4.65, 5.90, 6.16],
            rng.uniform(6.65, 8.70, 29), rng.uniform(8.68, 9.65, 16),
            rng.uniform(9.85, 11.70, 40), rng.uniform(11.75, 12.61, 8),
        ].astype(np.float32)
        u, v, wind, tint, size, spin, depth = rng.random((7, len(birth)), dtype=np.float32)
        origin_x = 4 + 110 * u
        origin_y = 9 + 35 * v + 24 * (1 - u) * v
        target_y = 94 + 58 * depth
        duration = np.minimum((target_y - origin_y) / (18 + 14 * size), 14.25 - birth)
        rest = np.minimum(.62 + .99 * depth, 14.72 - birth - duration)
        green = birth < 6.45
        colors = np.column_stack((
            np.where(green, 130 + 66 * tint, 185 + 64 * tint),
            np.where(green, 150 + 61 * tint, 96 + 106 * tint),
            np.where(green, 37 + 34 * tint, 19 + 39 * tint),
        ))
        self.leaves = (birth, origin_x, origin_y, target_y, duration, rest, wind, size, spin, colors)
        self.snow = rng.random((6, 82), dtype=np.float32)

    def background(self, t):
        index = bisect_right(self.times, t) - 1
        weight = (t - self.times[index]) / (self.times[index + 1] - self.times[index])
        return self.plates[index] + self.changes[index] * weight

    @staticmethod
    def points(scene, x, y, color, opacity):
        if not len(x):
            return
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - ix, y - iy
        for dx, wx in ((0, 1 - fx), (1, fx)):
            for dy, wy in ((0, 1 - fy), (1, fy)):
                px, py = ix + dx, iy + dy
                valid = (px >= 0) & (px < COLS) & (py >= 0) & (py < ROWS)
                alpha = (opacity * wx * wy)[valid, None]
                old = scene[py[valid], px[valid]]
                pixel = color if color.ndim == 1 else color[valid]
                scene[py[valid], px[valid]] = old + (pixel - old) * alpha

    def lake(self, scene, t, cold):
        beat = t * math.tau / LOOP
        energy = np.interp(t, LIGHT_TIMES, LIGHT_ENERGY) ** 1.5
        waves = np.sin(self.waves - beat * 12) + .46 * np.sin(self.waves * 1.33 + beat * 9)
        shimmer = self.water * waves * (1.4 + 2.4 * energy)
        scene[self.water_rows] += shimmer[..., None] * np.array((.70, 1, .96), dtype=np.float32)

        phase = self.glint_phase
        pulse = .5 + .5 * np.sin(phase + beat * self.glint_speed)
        threshold = .84 - energy * (.50 + .19 * self.glint_core) - .16 * progress(energy, .69, 1)
        warm_alpha = smooth((pulse - threshold) * 2.7) * (.31 + .42 * energy)
        cold_alpha = smooth((pulse - (.935 - .15 * energy)) * 13) * .44 * self.winter_glint
        alpha = (warm_alpha * (1 - cold) + cold_alpha * cold) * self.glint_water
        x = self.glint_x + .33 * np.sin(beat * 11 + phase)
        y = self.glint_y
        glint = np.array((209, 247, 229)) * (1 - cold) + np.array((162, 192, 209)) * cold
        visible = alpha > .012
        self.points(scene, x[visible], y[visible], glint, alpha[visible])
        wide = visible & self.two_cell_glint
        self.points(scene, x[wide] + 1, y[wide], glint, alpha[wide] * .63)
        return int(np.count_nonzero(alpha > .15 + .045 * cold))

    def swing(self, scene, t, cold):
        angle = .065 * math.sin(math.tau * t / 4.2)
        sin_angle, cos_angle = math.sin(angle), math.cos(angle)
        rope_dark = np.array((95, 82, 44))
        rope_lit = np.array((183, 163, 102))
        ends = []
        for x, y in ((70, 34), (92, 38)):
            length = 112.6 - y
            ex, ey = x + sin_angle * length, y + cos_angle * length
            ends.append((ex, ey))
            rows = np.arange(y, math.ceil(ey))
            offsets = (rows - y) * math.tan(angle)
            opacity = np.minimum(1, (rows - y + 1) / 4) * .91
            pattern = np.where((rows[:, None] + x) % 4 == 0, rope_dark, rope_lit)
            self.points(scene, x + offsets, rows, pattern, opacity)
            self.points(
                scene, np.array((ex - .58, ex + .58)), np.array((ey - 2, ey - 1.1)),
                rope_lit, np.array((.82, .89))
            )

        (lx, ly), (rx, ry) = ends
        left, right = lx - 2.8, rx + 2.8
        plank_x = np.arange(math.floor(left), math.ceil(right) + 1)
        plank_y = np.interp(plank_x, (lx, rx), (ly, ry))
        alpha = np.clip(np.minimum(plank_x - left + 1, right - plank_x + 1), 0, 1)
        self.points(scene, plank_x, plank_y + 1.1, np.array((65, 52, 28)), alpha * .90)
        self.points(scene, plank_x, plank_y + .2, np.array((154, 127, 76)), alpha * .96)
        self.points(
            scene, plank_x, plank_y - .6, np.array((206, 173, 107)) * (1 - cold)
            + np.array((237, 246, 245)) * cold, alpha * .87
        )
        return round(math.degrees(angle), 1) + 0.0

    def weather(self, scene, t, cold):
        birth, ox, oy, target, duration, rest, wind, size, spin, colors = self.leaves
        age = t - birth
        active = (age >= 0) & (age < duration + rest)
        leaves = int(active.sum())
        if leaves:
            age, duration = age[active], duration[active]
            wind, size, spin = wind[active], size[active], spin[active]
            s = np.minimum(age / duration, 1)
            twist = math.tau * (spin + (1.45 + size) * s)
            x = ox[active] + (wind * 14 - 4) * s + (2 + 3.1 * size) * np.sin(twist)
            y = oy[active] + (target[active] - oy[active]) * s
            landed = age - duration
            floats = target[active] < 119 - np.maximum(0, x - 50) * .085
            glide = np.maximum(0, landed) * floats
            x += 1.6 * glide
            alpha = smooth(age * 4.8) * smooth((rest[active] - landed) * 2.9)
            face = np.abs(np.sin(twist * 2.3 - 1.9 * spin))
            alpha *= np.where(landed < 0, .49 + .48 * face, .66)
            shades = colors[active]
            x, y = .22 * np.rint(x) + .78 * x, .22 * np.rint(y) + .78 * y
            self.points(scene, x, y, shades, alpha)

            bright = (size * face > .49) & (landed < 0)
            self.points(scene, x[bright] + .83, y[bright] - .21, shades[bright], alpha[bright] * .54)
            impact = floats & (landed >= 0) & (landed < .52)
            radius = .75 + 3.6 * landed[impact]
            ripple_alpha = .27 * (1 - landed[impact] / .52)
            ripple = np.array((174, 215, 195))
            for side in (-1, 1):
                self.points(scene, x[impact] + side * radius, y[impact] + .24, ripple, ripple_alpha)

        if cold > 0:
            u, v, speed, drift, shade, size = self.snow
            x = (COLS + 10) * u - 5 + (1.7 + 3.3 * drift) * np.sin(t * (.71 + .31 * speed) + u * 11)
            y = ((ROWS + 8) * v + t * (5.2 + 5.7 * speed + 3.1 * size)) % (ROWS + 8) - 4
            x, y = .25 * np.rint(x) + .75 * x, .25 * np.rint(y) + .75 * y
            alpha = cold * (.59 + .36 * shade)
            color = np.array((219, 234, 245))
            self.points(scene, x, y, color, alpha)
            nearby = size > .85
            for dx, dy, strength in ((.85, .0, .68), (.05, .86, .57), (.84, .84, .39)):
                self.points(scene, x[nearby] + dx, y[nearby] + dy, color, alpha[nearby] * strength)
            flakes = int(np.count_nonzero((y >= 0) & (y < ROWS) & (x >= 0) & (x < COLS) & (alpha > .32)))
        else:
            flakes = 0
        return leaves, flakes

    def frame(self, t):
        t %= LOOP
        scene = self.background(t)
        cold = progress(t, 12.82, 13.48) * (1 - progress(t, 19.78, 20.32))
        frost = progress(t, 13.75, 15.05) * (1 - progress(t, 19.5, 20.4))
        sparkles = self.lake(scene, t, cold)
        angle = self.swing(scene, t, frost)
        leaves, flakes = self.weather(scene, t, cold)
        cells = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8))
        image = render_dots(cells)
        if 6.03 <= t < 13.25:
            season = "autumn"
        elif 13.25 <= t < 20.21:
            season = "winter"
        else:
            season = "summer"
        weather = f"flakes {flakes:2d}" if season == "winter" else f"leaves {leaves:2d}"
        status = f"{season:6s}   sparkles {sparkles:3d}   {weather}   swing {angle:+.1f}°"
        return image, status


class ChristmasScene:
    source_fps = 30
    hud_times = (0.1, 2.7, 5.4, 8.7, 12.1, 16.5, 19.1, 19.9)
    room_flame = (.96, .92, .83, .90, .94, .89, 1.02, .76)
    room_flakes = (88, 87, 93, 86, 94, 82, 91, 91)
    santa_altitude = (1217, 1482, 1395, 998, 976, 1472, 1421, 1335)
    santa_sparkles = (0, 0, 83, 128, 472, 111, 263, 251)
    santa_dots = (3045, 4704, 5488, 5654, 5829, 5548, 4377, 3582)
    gift_times = (7.45, 8.31, 9.32, 10.25, 11.16)

    def __init__(self, key):
        self.key = key
        with np.load(ASSETS / f"{key}.npz") as layers:
            self.background = layers["background"]
            self.pixels = layers["pixels"]
            self.colors = np.ascontiguousarray(layers["colors"].transpose(2, 0, 1))
        self.duration = len(self.colors) / self.source_fps
        if key == "room":
            self.credit_y, self.stats_y = 644, 664
            self.hud_color = "#f3e4ce"
            self.clock_color = "#f8f1e4"
        else:
            self.credit_y, self.stats_y = 629, 649
            self.hud_color = "#adb0bb"
            self.clock_color = "#f2c676"

    def frame(self, t):
        t %= self.duration
        position = t * self.source_fps
        index = int(position) % len(self.colors)
        weight = min(255, round((position % 1) * 256))
        following = (index + 1) % len(self.colors)
        # Blend the moving texture separately from the stationary parts of the scene.
        mix = np.multiply(self.colors[index], 256 - weight, dtype=np.uint16)
        mix += np.multiply(self.colors[following], weight, dtype=np.uint16)
        pixels = self.background.copy()
        pixels.reshape(-1, 3)[self.pixels] = (mix + 32) >> 6
        picture = Image.fromarray(pixels).resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)

        if self.key == "room":
            flame = np.interp(t, self.hud_times, self.room_flame)
            flakes = round(np.interp(t, self.hud_times, self.room_flakes))
            status = f"lights 92      flame {flame:.2f}      flakes {flakes:2d}"
        else:
            altitude = round(np.interp(t, self.hud_times, self.santa_altitude))
            sparkles = round(np.interp(t, self.hud_times, self.santa_sparkles))
            dots = round(np.interp(t, self.hud_times, self.santa_dots))
            presents = bisect_right(self.gift_times, t)
            status = f"altitude {altitude:,} m    presents {presents}    sparkles {sparkles}\ndots {dots:,}"
        return picture, status


class SeedScene:
    duration = SEED_DURATION
    credit_y, stats_y = 644, 664
    hud_color = clock_color = "#f0f1d6"

    def __init__(self):
        self.story = SeedStory()

    def frame(self, t):
        return render_dots(self.story.frame(t)), self.story.status(t)


def load_scene(key):
    if key == "lake":
        return Lake()
    if key == "seed":
        return SeedScene()
    return ChristmasScene(key)


class Window:
    def __init__(self, root, scene, key, benchmark=0, back=None):
        self.root, self.scene = root, scene
        self.key, self.back = key, back
        self.benchmark = benchmark
        self.benchmark_result = None
        self.frames = 0
        self.fullscreen = self.muted = False
        self.viewport = None
        self.photo = None
        self.timer = None

        root.title(f"Lakeside | {SCENES[key]}")
        root.configure(background="#080e0b")
        initial_height = min(HEIGHT, root.winfo_screenheight() - 90)
        root.geometry(f"{round(initial_height * WIDTH / HEIGHT)}x{initial_height}")
        root.minsize(175, 210)
        self.canvas = tk.Canvas(root, background="#080e0b", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.picture = self.canvas.create_image(0, 0, anchor=tk.NW)
        self.clock = self.label("ne", scene.clock_color)
        self.credit = self.label("nw")
        self.stats = self.label("nw")
        self.bindings = {
            "<Escape>": root.bind("<Escape>", self.escape),
            "<F11>": root.bind("<F11>", self.toggle_fullscreen),
            "<m>": root.bind("<m>", self.toggle_sound),
        }
        self.canvas.focus_set()
        root.update_idletasks()
        if not benchmark:
            self.play_sound()
        self.start = time.perf_counter()
        self.deadline = self.start
        self.draw()

    def label(self, anchor, color=None):
        shadow = self.canvas.create_text(0, 0, anchor=anchor, fill="#081008")
        text = self.canvas.create_text(0, 0, anchor=anchor, fill=color or self.scene.hud_color)
        return shadow, text

    def place_label(self, label, x, y, font):
        x += self.left
        y += self.top
        shadow, foreground = label
        self.canvas.coords(shadow, x + 1, y + 1)
        self.canvas.coords(foreground, x, y)
        for item in label:
            self.canvas.itemconfigure(item, font=font)

    def label_text(self, label, text):
        for item in label:
            self.canvas.itemconfigure(item, text=text)

    def play_sound(self):
        try:
            winsound.PlaySound(
                str(ASSETS / f"{self.key}.wav"),
                winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP | winsound.SND_NODEFAULT,
            )
        except RuntimeError:
            self.muted = True

    def toggle_sound(self, _event):
        self.muted = not self.muted
        if self.muted:
            winsound.PlaySound(None, 0)
        else:
            self.play_sound()

    def toggle_fullscreen(self, _event=None):
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)

    def escape(self, _event):
        if self.back:
            self.back()
        else:
            self.root.destroy()

    def stop(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
        self.canvas.destroy()
        self.root.attributes("-fullscreen", False)
        for key, binding in self.bindings.items():
            self.root.unbind(key, binding)
        winsound.PlaySound(None, 0)

    def draw(self):
        begin = time.perf_counter()
        elapsed = begin - self.start
        t = elapsed % self.scene.duration
        image, status = self.scene.frame(t)
        area_width, area_height = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(area_width / WIDTH, area_height / HEIGHT)
        size = max(1, round(WIDTH * scale)), max(1, round(HEIGHT * scale))
        if size != (WIDTH, HEIGHT):
            image = image.resize(size, Image.Resampling.BILINEAR)
        if self.viewport != (area_width, area_height):
            self.viewport = area_width, area_height
            self.left, self.top = (area_width - size[0]) // 2, (area_height - size[1]) // 2
            self.photo = ImageTk.PhotoImage(image, master=self.root)
            self.canvas.itemconfigure(self.picture, image=self.photo)
            self.canvas.coords(self.picture, self.left, self.top)
            font = ("Consolas", -max(7, round(11 * scale)))
            self.place_label(self.clock, 565 * scale, 9 * scale, font)
            self.place_label(self.credit, 12 * scale, self.scene.credit_y * scale, font)
            self.place_label(self.stats, 12 * scale, self.scene.stats_y * scale, font)
            self.label_text(self.credit, CREDIT)
        else:
            self.photo.paste(image)
        self.label_text(self.clock, f"• t {t:05.2f}s")
        self.label_text(self.stats, status)

        self.frames += 1
        if self.benchmark and elapsed >= self.benchmark:
            self.benchmark_result = f"{(self.frames - 1) / elapsed:.2f} FPS ({self.frames} frames, {elapsed:.2f} s)"
            self.root.quit()
            return
        self.deadline += 1 / FPS
        now = time.perf_counter()
        if self.deadline < now - 1 / FPS:
            self.deadline += math.floor((now - self.deadline) * FPS) / FPS
        self.timer = self.root.after(max(1, round((self.deadline - now) * 1000)), self.draw)


class Launcher:
    def __init__(self, root):
        self.root = root
        self.window = None
        self.selected = 0
        tile_width, tile_height = MENU_TILES
        with Image.open(ASSETS / "menu.png") as gallery:
            self.background = gallery.crop((0, 0, WIDTH, HEIGHT))
            self.previews = [
                gallery.crop((0, HEIGHT + row * tile_height, tile_width, HEIGHT + (row + 1) * tile_height))
                for row in range(len(SCENES))
            ]
        self.show()

    def show(self):
        if self.window:
            self.window.stop()
            self.window = None
        root = self.root
        root.title("Lakeside")
        root.configure(background="#0b160e")
        height = min(HEIGHT, root.winfo_screenheight() - 90)
        root.minsize(320, 385)
        root.geometry(f"{round(height * WIDTH / HEIGHT)}x{height}")
        self.menu = tk.Canvas(root, background="#0b160e", highlightthickness=0, takefocus=True)
        self.menu.pack(fill=tk.BOTH, expand=True)
        self.scale = 1.
        self.left = self.top = 0
        self.cards = []
        self.menu.bind("<Configure>", self.layout_menu)
        self.menu.bind("<Motion>", self.hover)
        self.menu.bind("<ButtonRelease-1>", self.click)
        keys = {"<Escape>": lambda _event: root.destroy(), "<Return>": self.open_selected}
        for key, step in (("<Left>", -1), ("<Right>", 1), ("<Up>", -2), ("<Down>", 2),
                          ("<Tab>", 1), ("<Shift-Tab>", -1)):
            keys[key] = lambda _event, step=step: self.move(step)
        self.menu_bindings = {key: root.bind(key, callback) for key, callback in keys.items()}
        self.menu.focus_set()

    def layout_menu(self, event):
        self.scale = min(event.width / WIDTH, event.height / HEIGHT)
        self.left = (event.width - WIDTH * self.scale) / 2
        self.top = (event.height - HEIGHT * self.scale) / 2
        canvas = self.menu
        canvas.delete("all")
        self.menu_photos = []
        self.cards = []

        def point(x, y):
            return self.left + x * self.scale, self.top + y * self.scale

        def photo(picture, x, y):
            size = tuple(max(1, round(d * self.scale)) for d in picture.size)
            image = picture if size == picture.size else picture.resize(size, Image.Resampling.BILINEAR)
            thumb = ImageTk.PhotoImage(image, master=self.root)
            self.menu_photos.append(thumb)
            canvas.create_image(*point(x, y), anchor="nw", image=thumb)

        def text(x, y, label, font_size, color, anchor="nw", bold=False):
            font = ("Consolas", -max(7, round(font_size * self.scale)), "bold" if bold else "normal")
            canvas.create_text(*point(x, y), anchor=anchor, text=label, font=font, fill=color)

        photo(self.background, 0, 0)
        text(30, 41, "Lakeside", 43, "#f2f1ce", bold=True)
        text(33, 96, "Chọn cảnh", 16, "#bece9b")
        for (x, y), title, preview in zip(MENU_CARDS, SCENES.values(), self.previews):
            coords = (*point(x, y), *point(x + CARD_WIDTH, y + CARD_HEIGHT))
            panel = canvas.create_rectangle(*coords, fill="#14271a")
            photo(preview, x + 2, y + 2)
            text(x + 11, y + 194, title, 15, "#edf1d2", anchor="w", bold=True)
            border = canvas.create_rectangle(*coords, width=max(1, round(self.scale * 2)), fill="")
            self.cards.append((panel, border))
        canvas.create_line(*point(30, 625), *point(546, 625), fill="#546647")
        text(30, 646, CREDIT, 12, "#d8e1bc", anchor="w")
        text(546, 646, "Phím mũi tên · Enter để mở", 12, "#c2d0aa", anchor="e")
        self.update_focus()

    def update_focus(self):
        for i, (panel, border) in enumerate(self.cards):
            active = i == self.selected
            self.menu.itemconfigure(panel, fill="#30442a" if active else "#14271a")
            self.menu.itemconfigure(border, outline="#d8e59b" if active else "#536349")

    def hit(self, event):
        x, y = (event.x - self.left) / self.scale, (event.y - self.top) / self.scale
        for index, (cx, cy) in enumerate(MENU_CARDS):
            if cx <= x <= cx + CARD_WIDTH and cy <= y <= cy + CARD_HEIGHT:
                return index
        return None

    def hover(self, event):
        index = self.hit(event)
        self.menu.configure(cursor="hand2" if index is not None else "")
        if index is not None and index != self.selected:
            self.selected = index
            self.update_focus()

    def click(self, event):
        index = self.hit(event)
        if index is not None:
            self.selected = index
            self.open_selected(event)

    def move(self, step):
        self.selected = (self.selected + step) % len(SCENES)
        self.update_focus()
        return "break"

    def open_selected(self, _event):
        self.select(tuple(SCENES)[self.selected])
        return "break"

    def select(self, key):
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            scene = load_scene(key)
        except (OSError, ValueError) as error:
            messagebox.showerror("Lakeside", f"Không mở được cảnh.\n{error}", parent=self.root)
            return
        finally:
            self.root.configure(cursor="")
        for event, binding in self.menu_bindings.items():
            self.root.unbind(event, binding)
        self.menu.destroy()
        self.window = Window(self.root, scene, key, back=self.show)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=float, default=0)
    parser.add_argument("--benchmark-log", type=Path)
    parser.add_argument("--snapshot", nargs=2, metavar=("TIME", "PNG"))
    parser.add_argument("--scene", choices=SCENES)
    args = parser.parse_args()
    key = args.scene or "lake"
    if args.snapshot:
        t, path = args.snapshot
        load_scene(key).frame(float(t))[0].save(path)
        return

    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    timer = ctypes.windll.winmm
    timer.timeBeginPeriod(1)
    try:
        root = tk.Tk()
        window = None
        if args.benchmark or args.scene:
            window = Window(root, load_scene(key), key, args.benchmark)
        else:
            Launcher(root)
        root.mainloop()
        if window and window.benchmark_result:
            if args.benchmark_log:
                args.benchmark_log.write_text(window.benchmark_result + "\n", encoding="utf-8")
            else:
                print(window.benchmark_result)
            root.destroy()
    finally:
        if not args.benchmark:
            winsound.PlaySound(None, 0)
        timer.timeEndPeriod(1)


if __name__ == "__main__":
    main()
