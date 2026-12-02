import math
from bisect import bisect_right

import numpy as np
from PIL import Image, ImageColor, ImageDraw


COLS, ROWS = 135, 162
PERIOD = 180
DURATION = 46.0
ROOT_X, ROOT_Y = 67, 123
CHOPS = (34.55, 35.28, 36.02, 36.77, 37.53)
IMPACT = 39.68

LIGHT = (
    (0, "dry"), (4.35, "dry"), (6.18, "rain"), (9.8, "rain"),
    (12.7, "green"), (15.95, "green"), (17.5, "fall"), (18.7, "cold"),
    (20.4, "green"), (22.05, "green"), (23.65, "fall"), (24.55, "cold"),
    (26.35, "green"), (31.8, "green"), (35.4, "gold"), (40.6, "gold"),
    (45.35, "dry"), (DURATION, "dry"),
)
GROWTH = ((10.1, .0), (12.15, .05), (15.25, .20), (18.6, .34),
          (21.2, .50), (24.4, .69), (27.3, .90), (30.0, 1.))
INBOUND = ((0, 12, 68), (.9, 23, 63), (1.8, 32, 72), (2.7, 46, 89),
           (3.6, 59, 100), (4.58, ROOT_X, ROOT_Y - 1))
OUTBOUND = ((IMPACT + .02, 15, 109), (40.19, 47, 94), (41.06, 88, 66), (42.17, 138, 60),
            (43.3, 175, 73), (44.35, 197, 77), (45.3, 194, 64), (DURATION, PERIOD + 12, 68))

# Upper air, light in the valley, distant forest, dark soil and lit ground.
LAND_COLORS = {
    "dry": ("#364032", "#e5ce9e", "#697965", "#54432a", "#b39960"),
    "rain": ("#162833", "#86a5a9", "#385a58", "#253936", "#698476"),
    "green": ("#273c2f", "#d5e9b0", "#547967", "#233814", "#c9d759"),
    "fall": ("#3b2827", "#d5b783", "#76745b", "#372b1e", "#c79546"),
    "cold": ("#202b36", "#b7cad1", "#5f7582", "#344652", "#d6decf"),
    "gold": ("#312822", "#e7c78a", "#677b60", "#29251a", "#c6ae57"),
}
LEAF_COLORS = {
    "green": ("#162a12", "#304b16", "#557d22", "#8bae33", "#cee76a"),
    "fall": ("#35271a", "#5c3920", "#8a541f", "#bd7927", "#e8b852"),
    "gold": ("#302718", "#49411d", "#7a6426", "#a18132", "#e4c258"),
}


def ease(t, start, end):
    p = min(1., max(0., (t - start) / (end - start)))
    return p * p * (3. - 2. * p)


def bracket(keys, t):
    i = bisect_right(keys, t, key=lambda key: key[0]) - 1
    return keys[max(0, min(i, len(keys) - 2)):][:2]


def sample(keys, t):
    left, right = bracket(keys, t)
    weight = ease(t, left[0], right[0])
    return tuple(a + (b - a) * weight for a, b in zip(left[1:], right[1:]))


def colors(hex_colors):
    return np.array([ImageColor.getrgb(c) for c in hex_colors], dtype=np.float32)


def smooth(value):
    p = np.clip(value, 0., 1.)
    return p * p * (3 - 2 * p)


def mix(a, b, weight):
    return a + (b - a) * weight[..., None]


def noise(rng, width, height, scales):
    result = np.zeros((height, width), dtype=np.float32)
    for cols, rows, weight in scales:
        cells = rng.integers(0, 256, (rows, cols), dtype=np.uint8)
        tile = Image.fromarray(cells).resize((width, height), Image.Resampling.BICUBIC)
        result += (np.asarray(tile, dtype=np.float32) / 255 - .5) * weight
    return result


class Valley:
    def __init__(self, rng):
        y, x = np.indices((ROWS, PERIOD), dtype=np.float32)
        angle = math.tau * x / PERIOD
        crossfade = smooth(np.minimum(x, PERIOD - 1 - x) / 23)

        def surface(scales):
            grain = noise(rng, PERIOD, ROWS, scales)
            return grain * crossfade + np.roll(grain, PERIOD // 2, axis=1) * (1 - crossfade)

        relief = surface(((7, 5, .59), (17, 11, .34), (53, 47, .21), (PERIOD, ROWS, .11)))
        detail = surface(((11, 25, .39), (48, 69, .37), (PERIOD, ROWS, .24)))
        offset = (x - 56 + PERIOD / 2) % PERIOD - PERIOD / 2
        clearing = np.exp(-(offset / 53) ** 2 - ((y - 50) / 56) ** 2)
        far_edge = 61 + 11 * np.sin(angle - .32) + 6 * np.sin(angle * 2 + 1.4) + 3 * np.sin(angle * 5 - .7)
        near_edge = 80 + 6 * np.sin(angle * 2 + .14) + 3 * np.sin(angle * 4 - .7) + 1.5 * np.sin(angle * 10)
        far = smooth((y - far_edge + relief * 3) / 2.8)
        near = smooth((y - near_edge + relief * 4) / 1.9)
        land_edge = 101 + 2.3 * np.sin(angle * 2 + .45) + 1.6 * np.sin(angle * 5 + 1.7)
        land = smooth((y - land_edge - .5 * np.sin(angle * 19)) / 2.1)
        spread = np.maximum(10, 23 + (y - 101) * .24)
        route = np.exp(-((offset - (y - 105) * .40) / spread) ** 2)
        bright = .28 + .49 * route + .46 * relief + .28 * detail
        rich = smooth((bright - .14) / .70)
        grass = rng.random((ROWS, PERIOD))
        pines = Image.new("L", (PERIOD, ROWS))
        pen = ImageDraw.Draw(pines)
        for px in range(1, PERIOD, 3):
            base = int(97 + 2 * math.sin(px * .08))
            height = int(rng.integers(5, 14)) + int(3 * math.sin(px * .16))
            w = 1 + height // 5
            shade = int(rng.integers(93, 215))
            for shift in (0, height // 4, height // 2):
                tip = base - height + shift
                pen.polygon([(px, tip), (px - w, tip + height // 2), (px + w, tip + height // 2)], fill=shade)
        pine_silhouette = np.asarray(pines, dtype=np.float32) / 255
        self.plates = {}
        for name, hex_colors in LAND_COLORS.items():
            overhead, sun, far_color, dark, light = colors(hex_colors)
            fog = smooth(.13 + .37 * y / ROWS + .63 * clearing + relief * .38)
            air = mix(overhead, sun, fog)
            ridge = mix(far_color * .91, sun, smooth(.30 + relief * .54 + (y - 53) / 128) * .47)
            air = mix(air, ridge, far * .81)
            ridge = mix(far_color * .56, far_color * 1.14, smooth(.46 + relief * .78))
            air = mix(air, ridge, near * .89)
            air = mix(air, far_color * .53, pine_silhouette * .72)
            haze = np.exp(-((y - 94) / 7.5) ** 2) * (.22 + .21 * clearing)
            air = mix(air, sun, haze)
            base = mix(dark, light, rich) * (.97 - .10 * smooth((y - 128) / 34))[..., None]
            flecks = ((grass > .954) & (y > 106)) * (4 + 22 * rich)
            base += (detail * 21 + flecks)[..., None]
            picture = mix(air, base, land)
            tile = Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8))
            if name in ("dry", "rain"):
                self.cracks(tile, name)
            self.plates[name] = Image.fromarray(np.tile(np.asarray(tile), (1, 2, 1)))

        py, px = np.indices((ROWS, COLS), dtype=np.float32)
        left_light = (px - 28) - py * .28
        rays = sum(strength * np.exp(-((left_light - center) / width) ** 2)
                   for center, width, strength in ((-13, 6, .09), (6, 10, .23), (27, 5, .09)))
        self.rays = rays * smooth((py - 8) / 22) * (.30 + .70 * np.exp(-((py - 63) / 53) ** 2))
        self.vignette = .96 - .20 * np.maximum(((px - 67) / 75) ** 2, ((py - 73) / 102) ** 2)

    @staticmethod
    def cracks(tile, name):
        draw = ImageDraw.Draw(tile)
        rng = np.random.default_rng(314)
        for _ in range(36):
            x, y = int(rng.integers(0, PERIOD)), int(rng.integers(105, ROWS))
            width = 4 + (y - 105) // 8
            path = [(x - width, y + 2), (x - width // 2, y - 1), (x, y), (x + width, y - 3)]
            color = ("#5f5032" if name == "dry" else "#324642")
            draw.line(path, fill=color)
            draw.line((x, y, x + 2, y + width // 2), fill=color)

    def frame(self, t, camera, rain):
        a, b = bracket(LIGHT, t)
        left = camera % PERIOD
        box = (left, 0, left + COLS, ROWS)
        backdrop = self.plates[a[1]].crop(box)
        if a[1] != b[1]:
            backdrop = Image.blend(backdrop, self.plates[b[1]].crop(box), ease(t, a[0], b[0]))
        raw = np.array(backdrop, dtype=np.float32)
        phase = .84 + .16 * math.cos(math.tau * t / DURATION * 2)
        light = self.rays * phase * (1 - .92 * rain)
        raw = mix(raw, np.array((218, 228, 168), dtype=np.float32), light)
        return Image.fromarray(np.clip(raw * self.vignette[..., None], 0, 255).astype(np.uint8))


class Oak:
    size = (111, 120)
    pivot = (56, 116)

    def __init__(self, rng):
        self.wood = self.draw_wood()
        y, x = np.indices(self.size[::-1], dtype=np.float32)
        grit = noise(rng, *self.size, ((9, 10, .72), (22, 23, .49), (57, 65, .26), (111, 120, .19)))
        coarseness = noise(rng, *self.size, ((16, 15, .87), (41, 43, .37), (111, 120, .22)))
        crown = np.full(x.shape, -1., dtype=np.float32)
        shade = np.zeros(x.shape, dtype=np.float32)
        for cx, cy, rx, ry in (
            (20, 42, 16, 17), (19, 32, 15, 13), (34, 27, 16, 20),
            (37, 17, 13, 14), (52, 18, 20, 16), (65, 22, 18, 20),
            (76, 30, 17, 18), (91, 40, 17, 16), (86, 52, 16, 17),
            (68, 49, 17, 21), (50, 41, 21, 19), (34, 56, 18, 17),
        ):
            dist = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            mask = 1 - dist + grit * .67 > 0
            rim = np.sqrt(np.maximum(0, 1 - dist))
            sun = .24 + .23 * (cy - y) / ry + .09 * (cx - x) / rx + rim * .27
            shade[mask] = (sun + .67 * grit + .21 * coarseness)[mask]
            crown[mask] = (np.abs(coarseness + .28) * 1.22 + dist * .43)[mask]
        self.shade = shade
        self.crown = crown
        self.leaf_colors = {name: colors(palette) for name, palette in LEAF_COLORS.items()}

    @classmethod
    def draw_wood(cls):
        image = Image.new("RGBA", cls.size)
        draw = ImageDraw.Draw(image)
        for lane, width in (
            ([(56, 74), (44, 65), (33, 52), (18, 43), (14, 33)], 6),
            ([(56, 75), (66, 65), (78, 53), (92, 48), (97, 42)], 6),
            ([(55, 66), (47, 52), (41, 41), (33, 29)], 4),
            ([(56, 61), (61, 43), (70, 29), (71, 20)], 4),
            ([(56, 52), (53, 37), (50, 26), (54, 15)], 4),
            ([(74, 55), (84, 54), (99, 49)], 3),
            ([(32, 52), (26, 36), (19, 28)], 3),
        ):
            draw.line(lane, fill="#241f15", width=width, joint="curve")
            draw.line([(x - 1, y - 1) for x, y in lane], fill="#543e26", width=max(1, width - 3))
        draw.polygon([(41, 117), (48, 110), (50, 87), (51, 74), (52, 61), (52, 43),
                      (57, 56), (60, 75), (61, 102), (65, 111), (74, 117), (61, 115),
                      (55, 118), (49, 116)], fill="#251f15")
        draw.polygon([(44, 116), (50, 108), (52, 90), (53, 73), (54, 61), (56, 74), (56, 98),
                      (58, 111), (62, 116), (56, 113), (49, 115)], fill="#593f25")
        draw.line((48, 114, 52, 103, 53, 91, 54, 83, 54, 72), fill="#866039")
        draw.line((54, 105, 55, 96, 55, 90, 54, 85), fill="#3a2919")
        draw.ellipse((54, 94, 58, 99), fill="#211b15")
        return image

    def paint(self, image, t, x, age, rain, winter):
        if age <= .001 or not -110 < x < COLS + 70:
            return
        if age < .071:
            draw = ImageDraw.Draw(image)
            height = max(1, round(age * 118))
            tip = (x - 1, ROOT_Y - height)
            draw.line((x, ROOT_Y, *tip), fill="#728b35", width=1)
            draw.line((tip[0] - 2, tip[1] - 1, *tip, tip[0] + 2, tip[1] - 2), fill="#cbd96f")
            return
        first, last = bracket(LIGHT, t)
        calm = self.leaf_colors["green"]
        a = self.leaf_colors.get(first[1], calm)
        b = self.leaf_colors.get(last[1], calm)
        palette = a + (b - a) * ease(t, first[0], last[0])
        phase = np.clip((self.shade + .10) * 4, 0, 4)
        shade = np.stack([np.interp(phase, np.arange(5), component) for component in palette.T], axis=-1)
        limit = (.99 - .92 * winter) * (.70 + .30 * age)
        cover = (self.crown >= 0) & (self.crown < limit)
        shade *= max(.75, 1 - .23 * rain)
        rgba = np.empty((*cover.shape, 4), dtype=np.uint8)
        rgba[..., :3] = shade
        rgba[..., 3] = cover * 255
        tree = self.wood.copy()
        tree.alpha_composite(Image.fromarray(rgba))
        tree = tree.resize(tuple(max(1, round(v * age)) for v in self.size), Image.Resampling.NEAREST)
        pivot_x, pivot_y = (round(v * age) for v in self.pivot)
        if t < CHOPS[-1] + .13:
            sway = round(math.sin(t * 2.25) * age * .52)
            image.paste(tree, (x - pivot_x + sway, ROOT_Y - pivot_y), tree)
            cuts = bisect_right(CHOPS, t)
            if cuts:
                ImageDraw.Draw(image).polygon([(x + 4, ROOT_Y - 10), (x + 4 - cuts, ROOT_Y - 7),
                                               (x + 3, ROOT_Y - 4)], fill="#c59453")
            return
        falling = np.clip((t - CHOPS[-1] - .13) / (IMPACT - CHOPS[-1] - .13), 0, 1)
        angle = math.radians(90 * falling ** 2.15 + 4 * ease(t, IMPACT, IMPACT + .23))
        squash = 1 - .64 * ease(t, IMPACT - .15, IMPACT + .19)
        span = 1 - .49 * ease(t, 38.66, IMPACT + .12)
        sin, cos = math.sin(angle), math.cos(angle)
        base = ROOT_Y - 4
        affine = (cos / span, -sin / squash, pivot_x - cos / span * x + sin / squash * base,
                  sin / span, cos / squash, pivot_y - 4 - sin / span * x - cos / squash * base)
        fallen = tree.transform(image.size, Image.Transform.AFFINE, affine, Image.Resampling.NEAREST)
        image.paste(fallen, (0, 0), fallen)
        if falling > .06:
            draw = ImageDraw.Draw(image)
            draw.polygon([(x - 7, ROOT_Y), (x - 4, ROOT_Y - 5), (x + 3, ROOT_Y - 5),
                          (x + 6, ROOT_Y)], fill="#44301c")
            draw.ellipse((x - 4, ROOT_Y - 7, x + 3, ROOT_Y - 4), fill="#b5834a")


class SeedStory:
    def __init__(self):
        rng = np.random.default_rng(153)
        self.land = Valley(rng)
        self.oak = Oak(rng)
        self.rain = rng.random((125, 4))
        self.air = rng.random((80, 4))
        self.grass = rng.random((120, 4))

    def frame(self, t):
        t %= DURATION
        cam = round(PERIOD * ease(t, 40.27, DURATION))
        x = ROOT_X - cam
        age, = sample(GROWTH, t)
        rain = ease(t, 5.06, 6.51) * (1 - ease(t, 9.6, 11.15))
        winter = max(ease(t, 17.55, 18.65) * (1 - ease(t, 19.09, 20.4)),
                     ease(t, 23.57, 24.5) * (1 - ease(t, 25.06, 26.4)))
        image = self.land.frame(t, cam, rain)
        self.ground_life(image, t, x, age, rain)
        self.oak.paint(image, t, x, age, rain, winter)
        self.lumberjack(image, t, cam)
        self.weather(image, t, cam, rain, winter)
        self.wind_seed(image, t, cam, age)
        return image

    def ground_life(self, image, t, x, age, rain):
        draw = ImageDraw.Draw(image)
        water = ease(t, 5.8, 8.4) * (1 - ease(t, 10.6, 14.4))
        if water > .08:
            for i, (offset, y, width) in enumerate(((-26, 127, 12), (30, 142, 14), (-10, 151, 18))):
                px = x + offset
                if not 0 <= px < COLS:
                    continue
                width = round(width * water)
                ground = np.asarray(image.getpixel((px, y)))
                color = tuple((ground + (np.array((91, 138, 137)) - ground) * water).astype(int))
                draw.ellipse((px - width, y - 2, px + width, y + 2), fill=color)
                wave = round(1 + ((t * 2.4 + i * .27) % 1) * (width / 2))
                if rain > .15:
                    draw.line((px - wave, y, px + wave, y), fill="#a6bc9d")
        if age > .024 and -38 < x < COLS + 34:
            width = round(6 + age * 44)
            shadow = Image.new("L", image.size)
            ImageDraw.Draw(shadow).ellipse((x - width, ROOT_Y - 3, x + width // 2, ROOT_Y + 8),
                                           fill=round(age * 122))
            image.paste((22, 27, 15), (0, 0), shadow)
            for a, b, c, d in self.grass[:round(age * len(self.grass))]:
                px = round(x + (a - .5) * 112)
                py = round(ROOT_Y - 10 + b * 39)
                height = 1 + round(c * age * 5)
                if 0 <= px < COLS:
                    draw.line((px, py, px - 1, py - height), fill="#4b662a" if d > .5 else "#334521")
                    if d > .79:
                        draw.point((px - 1, py - height), fill="#a9b45a")

    @staticmethod
    def lumberjack(image, t, camera):
        if t < 30.9:
            return
        approach = ease(t, 30.9, 34.0)
        x = round(152 + (ROOT_X + 18 - 152) * approach + 6 * ease(t, 37.6, 39.6)) - camera
        y = ROOT_Y + 1
        if not -18 < x < COLS + 15:
            return
        beat = min(CHOPS, key=lambda v: abs(v - t))
        windup = ease(t, beat - .51, beat - .17) * (1 - ease(t, beat - .17, beat))
        hit = ease(t, beat - .15, beat) * (1 - ease(t, beat + .04, beat + .32))
        step = round(math.sin(t * 12) * (1 - approach) * 3)
        draw = ImageDraw.Draw(image)
        draw.line((x - 2, y - 6, x - 1 + step, y - 1), fill="#312c24", width=2)
        draw.line((x + 2, y - 6, x + 1 - step, y - 1), fill="#51483a", width=2)
        draw.rectangle((x - 3, y - 13, x + 2, y - 6), fill="#425344")
        draw.line((x - 3, y - 12, x - 3, y - 7), fill="#738567")
        draw.rectangle((x - 3, y - 16, x, y - 13), fill="#b88a5b")
        draw.line((x - 4, y - 17, x + 2, y - 17), fill="#9a603c", width=2)
        hand = (x - 4 + round(windup * 5), y - 10 - round(windup * 5))
        head = (hand[0] - 5 - round(5 * hit) + round(8 * windup),
                hand[1] - 3 - round(6 * windup) + round(5 * hit))
        draw.line((x - 1, y - 11, *hand), fill="#748972")
        draw.line((*hand, *head), fill="#98754d")
        draw.line((head[0] - 1, head[1] - 1, head[0] + 1, head[1] + 1), fill="#c8c3a1")
        elapsed = t - beat
        if 0 <= elapsed < .43:
            for i in range(8):
                px = ROOT_X + 3 - camera + round(elapsed * (13 + i * 4))
                py = y - 8 - round(elapsed * (14 + i * 2) - elapsed ** 2 * 47)
                draw.point((px, py), fill="#d6af68")

    def weather(self, image, t, cam, rain, winter):
        draw = ImageDraw.Draw(image)
        for x, y, speed, brightness in self.rain[:round(rain * len(self.rain))]:
            px = round((COLS * x + t * (21 + 11 * speed)) % (COLS + 8)) - 4
            py = round((ROWS * y + t * (76 + 37 * speed)) % (ROWS + 8))
            color = "#9bbeb7" if brightness > .82 else "#698b84"
            draw.line((px - 1, py - 2 - round(speed * 2), px, py), fill=color)
        if winter > .08:
            for x, y, speed, brightness in self.air[:round(winter * 59)]:
                px = round((COLS * x + math.sin(t * .79 + speed * 8) * 3) % COLS)
                py = round((ROWS * y + t * (5 + 8 * speed)) % ROWS)
                draw.point((px, py), fill="#ced9d1" if brightness > .58 else "#a8b4b5")
        motes = ease(t, 12, 15.5) * (1 - winter) * (1 - ease(t, 36.8, IMPACT))
        if motes > .12:
            for x, y, speed, light in self.air[:round(motes * 36)]:
                shine = .5 + .5 * math.sin(t * (2.1 + speed * 2.8) + light * math.tau)
                if shine < .68:
                    continue
                px = round((t * (1.4 + speed * 3.3) + 93 * x) % (COLS + 6)) - 3
                py = round(19 + y * 126 + math.sin(t * .59 + speed * 12) * 2)
                draw.point((px, py), fill="#dadea2" if shine > .91 else "#a0ad75")
        fall = t - IMPACT
        if 0 <= fall < 2.25:
            strength = ease(fall, 0, .29) * (1 - ease(fall, .39, 2.25))
            for a, b, c, d in self.air[:round(strength * 70)]:
                px = round(14 + a * 53 + fall * (4 + 8 * b)) - cam
                py = round(ROOT_Y + 1 - c * 10 - fall * (3 + 6 * d))
                if 0 <= px < COLS:
                    draw.point((px, py), fill="#ac995d" if b > .65 else "#786e40")

    @staticmethod
    def wind_seed(image, t, camera, age):
        draw = ImageDraw.Draw(image)
        if t < 4.58:
            x, y = sample(INBOUND, t)
        elif t >= OUTBOUND[0][0]:
            x, y = sample(OUTBOUND, t)
            x -= camera
            for i in range(5):
                earlier = t - .12 - .09 * i
                if OUTBOUND[0][0] < earlier < 43.25:
                    trail, height = sample(OUTBOUND, earlier)
                    draw.point((round(trail - camera + math.sin(i + t) * 4), round(height + i - 2)), fill="#c6b26b")
        else:
            if age < .018:
                draw.line((ROOT_X - 1, ROOT_Y - 1, ROOT_X + 1, ROOT_Y - 1), fill="#b4955d")
                draw.point((ROOT_X, ROOT_Y - 2), fill="#e2cd83")
            return
        x, y = round(x), round(y)
        flutter = round(math.sin(math.tau * t / DURATION * 83))
        draw.line((x - 9, y, x - 6, y), fill="#928a55")
        draw.point((x - 12, y + 2), fill="#b2a572")
        draw.line((x, y + 1, x + 3, y - 1 + flutter), fill="#ffe49c", width=1)
        draw.point((x, y), fill="#bb8b54")

    @staticmethod
    def status(t):
        phases = (
            (0, "Hạt theo gió"), (4.58, "Đất khô"), (5.13, "Mưa"),
            (10.65, "Nảy mầm     năm 1"), (15.2, "Cây non     năm 12"),
            (21.1, "Tán lá     năm 45"), (28.7, "Cổ thụ     năm 120"),
            (31.5, "Người tiều phu"), (37.66, "Cây đổ"), (39.70, "Hạt mới theo gió"),
        )
        return phases[bisect_right(phases, t % DURATION, key=lambda step: step[0]) - 1][1]
