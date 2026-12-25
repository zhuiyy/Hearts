"""Draw the V1.5 card-risk maps from the E01 and frozen V1 self-play counts."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..rubis_v1.e01_report import metrics
from ..rubis_v1.playing_risk import DEFAULT_DIRECTORY as V1
from .API import DEFAULT_DIRECTORY as V15

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
RANKS = "2 3 4 5 6 7 8 9 10 J Q K A".split()
FIELDS = ("plays", "wins", "expected_penalty", "p_win", "mean_hearts_given_win",
          "p_pig_given_win", "p_safe_given_win", "p_catch_pig")
INK = "#102f51"


def check(cube, table, n):
    if cube.shape != (52, 13, 11) or (cube < 0).any():
        raise ValueError("unexpected card/trick counts")
    with np.load(table / "passing_hand_risk.npz") as data:
        frozen = data["general"].sum(axis=(1, 2))
    np.testing.assert_array_equal(cube.sum(axis=1), frozen)
    np.testing.assert_array_equal(cube.sum(axis=(1, 2)), n)
    np.testing.assert_array_equal(cube.sum(axis=(0, 2)), 4*n)
    np.testing.assert_array_equal(cube[:, :, 1:].sum(axis=(0, 2)), n)
    if metrics(cube.sum(axis=(0, 1)))["expected_penalty"] != 0.5:
        raise ValueError("expected 26 penalty points per deck")


def load_counts(refresh=False):
    cache = ASSETS / "card_trick_counts.npz"
    if refresh or not cache.exists():
        cubes = []
        for folder in (V1, HERE / "results/seed42/summary_000010000"):
            with np.load(folder / "conditional_histograms.npz") as data:
                cubes.append(data["counts"].sum(axis=(2, 3)))
    else:
        with np.load(cache) as data:
            cubes = [data["v1"], data["v15"]]
    for cube, table, n in zip(cubes, (V1, V15), (1_000_000, 10_000), strict=True):
        check(cube, table, n)
    if refresh or not cache.exists():
        np.savez_compressed(cache, v1=cubes[0], v15=cubes[1])
    return cubes


def per_card(cube):
    return np.array([metrics(row)["expected_penalty"] for row in cube.sum(axis=1)]).reshape(4, 13)


def color(value, limit):
    light = (235, 246, 255) if value >= 0 else (255, 247, 233)
    dark = (5, 60, 139) if value >= 0 else (168, 59, 6)
    t = min(1, abs(value) / limit) ** .5
    return tuple(round(a + t*(b-a)) for a, b in zip(light, dark))


@lru_cache(None)
def font(size, family):
    return ImageFont.truetype({"cn": "msyh.ttc", "title": "msyhbd.ttc", "num": "arialbd.ttf",
                               "suit": "seguisym.ttf"}[family], size * 2)


def draw(values, path, delta=False):
    width, height = 1460, 642
    im = Image.new("RGB", (2*width, 2*height), "white")
    d = ImageDraw.Draw(im)

    def label(x, y, text, size, family="cn", fill=INK, center=False):
        d.text((2*x, 2*y), text, font=font(size, family), anchor="mm" if center else "lm", fill=fill)

    def box(x, y, w, h, fill, radius=0):
        d.rounded_rectangle((2*x, 2*y, 2*(x+w), 2*(y+h)), radius*2, fill)

    limit = 4 if delta else 3.2
    if abs(values).max() > limit:
        raise ValueError("revise the color scale")
    box(44, 32, 6, 68, "#1667b2", 3)
    label(69, 44, "RUBIS    /    V1.5      •      CARD RISK     " + ("02" if delta else "01"),
          16, "num", "#1667b2")
    label(67, 82, "单牌风险变化   V1.5 − V1" if delta else "单牌风险   每次打出时的平均罚分", 32, "title")
    label(46, 138, "冻结 V1 自博弈 10,000 副  −  Random 自博弈 1,000,000 副" if delta else
          "冻结 V1 自博弈 10,000 副     /     合并所有墩次与座位", 19)
    label(1010, 48, "风险降低                         风险升高" if delta else
          "浅蓝到深蓝     /     风险升高", 17, "title")
    for i in range(400):
        x = i / 399 * (2 if delta else 1) - int(delta)
        box(1010+i, 75, 1, 13, color(x*abs(x)*limit, limit))
    for i in range(5):
        x = i / 4 * (2 if delta else 1) - int(delta)
        label(1010+i*100, 111, f"{x*abs(x)*limit:+g}" if delta and x else f"{x*x*limit:g}",
              16, "num", center=True)
    for col, rank in enumerate(RANKS):
        label(164+col*100, 195, rank, 22, "num", center=True)
    for row, suit in enumerate("♣♦♥♠"):
        y = 220 + 78*row
        label(75, y+35, suit, 42, "suit", "#be3746" if row in (1, 2) else INK, True)
        for col, value in enumerate(values[row]):
            x = 117 + col*100
            box(x, y, 94, 71, color(value, limit), 6)
            txt = f"{value:+.3f}" if delta and round(value, 3) else f"{value:.3f}"
            label(x+47, y+36, txt, 22, "num", "white" if abs(value)/limit > .35 else INK, True)
    box(46, 551, 1366, 1, "#d4e0ef")
    label(46, 585, "本墩未赢记 0 分，赢墩时每张红桃计 1 分，黑桃 Q 计 13 分。射月前统计。", 18)
    label(46, 615, "两批出牌策略不同，差值反映各自出牌时机与牌局分布的变化。" if delta else
          "每格按实际出牌次数加权。数值描述历史平均，不代表当前手牌下的动作价值。", 16, fill="#486481")
    label(1190, 600, "色阶按平方根映射", 16, fill="#486481")
    im.resize((width, height), Image.Resampling.LANCZOS).save(path)


def draw_tricks(rows, path):
    """Static companion to the interactive table, with the same card order as E01."""
    width, height = 1390, 2120
    im = Image.new("RGB", (2*width, 2*height), "white")
    d = ImageDraw.Draw(im)

    def label(x, y, txt, size=16, family="num", fill=INK, anchor="mm"):
        d.text((x*2, y*2), txt, font=font(size, family), fill=fill, anchor=anchor)

    label(40, 47, "Rubis V1.5     /     各墩的单牌平均原始罚分", 29, "title", anchor="lm")
    label(40, 92, "冻结 V1 自博弈 10,000 副。灰格没有出牌记录，数字后带 · 表示不足 30 次。", 18, "cn", anchor="lm")
    for i in range(324):
        x = 1010+i
        d.rectangle((2*x, 80, 2*x+2, 102), fill=color(12*(i/323)**2, 12))
    for i in range(5):
        label(1010+i*81, 72, f"{12*(i/4)**2:g}")
    for group, suit in enumerate("♣♦♥♠"):
        top = 144 + 482*group
        label(70, top, suit, 27, "suit", "#be3746" if group in (1, 2) else INK)
        for j in range(14):
            label(148+89*j, top, f"第 {j} 墩" if j else "总计", 16, "title")
        for i, rank in enumerate(RANKS):
            y = top+36+i*34
            label(70, y, rank, 18)
            for j, (n, _, value, *_) in enumerate(rows[group*13+i]):
                x = 148+89*j
                bg = color(value, 12) if n else "#e2e6ec"
                d.rounded_rectangle((2*x-86, 2*y-31, 2*x+86, 2*y+31), 5, bg)
                txt = f"{value:.3f}" + ("·" if n < 30 else "") if n else "—"
                label(x, y, txt, 16, "num", "white" if n and value > 4 else INK)
    label(40, 2083, "总计按实际出牌次数合并。赢墩时计入全部分牌，未赢记零。颜色按平方根映射，深蓝表示高风险。", 17,
          "cn", anchor="lm")
    im.resize((width, height), Image.Resampling.LANCZOS).save(path)


def generate(refresh=False):
    ASSETS.mkdir(exist_ok=True)
    old, new = load_counts(refresh)
    draw(per_card(new), ASSETS / "risk.png")
    draw(per_card(new)-per_card(old), ASSETS / "risk_change.png", True)
    series = []
    for cube in (old, new):
        rows = []
        for card in cube:
            # First column is pooled, never an unweighted mean of trick means.
            reports = [metrics(row) for row in (card.sum(axis=0), *card)]
            rows.append([[m[field] for field in FIELDS] for m in reports])
        series.append(rows)
    draw_tricks(series[1], ASSETS / "risk_by_trick.png")
    template = (HERE / "risk_template.html").read_text(encoding="utf-8")
    data = json.dumps(series, separators=(",", ":"), allow_nan=False)
    (ASSETS / "risk.html").write_text(template.replace("/*COUNTS*/", data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="re-read the full training histograms")
    generate(parser.parse_args().refresh)
