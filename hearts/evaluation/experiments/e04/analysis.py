"""Solve and simulate the empirical four-player strategy game from E04."""

import argparse
import csv
import json
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import root

from .collect import ROOT, chunk_path, profiles, relative_payoff, validate


@dataclass
class EmpiricalGame:
    pool: tuple[str, ...]
    tensor_samples: np.ndarray

    @property
    def tensor(self):
        return self.tensor_samples.mean(axis=-1)

    def values(self, p, tensor=None):
        if tensor is None:
            tensor = self.tensor
        return np.einsum("ijkl,j,k,l->i", tensor, p, p, p)

    def gap(self, p, tensor=None):
        values = self.values(p, tensor)
        return float(values.max() - p @ values)

    def sampled_values(self, p, rng, samples):
        size = len(self.pool)
        # The focal player is fixed. Draw three independent opponents and a
        # recorded deal for each focal strategy, even if its current mass is 0.
        opponents = rng.choice(size, (size, 3, samples), p=p)
        deals = rng.integers(self.tensor_samples.shape[-1], size=(size, samples))
        outcomes = self.tensor_samples[np.arange(size)[:, None], opponents[:, 0],
                                       opponents[:, 1], opponents[:, 2], deals]
        return outcomes.mean(axis=1)


def read_game(output, deals):
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    pool = tuple(config["pool"])
    chunk_size = config["chunk_size"]
    if deals <= 0 or deals % chunk_size:
        raise ValueError("analysis deals must be a positive multiple of the recorded chunk-size")
    size = len(pool)
    samples = np.empty((size, size, size, size, deals))
    profile_values = {}
    rows = []
    for profile in profiles(size):
        parts = []
        for start in range(1, deals + 1, chunk_size):
            path = chunk_path(output, profile, start)
            with np.load(path) as arrays:
                validate(arrays, profile, start, chunk_size)
                parts.append({key: arrays[key] for key in ("strategies", "scores", "moon_shooters")})
        seats = np.concatenate([part["strategies"] for part in parts])
        scores = np.concatenate([part["scores"] for part in parts])
        shooters = np.concatenate([part["moon_shooters"] for part in parts])
        payoffs = relative_payoff(scores)
        row = {"profile": "+".join(pool[index] for index in profile), "deals": deals,
               "moon_deals": int(np.count_nonzero(shooters >= 0))}
        per_strategy = {}
        for index, name in enumerate(pool):
            count = profile.count(index)
            row[f"count_{name}"] = count
            if count:
                mask = seats == index
                values = (payoffs * mask).sum(axis=1) / count
                per_strategy[index] = values
                row[f"payoff_{name}"] = float(values.mean())
                row[f"se_{name}"] = float(values.std(ddof=1) / np.sqrt(deals)) if deals > 1 else ""
                row[f"score_{name}"] = float((scores * mask).sum() / (count * deals))
                row[f"moons_{name}"] = int(sum(shooter >= 0 and seats[d, shooter] == index
                                               for d, shooter in enumerate(shooters)))
            else:
                for prefix in ("payoff", "se", "score", "moons"):
                    row[f"{prefix}_{name}"] = ""
        profile_values[profile] = per_strategy
        rows.append(row)
    # A focal strategy sees three ordered draws from the population. Each draw
    # maps to the payoff for that focal strategy in the corresponding profile.
    for ordered in product(range(size), repeat=4):
        samples[ordered] = profile_values[tuple(sorted(ordered))][ordered[0]]
    game = EmpiricalGame(pool, samples)
    return game, rows


def solve_symmetric(game, starts=12, seed=42, tolerance=1e-7):
    """Numerical support enumeration with multiple starts; candidates are verified."""
    size = len(game.pool)
    rng = np.random.default_rng(seed)
    tensor = game.tensor
    equilibria = []
    for count in range(1, size + 1):
        for support in combinations(range(size), count):
            support = np.array(support)

            def expand(free):
                p = np.zeros(size)
                p[support[:-1]] = free
                p[support[-1]] = 1.0 - free.sum()
                return p

            def equations(free):
                values = game.values(expand(free), tensor)[support]
                return values[:-1] - values[-1]

            initial = [np.full(count, 1.0 / count)]
            if count > 1:
                initial.extend(rng.dirichlet(np.ones(count), size=starts - 1))
            for guess in initial:
                if count == 1:
                    p = expand(np.empty(0))
                else:
                    solution = root(equations, guess[:-1], method="hybr")
                    p = expand(solution.x)
                if not np.all(np.isfinite(p)) or np.any(p[support] <= tolerance):
                    continue
                if count > 1 and np.max(np.abs(equations(p[support[:-1]]))) > tolerance:
                    continue
                if game.gap(p, tensor) > tolerance:
                    continue
                if not any(np.max(np.abs(p - other)) < 1e-5 for other in equilibria):
                    equilibria.append(p)
    return equilibria


def evolve(game, initial, steps, rate, seed, samples=0, population=0, mutation=0.0):
    rng = np.random.default_rng(seed)
    tensor = game.tensor
    p = np.array(initial, dtype=float)
    size = len(p)
    trajectory = []
    for step in range(steps + 1):
        values = game.values(p, tensor)
        trajectory.append((step, p.copy(), float(values.max() - p @ values)))
        if step == steps:
            break
        estimates = game.sampled_values(p, rng, samples) if samples else values
        # The shift leaves the normalized weights unchanged and controls overflow.
        selected = p * np.exp(rate * (estimates - estimates.max()))
        p = selected / selected.sum()
        p = (1.0 - mutation) * p + mutation / size
        if population:
            p = rng.multinomial(population, p) / population
    return trajectory


def bootstrap_gap(game, p, repetitions, seed):
    rng = np.random.default_rng(seed)
    count = game.tensor_samples.shape[-1]
    gaps = []
    for _ in range(repetitions):
        indexes = rng.integers(count, size=count)
        tensor = game.tensor_samples[..., indexes].mean(axis=-1)
        gaps.append(game.gap(p, tensor))
    return [float(value) for value in np.quantile(gaps, (0.025, 0.5, 0.975))]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def initial_distributions(pool, seed):
    size = len(pool)
    initial = {"uniform": np.full(size, 1.0 / size)}
    for index, name in enumerate(pool):
        p = np.full(size, 0.3 / max(size - 1, 1))
        p[index] = 0.7
        initial[f"favor_{name}"] = p / p.sum()
    rng = np.random.default_rng(seed)
    initial["dirichlet"] = rng.dirichlet(np.ones(size))
    return initial


def analyze(output, deals, steps, rate, samples, population, seed):
    game, profiles_rows = read_game(output, deals)
    folder = output / f"analysis_{deals:06d}"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "payoff_table.csv", profiles_rows)
    np.savez_compressed(folder / "payoff_tensor.npz", pool=np.array(game.pool),
                        mean=game.tensor, samples=game.tensor_samples)
    candidates = solve_symmetric(game, seed=seed)
    equilibria = []
    for p in candidates:
        equilibria.append({
            "distribution": dict(zip(game.pool, map(float, p), strict=True)),
            "support": [name for name, weight in zip(game.pool, p, strict=True) if weight > 1e-7],
            "expected_payoffs": dict(zip(game.pool, map(float, game.values(p)), strict=True)),
            "deviation_gap": game.gap(p),
            "paired_deal_bootstrap_gap_quantiles": bootstrap_gap(game, p, 200, seed),
        })
    modes = {
        "deterministic": (0, 0, 0.0),
        "sampled": (samples, 0, 0.0),
        "drift": (samples, population, 0.0),
        "drift_mutation": (samples, population, 0.01),
    }
    trajectories = []
    summaries = []
    initial = initial_distributions(game.pool, seed)
    for mode, (sample_count, population_size, mutation) in modes.items():
        for index, (name, p) in enumerate(initial.items()):
            trajectory = evolve(game, p, steps, rate, seed + index, sample_count, population_size, mutation)
            for step, weights, gap in trajectory:
                trajectories.append({"mode": mode, "initial": name, "step": step, "deviation_gap": gap,
                                     **dict(zip(game.pool, map(float, weights), strict=True))})
            _, last, gap = trajectory[-1]
            tail = np.array([weights for _, weights, _ in trajectory[-min(51, len(trajectory)):]])
            summaries.append({
                "mode": mode, "initial": name, "deviation_gap": gap,
                "tail_mean_gap": float(np.mean([row[2] for row in trajectory[-min(51, len(trajectory)):]])),
                "tail_max_l1_from_mean": float(np.abs(tail - tail.mean(axis=0)).sum(axis=1).max()),
                **dict(zip(game.pool, map(float, last), strict=True)),
            })
    write_csv(folder / "trajectories.csv", trajectories)
    write_csv(folder / "trajectory_summary.csv", summaries)
    result = {
        "pool": list(game.pool), "deals_per_profile": deals, "profiles": len(profiles_rows),
        "steps": steps, "rate": rate, "samples_per_strategy": samples,
        "population": population, "analysis_seed": seed, "equilibria": equilibria,
        "uniform_expected_payoffs": dict(zip(
            game.pool, map(float, game.values(initial["uniform"])), strict=True)),
    }
    (folder / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report(folder, result, trajectories, summaries)
    return result


COLORS = ("#526d82", "#a61c3c", "#d39900", "#6946b7", "#32806a", "#d15f28")


def chart(rows, pool):
    width, height = 760, 275
    left, right, top, bottom = 52, 18, 16, 35
    step_max = max(rows[-1]["step"], 1)
    x = lambda step: left + (width - left - right) * step / step_max
    y = lambda value: top + (height - top - bottom) * (1.0 - value)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Strategy probabilities over time">']
    for tick in np.linspace(0, 1, 5):
        position = y(tick)
        parts.append(f'<path d="M{left} {position} H{width-right}" stroke="#d7dce0" fill="none"/>'
                     f'<text x="{left-7}" y="{position+4}" text-anchor="end">{tick:.0%}</text>')
    for tick in np.linspace(0, step_max, 5):
        parts.append(f'<text x="{x(tick)}" y="{height-10}" text-anchor="middle">{tick:.0f}</text>')
    for name, color in zip(pool, COLORS[:len(pool)], strict=True):
        points = " ".join(f'{x(row["step"]):.2f},{y(row[name]):.2f}' for row in rows)
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
    parts.append("</svg>")
    return "".join(parts)


def report(folder, result, trajectories, summaries):
    pool = result["pool"]
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E04 · 策略池演化</title>'
            '<style>body{font:15px system-ui;margin:32px auto;max-width:1000px;color:#202b33;padding:0 24px}'
            'h1,h2{font-weight:600}table{border-collapse:collapse;width:100%;font-size:13px}'
            'td,th{text-align:right;border-bottom:1px solid #dce1e5;padding:8px}td:first-child,th:first-child{text-align:left}'
            'svg{width:100%;max-width:760px;display:block;margin:12px 0;font-size:12px}'
            'a{color:#075b9a}.legend{display:flex;gap:14px;flex-wrap:wrap}.key{font-weight:600}</style>'
            '<h1>E04 · 策略池演化</h1>']
    html.append(f'<p>{result["profiles"]} 种组合，每种 {result["deals_per_profile"]} Deal。'
                '收益为相对结算分差，正值表示领先。</p>')
    html.append('<p><a href="payoff_table.csv">完整四人收益表</a> · '
                '<a href="trajectories.csv">演化轨迹数据</a> · '
                '<a href="trajectory_summary.csv">轨迹汇总</a> · '
                '<a href="summary.json">均衡与参数</a></p>')
    html.append('<h2>候选对称 Nash Equilibrium</h2><table><tr><th>候选</th>'
                + "".join(f"<th>{name}</th>" for name in pool) + "<th>偏离收益</th></tr>")
    for index, equilibrium in enumerate(result["equilibria"], 1):
        html.append(f'<tr><td>{index}</td>'
                    + "".join(f'<td>{equilibrium["distribution"][name]:.2%}</td>' for name in pool)
                    + f'<td>{equilibrium["deviation_gap"]:.3g}</td></tr>')
    html.append('</table><p>数值求根得到的候选均通过完整策略池偏离检验。'
                '有限样本收益估计存在不确定性，bootstrap 偏离收益区间见 summary.json。</p>')
    html.append('<h2>均匀初值的演化轨迹</h2><div class="legend">'
                + "".join(f'<span class="key" style="color:{color}">{name}</span>'
                          for name, color in zip(pool, COLORS[:len(pool)], strict=True)) + '</div>')
    for mode in ("deterministic", "sampled", "drift", "drift_mutation"):
        rows = [row for row in trajectories if row["mode"] == mode and row["initial"] == "uniform"]
        html.extend((f"<h3>{mode}</h3>", chart(rows, pool)))
    html.append('<h2>所有初值的最终分布</h2><table><tr><th>模型 / 初值</th>'
                + "".join(f"<th>{name}</th>" for name in pool) + "<th>偏离收益</th><th>末段波动</th></tr>")
    for row in summaries:
        html.append(f'<tr><td>{row["mode"]} / {row["initial"]}</td>'
                    + "".join(f'<td>{row[name]:.1%}</td>' for name in pool)
                    + f'<td>{row["deviation_gap"]:.2f}</td><td>{row["tail_max_l1_from_mean"]:.3f}</td></tr>')
    html.append('</table></html>')
    (folder / "report.html").write_text("".join(html), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--deals", type=int, default=24)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--population", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps <= 0 or args.rate <= 0 or args.samples <= 0 or args.population <= 0:
        parser.error("steps, rate, samples and population must be positive")
    result = analyze(args.output, args.deals, args.steps, args.rate,
                     args.samples, args.population, args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
