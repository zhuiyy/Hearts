"""E03 reduction: comparable E01 risk statistics, sparse risk tables and behaviour counts."""

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np

from hearts.evaluation.display import format_card
from hearts.strategies.rubis_v1.memory import CARDS
from hearts.strategies.rubis_v1.e01_report import HISTOGRAM_SHAPE, metrics, outcome_bins
from hearts.strategies.rubis_v1.passing_risk import GENERAL_SHAPE, CLUB_SHAPE, HIGH_SPADE_SHAPE, _write_table, _risk
from hearts.strategies.rubis_v1.playing_risk import (
    DEFAULT_DIRECTORY, LEVELS, encode, key_count, remaining_features, _rollup,
)
from .collect import ENVIRONMENTS, ROOT

CARDS_LABEL = [format_card(c) for c in CARDS]
CARD_NUM = np.arange(52)
RISK_METRICS = ("p_win", "mean_hearts_given_win", "p_pig_given_win", "p_safe_given_win",
                "expected_hearts", "p_catch_pig", "expected_penalty")
PROB = {"p_win", "p_pig_given_win", "p_safe_given_win", "p_catch_pig"}
MIN_HEAT_N = 20
MIN_HEAT_WINS = 10


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def accumulate(target, keys, weights=None):
    index = np.ravel_multi_index(keys, target.shape)
    if weights is None:
        np.add.at(target.ravel(), index, 1)
    else:
        np.add.at(target.ravel(), index, weights)


def masks(values):
    return ((values[..., None] >> CARD_NUM.astype(np.uint64)) & 1).astype(bool)


def known_arrays(a):
    records = a["records"]
    n = len(records)
    cards = records["card"]
    seats = np.take_along_axis(records["X"], cards[..., None], axis=-1)[..., 0] - 1
    d = np.arange(n)[:, None]
    ownership = np.empty((n, 52), dtype=np.int8)
    order = np.empty_like(ownership)
    ownership[d, cards] = seats
    order[d, cards] = CARD_NUM
    role = a["is_v1"][d, seats]
    return records, cards, seats, ownership, order, role


class Reduction:
    def __init__(self):
        self.hist = np.zeros(HISTOGRAM_SHAPE, dtype=np.int64)
        self.general = np.zeros(GENERAL_SHAPE, dtype=np.int64)
        self.clubs = np.zeros(CLUB_SHAPE, dtype=np.int64)
        self.spades = np.zeros(HIGH_SPADE_SHAPE, dtype=np.int64)
        self.sparse = {metric: [] for metric in LEVELS}
        # [card, trick, position, lead suit, currently winning (incl. lead)]
        self.legal = np.zeros((52, 13, 4, 4, 2), dtype=np.int64)
        self.chosen = np.zeros_like(self.legal)
        self.seat_deals = 0
        self.raw_points = 0
        self.settled_points = 0
        self.moons = 0
        self.calibration = np.zeros((13, 3, 4), dtype=float)

    def add(self, a, info, selection, seat_selection):
        records, cards, seats, ownership, order, role = info
        n = len(cards)
        d = np.arange(n)[:, None]
        suit, rank = cards // 13, cards % 13
        outcome = outcome_bins(records)
        selected = records[selection]
        accumulate(self.hist, (selected["card"], selected["trick"]-1, selected["win_prior"],
                               selected["pig_prior"], outcome[selection]))
        self.seat_deals += int(seat_selection.sum())
        self.raw_points += int(a["raw_penalty"][seat_selection].sum())
        self.settled_points += int(a["score_delta"][seat_selection].sum())
        self.moons += int(sum(shooter >= 0 and seat_selection[i, shooter]
                              for i, shooter in enumerate(a["moon_shooter"])))

        hand = (ownership[:, None, :] == np.arange(4)[None, :, None]).reshape(n, 4, 4, 13)
        lengths = hand.sum(axis=-1)
        lower = np.cumsum(hand, axis=-1) - hand
        k = lengths[d, seats, suit]
        lo = lower[d, seats, suit, rank]
        accumulate(self.general, (cards[selection], k[selection], lo[selection], outcome[selection]))
        m = selection & (suit == 0)
        c2 = ownership[:, 0, None] == seats
        accumulate(self.clubs, (cards[m], k[m], lo[m], c2[m].astype(int), outcome[m]))
        m = selection & (cards >= 49)
        lows = hand[:, :, 3, :10].sum(axis=-1)[d, seats]
        queen = ownership[:, 49, None] == seats
        voids = (lengths[:, :, :3] == 0).sum(axis=-1)[d, seats]
        accumulate(self.spades, (cards[m]-49, k[m], lows[m], queen[m].astype(int), voids[m], outcome[m]))

        # Same exact feature encoder and future-card label as V1, but sparse counts.
        owners = np.where(order[:, None, :] > CARD_NUM[None, :, None], ownership[:, None, :], -1)
        owners = owners.reshape(-1, 52)
        rows, features, eligible_h, eligible_q = remaining_features(owners, seats.ravel())
        future_h = np.empty_like(ownership)
        future_q = np.empty_like(ownership)
        future_h[d, cards] = records["won"] * records["hearts"]
        future_q[d, cards] = records["won"] * records["pig"]
        h = future_h[rows//52, features["b"]]
        q = future_q[rows//52, features["b"]]
        valid = selection.ravel()[rows]
        for metric, eligible, label in (("hearts", eligible_h, h), ("pig", eligible_q, q)):
            m = eligible & valid
            keys = encode({k: v[m] for k, v in features.items()}, LEVELS[metric][-1])
            unique, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
            totals = np.bincount(inverse, weights=label[m], minlength=len(unique)).astype(np.int64)
            self.sparse[metric].append((unique, count, totals))

        # Chosen/eligible counts, not a normalized multi-action policy.
        legal = masks(a["legal"])
        for pos in range(4):
            steps = np.arange(pos, 52, 4)
            lead = cards[:, steps-pos] // 13
            if pos:
                previous = np.stack([cards[:, steps-pos+j] for j in range(pos)], axis=-1).astype(np.int16)
                high = np.max(np.where(previous//13 == lead[..., None], previous, -1), axis=-1)
                can_win = (CARD_NUM//13 == lead[..., None]) & (CARD_NUM > high[..., None])
            else:
                # A lead starts a new trick; condition on the candidate's own suit.
                can_win = np.ones((n, 13, 52), dtype=bool)
            deal_id, trick, c = np.nonzero(legal[:, steps] & selection[:, steps, None])
            lead_key = lead[deal_id, trick] if pos else c//13
            keys = (c, trick, np.full(len(c), pos), lead_key, can_win[deal_id, trick, c].astype(int))
            accumulate(self.legal, keys)
            chosen = cards[deal_id, steps[trick]] == c
            accumulate(self.chosen, tuple(x[chosen] for x in keys))

        # Assess V1's old random-model one-step predictions on realized selected actions.
        rr = a["trick_risks"][d, CARD_NUM, cards, seats]
        actual = np.stack((records["won"], records["won"]*records["hearts"],
                           records["won"]*records["pig"]), axis=-1)
        obs = selection & np.isfinite(rr[..., 0])
        for t in range(13):
            m = obs & (records["trick"] == t+1)
            if np.any(m):
                pred, truth = rr[m], actual[m]
                self.calibration[t, :, 0] += len(pred)
                self.calibration[t, :, 1] += pred.sum(axis=0)
                self.calibration[t, :, 2] += truth.sum(axis=0)
                self.calibration[t, :, 3] += ((pred-truth)**2).sum(axis=0)

    def finish(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        if self.hist.sum() != 13*self.seat_deals or self.general.sum() != self.hist.sum():
            raise ValueError("risk count totals inconsistent")
        if self.chosen.sum() != self.hist.sum() or np.any(self.chosen > self.legal):
            raise ValueError("choice counts inconsistent")
        if not np.array_equal(self.general.sum(axis=(1,2)), self.hist.sum(axis=(1,2,3))):
            raise ValueError("passing risk marginal mismatch")
        np.savez_compressed(folder/"conditional_histograms.npz", counts=self.hist)
        np.savez_compressed(folder/"passing_hand_risk.npz", general=self.general,
                            clubs=self.clubs, high_spades=self.spades, first_trick=self.hist[:,0].sum(axis=(1,2)))
        _write_table(folder/"passing_hand_risk.csv", self.general, self.clubs, self.spades)
        output, support = {}, {}
        for metric, parts in self.sparse.items():
            keys = np.concatenate([p[0] for p in parts])
            counts = np.concatenate([p[1] for p in parts])
            totals = np.concatenate([p[2] for p in parts])
            keys, inverse = np.unique(keys, return_inverse=True)
            counts = np.bincount(inverse, weights=counts).astype(np.int64)
            totals = np.bincount(inverse, weights=totals).astype(np.int64)
            support[metric] = {}
            for level in reversed(range(len(LEVELS[metric]))):
                name = f"{metric}_{level}"
                output[name+"_keys"], output[name+"_counts"], output[name+"_totals"] = keys, counts, totals
                support[metric][str(level)] = {"observed": len(keys), "observations": int(counts.sum()),
                    "n_ge_20": int((counts>=20).sum()), "n_ge_100": int((counts>=100).sum()),
                    "n_ge_1000": int((counts>=1000).sum())}
                if level:
                    keys, counts, totals = _rollup(keys, counts, totals,
                        key_count(LEVELS[metric][level][len(LEVELS[metric][level-1]):]))
        np.savez_compressed(folder/"playing_hand_risk.npz", **output)
        np.savez_compressed(folder/"action_choice_counts.npz", legal=self.legal, chosen=self.chosen)
        # Useful CSV at reduced dimensionality, plus raw detailed tensor above.
        choices = []
        legal, chosen = self.legal.sum(axis=(3,4)), self.chosen.sum(axis=(3,4))
        for c,t,p in np.argwhere(legal > 0):
            den, num = int(legal[c,t,p]), int(chosen[c,t,p])
            choices.append({"card":CARDS_LABEL[c],"trick":int(t+1),"position":int(p+1),
                            "legal":den,"chosen":num,"p_chosen_given_legal":num/den})
        csv_write(folder/"action_choice_counts.csv", choices)
        csv_write(folder/"card_estimates.csv", [{"card":CARDS_LABEL[c], **metrics(self.hist[c].sum(axis=(0,1,2)))}
                                                 for c in CARD_NUM])
        csv_write(folder/"card_trick_estimates.csv", [{"card":CARDS_LABEL[c],"trick":t+1,
                    **metrics(self.hist[c,t].sum(axis=(0,1)))} for c in CARD_NUM for t in range(13)])
        json_write(folder/"risk_table_support.json", support)
        calibration = []
        for t in range(13):
            for j, label in enumerate(("win","hearts","pig")):
                n,p,y,sq = self.calibration[t,j]
                if n:
                    calibration.append({"trick":t+1,"metric":label,"n":int(n),
                                        "pred_mean":p/n,"actual_mean":y/n,"mse":sq/n})
        csv_write(folder/"old_model_calibration.csv",calibration)
        summary = {"seat_deals":self.seat_deals,"plays":int(self.hist.sum()),
                   "mean_raw_penalty":self.raw_points/self.seat_deals,
                   "mean_settled_penalty":self.settled_points/self.seat_deals,
                   "moon_count":self.moons,"risk_support":support,
                   "calibration_count":int(self.calibration[:,0,0].sum())}
        json_write(folder/"summary.json", summary)
        return summary


class Exchange:
    def __init__(self):
        # direction, sender role (0 Random, 1 V1), receiver role, candidate card, own suit count
        shape = (3, 2, 2, 52, 14)
        self.available = np.zeros(shape, dtype=np.int64)
        self.received = np.zeros_like(self.available)
        self.held = np.zeros_like(self.available)
        self.sent = np.zeros_like(self.available)
        # retain correlations, with denominator: both cards initially outside receiver's hand
        self.pair_available = np.zeros((3,2,2,52,52), dtype=np.int64)
        self.pair_received = np.zeros_like(self.pair_available)
        self.triples = {}

    def add(self, a):
        pre, incoming, outgoing = (masks(a[key]) for key in ("pre_hand","incoming","outgoing"))
        for d in range(len(pre)):
            direction = int(a["direction"][d])
            if direction == 3:
                continue
            offset = (1,-1,2)[direction]
            roles = a["is_v1"][d]
            for receiver in range(4):
                sender = (receiver-offset)%4
                key = (direction, int(roles[sender]), int(roles[receiver]))
                hand = pre[d,receiver]
                counts = np.repeat(hand.reshape(4,13).sum(axis=1),13)
                avail = ~hand
                rec = incoming[d,receiver]
                accumulate(self.available[key], (CARD_NUM[avail],counts[avail]))
                accumulate(self.received[key], (CARD_NUM[rec],counts[rec]))
                self.pair_available[key] += np.outer(avail,avail)
                self.pair_received[key] += np.outer(rec,rec)
                triple = (*key, int(a["incoming"][d,receiver]))
                self.triples[triple] = self.triples.get(triple,0)+1
                hand = pre[d,sender]
                counts = np.repeat(hand.reshape(4,13).sum(axis=1),13)
                sent = outgoing[d,sender]
                accumulate(self.held[key], (CARD_NUM[hand],counts[hand]))
                accumulate(self.sent[key], (CARD_NUM[sent],counts[sent]))

    def finish(self, folder):
        if np.any(self.received > self.available) or np.any(self.sent > self.held):
            raise ValueError("invalid pass count")
        np.savez_compressed(folder/"exchange_counts.npz", available=self.available, received=self.received,
            held=self.held,sent=self.sent,pair_available=self.pair_available,pair_received=self.pair_received)
        rows = []
        a,r,h,s = (x.sum(axis=-1) for x in (self.available,self.received,self.held,self.sent))
        for d,sender,receiver,c in np.argwhere(a+h > 0):
            key = d,sender,receiver,c
            den,num,hd,sd = map(int,(a[key],r[key],h[key],s[key]))
            rows.append({"direction":("left","right","across")[d],"sender":("Random","V1")[sender],
                "receiver":("Random","V1")[receiver],"card":CARDS_LABEL[c],
                "available":den,"received":num,"p_receive_given_available":num/den if den else "",
                "held":hd,"sent":sd,"p_send_given_held":sd/hd if hd else "",
                "uniform_receive_reference":3/39,"uniform_send_reference":3/13})
        csv_write(folder/"exchange_card_estimates.csv", rows)
        pooled = []
        a,r,h,s = (x.sum(axis=(0,4)) for x in (self.available,self.received,self.held,self.sent))
        for sender,receiver,c in np.argwhere(a+h > 0):
            key = sender,receiver,c
            d,n,hd,sd = map(int,(a[key],r[key],h[key],s[key]))
            pooled.append({"sender":("Random","V1")[sender],"receiver":("Random","V1")[receiver],
                "card":CARDS_LABEL[c],"available":d,"received":n,"p_receive_given_available":n/d if d else "",
                "held":hd,"sent":sd,"p_send_given_held":sd/hd if hd else "",
                "uniform_receive_reference":3/39,"uniform_send_reference":3/13})
        csv_write(folder/"exchange_card_pooled.csv", pooled)
        csv_write(folder/"received_triples.csv", [{"direction":("left","right","across")[d],
            "sender":("Random","V1")[s],"receiver":("Random","V1")[r],
            "cards":" ".join(CARDS_LABEL[c] for c in CARD_NUM if bits & (1<<int(c))),"count":n}
            for (d,s,r,bits),n in sorted(self.triples.items())])


def values(hist):
    return metrics(hist)


def compare(current, baseline):
    rows = []
    a, b = current.sum(axis=(1,2,3)), baseline.sum(axis=(1,2,3))
    for c in CARD_NUM:
        now, old = values(a[c]), values(b[c])
        if not now["plays"]:
            continue
        row = {"card":CARDS_LABEL[c],"n":now["plays"],"wins":now["wins"],
               "baseline_n":old["plays"]}
        penalties = np.array([0]+[h+13*q for h in range(5) for q in range(2)])
        for metric in RISK_METRICS:
            v,u = now[metric],old[metric]
            row[metric+"_current"],row[metric+"_random"] = v,u
            row[metric+"_delta"] = None if v is None or u is None else v-u
        # Per-card one observation per deal; rough independent-deal uncertainty,
        # no multiple-comparison adjustment. Baseline E01 has separate seeds.
        variances = []
        for hist in (a[c],b[c]):
            n = hist.sum()
            mean = (hist*penalties).sum()/n
            variances.append(float((hist*(penalties-mean)**2).sum()/(n*max(n-1,1))))
        se = float(np.sqrt(sum(variances)))
        row["expected_penalty_delta_se"] = se
        delta = row["expected_penalty_delta"]
        row["expected_penalty_ci_low"] = delta-1.96*se
        row["expected_penalty_ci_high"] = delta+1.96*se
        rows.append(row)
    return rows


def compare_risk_tables(folder):
    """Compare matching reduction cells, never treating unsupported cells as zeros."""
    rows, summary = [], []
    with np.load(folder/"passing_hand_risk.npz") as new, np.load(DEFAULT_DIRECTORY/"passing_hand_risk.npz") as old:
        for group in ("general","clubs","high_spades","first_trick"):
            n,h,q = _risk(new[group])
            m,oh,oq = _risk(old[group])
            for metric,now,base in (("hearts",h,oh),("pig",q,oq)):
                valid = (n>=20)&(m>=1000)
                dif = now-base
                summary.append({"table":"passing","group":group,"metric":metric,
                    "new_cells_n20":int((n>=20).sum()),"new_cells_n1000":int((n>=1000).sum()),
                    "common_supported":int(valid.sum()),
                    "weighted_mae":float(np.average(abs(dif[valid]),weights=n[valid])) if np.any(valid) else None})
                for ix in np.argwhere(valid):
                    ix=tuple(ix)
                    rows.append({"group":group,"metric":metric,"key":",".join(map(str,ix)),
                        "n":int(n[ix]),"e01_n":int(m[ix]),"current":float(now[ix]),
                        "e01":float(base[ix]),"delta":float(dif[ix])})
    csv_write(folder/"passing_supported_deltas.csv",rows)
    rows=[]
    with np.load(folder/"playing_hand_risk.npz") as new, np.load(DEFAULT_DIRECTORY/"playing_hand_risk.npz") as old:
        for metric,levels in LEVELS.items():
            for i,names in enumerate(levels):
                prefix=f"{metric}_{i}_"
                k,n,t=(new[prefix+x] for x in ("keys","counts","totals"))
                ok,on,ot=(old[prefix+x] for x in ("keys","counts","totals"))
                loc=np.searchsorted(ok,k).clip(0,len(ok)-1)
                valid=(n>=20)&(ok[loc]==k)&(on[loc]>=1000)
                now=t[valid]/n[valid]
                base=ot[loc[valid]]/on[loc[valid]]
                dif=now-base
                summary.append({"table":"playing","group":str(i),"metric":metric,
                    "new_cells_n20":int((n>=20).sum()),"new_cells_n1000":int((n>=1000).sum()),
                    "common_supported":int(valid.sum()),
                    "weighted_mae":float(np.average(abs(dif),weights=n[valid])) if np.any(valid) else None})
                for key,nn,mm,v,b,delta in zip(k[valid],n[valid],on[loc[valid]],now,base,dif,strict=True):
                    rows.append({"level":i,"metric":metric,"key":int(key),"n":int(nn),"e01_n":int(mm),
                        "current":float(v),"e01":float(b),"delta":float(delta)})
    csv_write(folder/"playing_supported_deltas.csv",rows)
    json_write(folder/"risk_table_comparison.json",summary)


def heatmap(hist, base, metric, delta=False):
    x, y = hist.sum(axis=(2,3)), base.sum(axis=(2,3))
    limits = {"p_win":1,"mean_hearts_given_win":4,"p_pig_given_win":1,
              "p_safe_given_win":1,"expected_penalty":17,
              "expected_hearts":4,"p_catch_pig":1}
    # Fixed delta scales shared by all environments and card-trick heatmaps.
    diff_limits = {**limits,"p_win":0.5,"p_pig_given_win":0.5,
                   "p_safe_given_win":0.5,"mean_hearts_given_win":2,
                   "expected_penalty":4,"expected_hearts":2,"p_catch_pig":0.25}
    limit = (diff_limits if delta else limits)[metric]
    parts = ["<div class='scroll'><table class='heat'><thead><tr><th>Card</th>"+
             "".join(f"<th>{i}</th>" for i in range(1,14))+"</tr></thead><tbody>"]
    for c in CARD_NUM:
        parts.append(f"<tr><th>{CARDS_LABEL[c]}</th>")
        for t in range(13):
            a,b=values(x[c,t]),values(y[c,t])
            v,u=a[metric],b[metric]
            if (a["plays"]<MIN_HEAT_N or (delta and b["plays"]<MIN_HEAT_N)
                    or ("given_win" in metric and (a["wins"]<MIN_HEAT_WINS
                        or (delta and b["wins"]<MIN_HEAT_WINS))) or v is None or (delta and u is None)):
                label,style="—","background:#e5e7eb;color:#6b7280"
            else:
                z=v-u if delta else v
                alpha=min(abs(z)/limit,1)
                rgb=("185,28,28" if z>=0 else "29,78,216") if delta else "13,116,128"
                style=f"background:rgba({rgb},{0.06+0.90*alpha:.3f});color:{'white' if alpha>.60 else '#172a31'}"
                label=f"{z:+.1%}" if delta and metric in PROB else f"{z:.1%}" if metric in PROB else f"{z:+.2f}" if delta else f"{z:.2f}"
            tip=html.escape(f"Current N={a['plays']}, wins={a['wins']}; E01 N={b['plays']}, wins={b['wins']}; current={v}, E01={u}",quote=True)
            parts.append(f"<td style='{style}' title='{tip}'>{label}</td>")
        parts.append("</tr>")
    return "".join(parts)+"</tbody></table></div>"


def report(directory, baseline, results):
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E03 · Rubis V1 vs Random risk</title><style>
body{font:15px/1.65 system-ui,sans-serif;background:#f5f7f8;color:#182b35;margin:0}
main{max-width:1280px;margin:auto;padding:28px}h1,h2,h3{line-height:1.25}h1{color:#124550}
section{background:white;padding:22px;margin:20px 0;border:1px solid #dce4e8;border-radius:10px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border:1px solid #dfe5e8;padding:5px 8px;text-align:right} th{background:#edf2f3}
th:first-child,td:first-child{text-align:left}.heat{min-width:900px}.heat td{font-size:12px;text-align:center}
.scroll{overflow:auto}details{margin:14px 0}summary{cursor:pointer;font-weight:600}
.note{color:#536975}a{color:#126b7d}.red{color:#b91c1c}.blue{color:#1d4ed8}
</style><main><h1>E03 · Rubis V1 风险分布变化</h1>
<p>对照 E01 的 1,000,000 局纯 Random。三个环境分别保存，不混合估计。混合环境分别报告 V1 与 Random 的实际动作。</p>
<p class='note'>所有图均为观察到的策略条件下的描述性统计，并非任意合法动作的反事实价值。每个单元格至少 20 次出牌，条件赢墩指标至少 10 次赢墩；灰色表示支持不足。差值为当前环境减 E01，<b class='red'>红色上升</b>、<b class='blue'>蓝色下降</b>。相同指标使用统一色标，概率差以百分点表达。点击标题展开图表，悬停可见样本量。</p>"""]
    parts.append("<section><h2>环境概览</h2><p><a href='environment_comparison.csv'>各环境 V1 逐牌风险并排比较</a>（不混合估计）</p><table><tr><th>环境 / 角色</th><th>玩家局</th><th>平均原始罚分</th><th>平均结算分</th><th>射月次数</th></tr>")
    for key,_,summary,_ in results:
        parts.append(f"<tr><th>{key}</th><td>{summary['seat_deals']}</td><td>{summary['mean_raw_penalty']:.3f}</td><td>{summary['mean_settled_penalty']:.3f}</td><td>{summary['moon_count']}</td></tr>")
    parts.append("</table>")
    moon_path=directory/"e01_moon_baseline.json"
    if moon_path.exists():
        moon=json.loads(moon_path.read_text(encoding="utf-8"))
        parts.append(f"<p>E01 基准：{moon['moon_count']:,} / {moon['deals']:,} 局射月成功（{moon['rate']:.3%}）。不同角色射月次数见上表，所有射月均为现有策略自然产生，不代表主动射月尝试。</p>")
    parts.append("</section>")
    for key,hist,summary,rows in results:
        parts.append(f"<section><h2>{key}</h2><p>{summary['seat_deals']:,} 玩家局 · {summary['plays']:,} 出牌 · 平均原始罚分 {summary['mean_raw_penalty']:.3f} · 射月 {summary['moon_count']} 次</p>")
        parts.append(f"<p><a href='{key}/card_comparison.csv'>逐牌比较</a> · <a href='{key}/card_trick_estimates.csv'>逐牌逐墩统计</a> · <a href='{key}/risk_table_support.json'>风险表支持度</a> · <a href='{key}/action_choice_counts.csv'>行为概率</a></p>")
        parts.append("<h3>原始罚分风险变化最大的牌</h3><table><tr><th>Card</th><th>N</th><th>E01</th><th>E03</th><th>Δ</th><th>近似 95% 区间</th></tr>")
        for row in sorted(rows,key=lambda r:abs(r["expected_penalty_delta"]),reverse=True)[:12]:
            parts.append(f"<tr><th>{row['card']}</th><td>{row['n']}</td><td>{row['expected_penalty_random']:.3f}</td><td>{row['expected_penalty_current']:.3f}</td><td>{row['expected_penalty_delta']:+.3f}</td><td>[{row['expected_penalty_ci_low']:+.3f}, {row['expected_penalty_ci_high']:+.3f}]</td></tr>")
        parts.append("</table><p class='note'>区间为逐牌独立局近似正态区间，未作多重比较校正；混合环境仅对当前角色持牌的样本计算。</p>")
        for metric in RISK_METRICS:
            parts.append(f"<details{' open' if metric=='expected_penalty' and key=='4v1/v1' else ''}><summary>{metric}: 当前值与 E01 差值</summary><h3>当前</h3>{heatmap(hist,baseline,metric)}<h3>差值</h3>{heatmap(hist,baseline,metric,True)}</details>")
        parts.append("</section>")
    parts.append("<section><h2>换牌来牌与送牌统计</h2><p>来牌概率的分母为目标牌不在接收者原始手牌中的机会数；Random 理论边际为 3/39。送牌概率的分母为原始手牌持有该牌的次数，Random 为 3/13。不同方向和发送者/接收者类型分别记录，另提供合并方向的边际分布。</p><ul>")
    for env in ENVIRONMENTS:
        parts.append(f"<li>{env}: <a href='{env}/exchange_card_pooled.csv'>逐牌合并方向</a> · <a href='{env}/exchange_card_estimates.csv'>分方向</a> · <a href='{env}/received_triples.csv'>联合来牌三张组合</a></li>")
    parts.append("</ul></section>")
    parts.append("</main></html>")
    (directory/"report.html").write_text("".join(parts),encoding="utf-8")


def environment_comparison(directory,results):
    groups={key.split("/")[0]:{row["card"]:row for row in rows}
            for key,_,_,rows in results if key.endswith("/v1")}
    output=[]
    for card in CARDS_LABEL:
        if not all(card in group for group in groups.values()):
            continue
        row={"card":card}
        for metric in RISK_METRICS:
            baseline=groups["4v1"][card][metric+"_random"]
            row[metric+"_e01"]=baseline
            current=[]
            for env,group in groups.items():
                data=group[card]
                value=data[metric+"_current"]
                row[metric+"_"+env]=value
                row["n_"+env]=data["n"]
                current.append(value)
            row[metric+"_range"]=max(current)-min(current) if all(x is not None for x in current) else None
        output.append(row)
    csv_write(directory/"environment_comparison.csv",output)


def e01_moon_baseline(directory):
    root=DEFAULT_DIRECTORY.parent
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    total,moons=0,0
    for chunk in manifest["chunks"]:
        with np.load(root/chunk["path"],allow_pickle=False) as file:
            r=file["records"]
            n=chunk["deals"]
            seats=r["X"][np.arange(len(r)),r["card"]].reshape(n,52)-1
            points=((r["hearts"]+13*r["pig"])*r["won"]).reshape(n,52)
            raw=np.zeros((n,4),np.int16)
            np.add.at(raw,(np.arange(n)[:,None],seats),points)
            if not np.all(raw.sum(axis=1)==26):
                raise ValueError("E01 invalid raw penalty")
            moons+=int((raw.max(axis=1)==26).sum())
            total+=n
    if total!=manifest["deals"]:
        raise ValueError("E01 baseline deal count mismatch")
    json_write(directory/"e01_moon_baseline.json",{"deals":total,"moon_count":moons,"rate":moons/total})


def analyze(root, deals, scan_e01_moons=False):
    config = json.loads((root/"config.json").read_text(encoding="utf-8"))
    size = config["chunk_size"]
    if deals < size or deals % size:
        raise ValueError("analysis size must align with data chunks")
    with np.load(DEFAULT_DIRECTORY/"conditional_histograms.npz", allow_pickle=False) as file:
        baseline = file["counts"]
    directory = root/f"analysis_{deals:09d}"
    directory.mkdir(exist_ok=True)
    results, summaries = [], {}
    keys = ("records","legal","pre_hand","incoming","outgoing","is_v1","direction",
            "raw_penalty","score_delta","moon_shooter","trick_risks")
    for env in ENVIRONMENTS:
        exchange=Exchange()
        reductions = {role:Reduction() for role in (("v1",) if env=="4v1" else ("v1","random","all"))}
        for start in range(1,deals+1,size):
            path=root/env/"data"/f"{start:09d}-{start+size-1:09d}.npz"
            with np.load(path,allow_pickle=False) as file:
                a={key:file[key] for key in keys}
            info=known_arrays(a)
            role=info[-1]
            for name,reduction in reductions.items():
                if name=="v1":
                    selection,seat_selection=role,a["is_v1"]
                elif name=="random":
                    selection,seat_selection=~role,~a["is_v1"]
                else:
                    selection,seat_selection=np.ones_like(role),np.ones_like(a["is_v1"])
                reduction.add(a,info,selection,seat_selection)
            exchange.add(a)
        envdir=directory/env
        envdir.mkdir(exist_ok=True)
        exchange.finish(envdir)
        for role,reduction in reductions.items():
            key=f"{env}/{role}"
            folder=directory/key
            summary=reduction.finish(folder)
            compare_risk_tables(folder)
            comparison=compare(reduction.hist,baseline)
            csv_write(folder/"card_comparison.csv",comparison)
            summaries[key]=summary
            # All-seat mixtures serve as check and aggregate comparison, but omit redundant heatmaps.
            if role!="all":
                results.append((key,reduction.hist,summary,comparison))
        print(f"Analyzed {env}: {deals} deals",flush=True)
    json_write(directory/"summary.json",summaries)
    environment_comparison(directory,results)
    if scan_e01_moons:
        e01_moon_baseline(directory)
    report(directory,baseline,results)
    print(f"Report: {directory / 'report.html'}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--deals",type=int,required=True)
    parser.add_argument("--e01-moon-baseline",action="store_true",help="scan E01 raw records for baseline moon rate")
    args=parser.parse_args()
    analyze(args.output,args.deals,args.e01_moon_baseline)


if __name__=="__main__":
    main()
