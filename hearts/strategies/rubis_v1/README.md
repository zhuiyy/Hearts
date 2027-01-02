# Rubis V1

Rubis V1 用公开出牌和本座的换牌记录推断可能的牌位。换牌时它比较 286 个组合，出牌时则权衡这一墩可能拿到的罚分与留下的牌有多危险。它是后续策略的基线，也是 V1.5 和 V1.6 推演本墩后手时使用的对手模型。

## 使用

在仓库根目录运行。每个座位单独创建策略实例。

```bash
python -m pip install -e ".[play]"
python -m hearts.evaluation --mode fixed_deals --count 4 --seed 42 --strategies rubis_v1 random random random
```

```python
from hearts.strategies import strategy_factory

bot = strategy_factory("rubis_v1")(seed=42)
```

默认换牌采样 128 组来牌，每组分配 64 次，出牌采样 256 组牌位。调用方可传入 `incoming_samples`、`allocations_per_incoming` 和 `samples`。引擎通过 [API.py](API.py) 的三个决策方法请求换牌、出牌和射月结算。完整的[对局示例](../../../docs/Usage.zh-CN.md#python-接口)可直接替换其中的策略 ID。

## 阅读顺序

| 想了解什么 | 从哪里开始 |
| --- | --- |
| 一手牌的评分如何算出来 | [实局与公式](V1.md#一手牌怎么算) |
| 换牌和出牌怎么实现 | [换牌](passing.py) · [记牌](memory.py) · [条件采样](sampling.py) · [出牌](playing.py) |
| 风险表从哪里来 | [E01 和 E02](Experiments.md) · [一张 ♥4 的查表示例](../../../Research/Questions/rubis-v1-e01-lookup.md) |
| 为什么选这些规则 | [设计演变](Design.md) · [与 Win7 的对照](../../../Research/Questions/win7-vs-rubis-v1.md) |

[换牌表](results/e01_seed42/summary_001000000/passing_hand_risk.npz)和[出牌表](results/e01_seed42/summary_001000000/playing_hand_risk.npz)随仓库提供。保留这两个文件和默认路径，后续版本会核对它们的摘要。试验新表时另建目录，通过 `--risk-directory` 指定。
