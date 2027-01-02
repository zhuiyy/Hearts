# Mad Rubis

网页选择 **Mad Rubis**，命令行和 Python 工厂使用 `mad_rubis`。Mad 在[封版 Rubis V1.6](../rubis_v1_6/README.md) 上加入独立的动作扰动。这样可固定正常决策的规则，只改变随机行动的频率。

## 每次如何决定

默认扰动概率 $\theta=2/13$。每次需要换牌或出牌时，独立抽取 $u\sim U[0,1)$。若 $u<\theta$，在合法动作中均匀抽一个，否则直接调用 V1.6。扰动和 V1.6 的推演各用一条随机流。

| 时机 | 正常动作 | 随机动作 |
| --- | --- | --- |
| 换牌 | 按 V1.6 比较换牌方案 | 标准规则下，从 286 组三张组合中等概率选一组 |
| 出牌 | 按 V1.6 评分，包含破月奖励 A 和大红桃保护 B2 | 从当前合法牌中等概率选一张，跳过评分和保牌 |
| 不换牌或射月结算 | 不换牌时跳过，射月时选择自己减分 | 不抽签 |

A 在一家对手独占分牌且已收 ♠Q 时，奖励本墩让任何另一家接红桃。B2 在缺门垫牌时独立判断，见 ♠Q 前只保护 ♥A 或 ♥K 中的一张，见 ♠Q 起保护最大红桃。具体放行条件见 [V1.6 设计](../rubis_v1_6/Design.md)。

随机换牌后，下一次正常决策依据实际收到和送出的牌更新记忆。随机出牌也更新记忆，并清空 `last_scores`。强制出牌同样可能留下空评分，不能据此断定进入了随机分支。

## 扰动频率

每副 13 次出牌，平均有 $13\theta=2$ 次进入随机分支。给定 V1.6 在当前局面原本会选的动作，若有 $k$ 个合法动作，则实际改选的概率是 $\theta(1-1/k)$。例如有三张合法牌时，改选概率为 $4/39$。只有一张合法牌时，两条分支都会打出它。

## 使用与复现

```python
from hearts.strategies import strategy_factory

create = strategy_factory("mad_rubis")
mad = create(seed=42)
baseline = create(seed=42, theta=0)
random_actions = create(seed=42, theta=1)
```

同种子和同输入下，$\theta=0$ 与封版 V1.6 一致。$\theta=1$ 时换牌、出牌全部随机，射月结算仍由 V1.6 处理。[Random](../random/Design.md) 在结算时也会随机选择。

| 入口 | 未触发扰动时的行为 |
| --- | --- |
| 工厂、网页、命令行 | 封版 V1.6，A + B2 |
| [E06 的 M](../../evaluation/experiments/E06.md)（历史） | 第二轮 V1.6，只奖励自己接红桃，关闭 B2 |
| [E04 的 Mad](../../evaluation/experiments/e04/legacy/mad_rubis_v1/Design.md) | 原始 V1，仅由历史模块提供 |

[实现](API.py) · [回归测试](../../../tests/test_rubis_variants.py) · [版本决策](../../../Research/Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-mad-升级) · [命令行示例](../../../docs/Usage.zh-CN.md#策略对照)
