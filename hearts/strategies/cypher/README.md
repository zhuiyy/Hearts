# Cypher

`cypher` 在 [Rubis V1.6](../rubis_v1_6/README.md) 的基础上优先把红桃送给对手。换牌和射月结算沿用 V1.6。网页显示 Cypher，命令行和 Python 工厂使用 `cypher`。

## 使用

安装项目的 `play` 依赖后，运行 `python -m hearts.web`，在[本地牌桌](../../web/README.md)任选一个电脑座位选择 Cypher。命令行可以用同一副牌轮换四次座位，查看各策略的平均分和排名。

```powershell
python -m hearts.evaluation --mode fixed_deals --count 4 --seed 42 --strategies cypher rubis_v1_6 win7 random
```

四次轮座共用一副牌。Python 调用时每个座位各建一个实例。

```python
from hearts.strategies import strategy_factory

bot = strategy_factory("cypher")(seed=42)
```

## 出牌顺序

1. 先看引擎给出的合法牌。没有红桃可出或只能出红桃时，直接沿用 V1.6。
2. 当 ♠Q 和红桃都合法时，先看 V1.6 在全部合法牌中会选什么。只有它选中 ♠Q 且能确定本墩由对手拿走，才优先出 ♠Q。缺门垫猪必然安全。领猪则必须证明至少一家被迫跟出 ♠K 或 ♠A。
3. 本墩已经有人出牌时，在合法红桃中按 V1.6 选大小。
4. 自己领牌时，若至少一家必定要盖过手中最小的红桃，就领这张红桃。否则由 V1.6 在非红桃中选择。

例如自己缺梅花，桌上是 ♣A、♣K、♣4。若 V1.6 首选 ♥A，`cypher` 不会因为 ♠Q 也能安全垫掉就改出 ♠Q。持猪时 V1.6 按单张风险排序，筛选时复用同一批评分，避免二次抽样改变选择。

领牌只用本座手牌、自己可见的换牌记录和公开出牌历史。对手要避开大牌，只能跟更小的同花色牌，或在缺门时垫牌。[实现](API.py)逐一检查三家的选择能否在同一种余牌分配中同时成立。只要有一个反例，就无法保证送分。详见[判定依据和反例](../../../Research/Ideas/cypher.md)及[局面测试](../../../tests/test_cypher.py)。
