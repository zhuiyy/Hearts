# Hearts 研究记录

从这里查找一个问题是怎样提出的、做过哪些实验，以及哪些证据改变了判断。查阅第一版平台设计可直接打开 [Hearts 设计记录](Ideas/Design.md) 和[架构图](Ideas/Infrastructure.svg)。

## 按主题查找

| 类别 | 适合记录的内容 | 相关记录 |
| --- | --- | --- |
| [Ideas](Ideas/) | 想法、设计和待验证的假设 | [从单轮训练到整场比赛的设想（第 9 节）](Ideas/Design.md#9-后续研究设想) |
| [Questions](Questions/README.md) | 具体问题、解答、反例和待解之处 | [Rubis V1 的 256 组分牌如何查表？](Questions/rubis-v1-e01-lookup.md) · [win7 和 Rubis V1 谁更强？](Questions/win7-vs-rubis-v1.md) |
| [Experiments](Experiments/README.md) | 实验设计、运行条件、结果和复盘 | [Rubis 系列实验 E01–E05](Experiments/README.md) · [Win7 与 V1 的分差和领牌对照](../hearts/strategies/rubis_v2/E05.md) |
| [Notes](Notes/README.md) | 理论推导、论文阅读和学习笔记 | [相关研究与 Hearts 的联系（E04 第 1 节）](../hearts/strategies/rubis_v2/E04.md) |
| [Discussions](Discussions/) | 方案取舍、技术决策及其变化 | [Win7 的实现与对阵研究](Questions/win7-vs-rubis-v1.md) · [研究记录与模块文档如何分工](Discussions/2026-12-25-research-records.md) |

## 外部游戏接入

2026-12-25 · [对外策略清单与首批选择](Discussions/2026-12-25-game-integration.md) · [接入说明](../integration/README.md) · [机器可读清单](../integration/strategies.json)

## 防射月研究

2026-12-31 · [V1.6 三阶段防守定稿](Experiments/2026-12-25-rubis-v16.md#2026-12-31-三阶段防守定稿)

2026-12-31 · [V1.6 跟红桃时能否立即破月](Experiments/2026-12-25-rubis-v16.md#2026-12-31-跟红桃时能否立即破月)

2026-12-31 · [V1.6 猪前垫红心的奖励取 0、0.5 还是 1](Experiments/2026-12-25-rubis-v16.md#2026-12-31-猪前垫红心的奖励)

2026-12-31 · [V1.6 先保牌再比较，猪前怎样保住原选的 ♠A/K](Experiments/2026-12-25-rubis-v16.md#2026-12-31-先保牌再比较的奖励上限)

2026-12-31 · [V1.6 留下 ♠K 到底有多危险？逐张查表与配对续打](Experiments/rubis-v16-remaining-risk.md)

2026-12-25 · [Win7 为什么射月，Rubis 该什么时候拦？](Experiments/2026-12-25-win7-moon.md) · [30 局原局与改牌对照](Experiments/win7-moon-cases.md) · [V1.6 防守草案](../hearts/strategies/rubis_v1_6/Design.md)

2026-12-25 · [V1.6 防射月规则的两次选择](Experiments/2026-12-25-rubis-v16.md) · [三组同牌分数和防守对比](../hearts/strategies/rubis_v1_6/Matches.md) · [策略与用法](../hearts/strategies/rubis_v1_6/README.md)

## 如何续写

每次有实质内容的项目对话，都要主动把要点写入档案。简短问答、未解决的问题和没有代码改动的讨论也要保留。记录可以很短，读者应能看出用户提出了什么、依据是什么、目前能得出什么结论。

1. **先找同一主题。** 已有记录按日期追加，说明新证据怎样影响旧判断。新主题可用 `YYYY-MM-DD-主题.md` 命名，已有实验编号可沿用。在本页或相应分类索引中加入链接。
2. **按内容组织。** 写明日期、背景、用户想法与约束、关键分歧、依据、决定或待解问题。区分提议、已确认决定和实验观察。实验还要留下[复现条件和失败经过](Experiments/README.md)。
3. **让相关材料能互相找到。** 选一个主要分类，用相对链接串起关联问题、实验、代码和说明。用户要求或模块规范指定编写策略等模块的解释性 Markdown 时，两处都要写并互链。这里保留讨论与选择的原因，模块目录解释原理、实现和使用方法。
4. **交付前检查。** 核对本次对话的要点、相关模块文档、索引和链接，向用户提供更新后的记录路径。
