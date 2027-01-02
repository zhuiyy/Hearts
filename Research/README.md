# Hearts 研究记录

从这里查找一个问题是怎样提出的、做过哪些实验，以及哪些证据改变了判断。查阅第一版平台设计可直接打开 [Hearts 设计记录](Ideas/Design.md) 和[架构图](Ideas/Infrastructure.svg)。

## 按主题查找

| 类别 | 适合记录的内容 | 相关记录 |
| --- | --- | --- |
| [Ideas](Ideas/) | 想法、设计和待验证的假设 | [cypher 何时能保证把红桃分送给对手？](Ideas/cypher.md) · [从单轮训练到整场比赛的设想（第 9 节）](Ideas/Design.md#9-后续研究设想) |
| [Questions](Questions/README.md) | 具体问题、解答、反例和待解之处 | [Rubis V1 的 256 组分牌如何查表？](Questions/rubis-v1-e01-lookup.md) · [win7 和 Rubis V1 谁更强？](Questions/win7-vs-rubis-v1.md) |
| [Experiments](Experiments/README.md) | 实验设计、运行条件、结果和复盘 | [Rubis 系列实验 E01–E07](Experiments/README.md) · [Win7 与 V1 的分差和领牌对照](../hearts/evaluation/experiments/E05.md) |
| [Notes](Notes/README.md) | 理论推导、论文阅读和学习笔记 | [相关研究与 Hearts 的联系（E04 第 1 节）](../hearts/evaluation/experiments/E04.md) |
| [Discussions](Discussions/) | 方案取舍、技术决策及其变化 | [Win7 的实现与对阵研究](Questions/win7-vs-rubis-v1.md) · [研究记录与模块文档如何分工](Discussions/2026-12-25-research-records.md) |

## 策略池与历史实验

2027-01-02 · [当前变体与历史实验的区分](Discussions/2026-12-25-rubis-v2-pool.md#2027-01-02-当前变体与历史实验)

2027-01-01 · [两份研究评审、E07 共同对手比较与来牌偏差](Discussions/2026-12-25-rubis-v2-pool.md#2027-01-01-对手分布与来牌偏差)

2026-12-30 · [E07 异常后的策略复算](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-30-e07-异常后的策略复算) · [E07 中 Moon 的低收益是否源于射月能力不足？](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-30-moon-的射月能力)

2026-12-28 · [E07 九进四初筛、验收与分段报告](../hearts/evaluation/experiments/e07/README.md)

2026-12-28 · [Moon 锁牌与回退](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-moon-锁牌与回退) · [Moon 升级](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-moon-升级) · [Anti-Moon 升级](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-anti-moon-升级) · [Greedy 升级](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-greedy-升级) · [Mad 升级](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-mad-升级) · [封版后的策略盘点与 E06 版本差异](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-封版后的策略盘点)

2026-12-25 · [V2 还需要做吗？现有对战表、换牌与出牌组合、均衡候选及缺失对局](Discussions/2026-12-25-rubis-v2-pool.md) · [E04 四人经验博弈](../hearts/evaluation/experiments/E04.md) · [E05 分阶段对照](../hearts/evaluation/experiments/E05.md)

2026-12-25 · [E06 首轮对战、换牌均衡和独立挑战](Experiments/2026-12-25-rubis-v2-e06.md) · [历史组合定义](../hearts/evaluation/experiments/E06.md) · [实验入口与本地数据](../hearts/evaluation/experiments/README.md)

## 外部游戏接入

2026-12-25 · [对外策略清单与首批选择](Discussions/2026-12-25-game-integration.md) · [接入说明](../integration/README.md) · [机器可读清单](../integration/strategies.json)

## 防射月研究

2026-12-31 · [V1.6 三阶段防守定稿](Experiments/2026-12-25-rubis-v16.md#2026-12-31-三阶段防守定稿)

2026-12-25 · [Win7 为什么射月，Rubis 该什么时候拦？](Experiments/2026-12-25-win7-moon.md) · [30 局原局与改牌对照](Experiments/win7-moon-cases.md) · [V1.6 防守草案](../hearts/strategies/rubis_v1_6/Design.md)

2026-12-25 · [V1.6 防射月规则的两次选择](Experiments/2026-12-25-rubis-v16.md) · [三组同牌分数和防守对比](../hearts/strategies/rubis_v1_6/Matches.md) · [策略与用法](../hearts/strategies/rubis_v1_6/README.md)

2026-12-27 · [V1.6 缺门时，垫给另一家也能破月](Experiments/2026-12-25-rubis-v16.md#2026-12-27-垫给另一家也能破月)

2026-12-27 · [V1.6 改进 A 对阵 Win7](Experiments/2026-12-25-rubis-v16.md#2026-12-27-改进-a-对阵-win7) · [三轮分数与牌例](../hearts/strategies/rubis_v1_6/Matches.md#第三轮让第二家得分)

2026-12-27 · [V1.6 改进 B 先垫小红桃](Experiments/2026-12-25-rubis-v16.md#2026-12-27-改进-b-先垫小红桃) · [11 局完整牌谱和续打对照](Experiments/rubis-v16-hold-hearts.md)

2026-12-27 · [V1.6 的大红桃去了哪里](Experiments/rubis-v16-high-hearts.md) · [研究判断](Experiments/2026-12-25-rubis-v16.md#2026-12-27-追踪大红桃)

2026-12-27 · [V1.6 对 Win7 的新牌序复核](Experiments/rubis-v16-win7-fresh.md) · [研究判断](Experiments/2026-12-25-rubis-v16.md#2026-12-27-独立复核改进-a)

2026-12-27 · [V1.6 采用 B2.1 和 14 局复核](Experiments/2026-12-25-rubis-v16.md#2026-12-27-采用-b21) · [保留最大红桃的条件](../hearts/strategies/rubis_v1_6/README.md#b21-缺门时保留手中最大的红桃)

2026-12-28 · [V1.6 为什么跟着 ♠Q 垫 ♥J](Experiments/2026-12-25-rubis-v16.md#2026-12-28-猪所在墩的红桃选择)

2026-12-28 · [V1.6 全副保留最大红桃与放行条件](Experiments/2026-12-25-rubis-v16.md#2026-12-28-全副保留最大红桃与放行条件)

2026-12-28 · [V1.6 方案 B 的防射收益与成本](Experiments/2026-12-25-rubis-v16.md#2026-12-28-方案-b-同牌对战) · [对 V1.5 和 Win7 的同牌结果](../hearts/strategies/rubis_v1_6/Matches.md#2026-12-28-方案-b-的防射收益与代价)

2026-12-28 · [V1.6 定稿 B2](Experiments/2026-12-25-rubis-v16.md#2026-12-28-定稿-b2) · [从换牌到结算](../hearts/strategies/rubis_v1_6/Design.md) · [真人中途转攻与训练对手分布](Discussions/2026-12-25-rubis-v2-pool.md#2026-12-28-真人中途转攻)

2026-12-31 · [V1.6 跟红桃时能否立即破月](Experiments/2026-12-25-rubis-v16.md#2026-12-31-跟红桃时能否立即破月)

2026-12-31 · [V1.6 猪前垫红心的奖励取 0、0.5 还是 1](Experiments/2026-12-25-rubis-v16.md#2026-12-31-猪前垫红心的奖励)

2026-12-31 · [V1.6 先保牌再比较，猪前怎样保住原选的 ♠A/K](Experiments/2026-12-25-rubis-v16.md#2026-12-31-先保牌再比较的奖励上限)

2026-12-31 · [V1.6 留下 ♠K 到底有多危险？逐张查表与配对续打](Experiments/rubis-v16-remaining-risk.md)

## 如何续写

每次有实质内容的项目对话，都要主动把要点写入档案。简短问答、未解决的问题和没有代码改动的讨论也要保留。记录可以很短，读者应能看出用户提出了什么、依据是什么、目前能得出什么结论。

1. **先找同一主题。** 已有记录按日期追加，说明新证据怎样影响旧判断。新主题可用 `YYYY-MM-DD-主题.md` 命名，已有实验编号可沿用。在本页或相应分类索引中加入链接。
2. **按内容组织。** 写明日期、背景、用户想法与约束、关键分歧、依据、决定或待解问题。区分提议、已确认决定和实验观察。实验还要留下[复现条件和失败经过](Experiments/README.md)。
3. **让相关材料能互相找到。** 选一个主要分类，用相对链接串起关联问题、实验、代码和说明。用户要求或模块规范指定编写策略等模块的解释性 Markdown 时，两处都要写并互链。这里保留讨论与选择的原因，模块目录解释原理、实现和使用方法。
4. **交付前检查。** 核对本次对话的要点、相关模块文档、索引和链接，向用户提供更新后的记录路径。
