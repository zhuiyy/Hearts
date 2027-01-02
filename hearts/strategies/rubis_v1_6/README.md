# Rubis V1.6 · 分散红桃与保留大牌

[完整设计](Design.md) · [实现](API.py) · [确定破月判定](certainty.py) · [局面测试](../../../tests/test_rubis_v1_6.py) · [定稿记录](../../../Research/Experiments/2026-12-25-rubis-v16.md#2026-12-31-三阶段防守定稿) · [历史对战](Matches.md)

V1.6 在 [V1.5](../rubis_v1_5/README.md) 的避分评分上增加防射月决策。**先看 ♠Q 在哪里，再判断本墩能否让第二家得分。** 缺门时先确定愿意垫出的那一张红桃，再拿它和其他花色比较。保牌规则 B2 只管垫牌，跟红桃时不会阻止主动盖过对手。

## 使用

网页和命令行沿用 `rubis_v1_6`。需要 NumPy 和随仓库提供的 V1、V1.5 风险表。每个座位使用独立实例。

```python
from hearts.strategies import strategy_factory

bot = strategy_factory("rubis_v1_6")(seed=42)
```

```powershell
python -m unittest tests.test_rubis_v1_6 -v
python -m hearts.evaluation --mode fixed_deals --count 1 --seed 42 --strategies rubis_v1_6 win7 win7 win7
```

## 什么时候开启

按本副已经结算的墩判断得分归属。自己持有 ♠Q、自己已得分或已有两家得分时，沿用 V1.5，关闭额外奖励和保牌。只有一张合法牌时直接出牌。其他情况按行动前的信息选阶段。

| 阶段 | 奖励系数 | 本墩怎么选 | 缺门时保护什么 |
| --- | ---: | --- | --- |
| ♠Q 未上桌 | 0.5 | 鼓励把红桃垫给尚未得分的对手。领牌和跟牌照常避分 | ♥A 或 ♥K 中的一张 |
| ♠Q 已在桌上，尚未结算 | 0 | 不奖励送分，按基础风险比较 | 最大红桃 |
| ♠Q 已结算且一家对手独得分牌 | 4 | 有确定破月的牌就只在其中选。否则奖励本墩让其他人或自己接分 | 仍有威胁时保护最大红桃 |

## 本墩评分

基础损失等于本墩预计罚分加余牌预计罚分。每个候选共用同一批牌位和应牌随机种子，默认用 256 份牌位估值、前 16 份模拟后手。末家直接结算。

- **猪前**，只有 B2 选出的实际红桃候选享受奖励。此前无人得分时减 0.5 分。若只有座 A 得分，减去 0.5 乘以本墩由 A 以外的人赢走的概率。第一次送分本身无法破月。♠A、♠K 与其他候选按同一尺度比较。
- **猪在桌上**，只做保牌和基础风险比较。后手可能垫猪不等于已经上桌。
- **猪后**，本墩有红桃且赢家不同于唯一得分者时算一次破月。按该事件的概率乘 4 抵扣损失。能确定破月时优先级高于分数。自己抢到、后手再盖过、垫给另一家都可以达成目的。

## B2 分阶段保牌

只在别人领非红桃、本座缺门且能垫红桃时执行。先在红桃中选基础风险最低的一张，再按下表处理。保牌后的红桃需要用自己的风险和获奖概率参与比较。若只有红桃能出，就出 B2 选定的牌。

| 时点 | 手牌中的红桃 | 红桃首选 | 实际参与比较 |
| --- | --- | --- | --- |
| 未见 ♠Q | ♥A、♥K、♥3 | ♥A 或 ♥K | ♥A，留下 ♥K |
| 未见 ♠Q | ♥A、♥9、♥3 | ♥A | ♥9 |
| 未见 ♠Q | 只有 ♥K，另有其他花色 | ♥K | 不垫红桃 |
| 未见 ♠Q | ♥Q、♥8、♥3 | ♥Q | ♥Q |
| ♠Q 已上桌或已结算 | ♥Q、♥8、♥3 | ♥Q | ♥8 |

**例**　若垫 ♠A 的基础风险为 2.873，垫 ♥A 为 3.801，垫 ♥9 为 4.099，此前无人得分，B2 留 ♥A。实际拿来比较的是 ♥9 的 4.099 − 0.5 = 3.599，仍然选 ♠A。若换一手牌，♥9 得到奖励后损失更低，就允许放弃垫 ♠A。

## 方案 B 全票预测破月时放行

仅一家对手得分时，如果垫出红桃首选的所有推演都预测由另一家接走，就允许使用这张红桃。无人得分时没有这个放行条件。放行只影响本次保牌。

**全票和确定破月的区别**　例如独得者已经领 ♥10，本座跟 ♥7 的 16 次推演即使全部预测有人帮忙，也不能据此认定独得者一定输。跟 ♥K 则已经把他压住。♠Q 结算后，策略会检查已知出牌、可能持有人、强制跟牌和剩余容量，只要仍有合法反例，就不算确定破月。

## 三个局面

| 桌面和得分 | 决策 |
| --- | --- |
| 猪后，独得者领 ♥10，本座有 ♥7 和 ♥K，跟小仍可能让他得分 | 选 ♥K，后手再盖过也能破月 |
| 猪后，独得者领 ♥3，另一家已盖到 ♥5 | 跟小也能破月，按损失选择，无需再抢 |
| 猪后，另一家领 ♠A 且已确定赢墩，本座末家缺黑桃 | 若桌上还没红桃，垫红桃给赢家即可破月 |

## 调试和历史对照

`last_scores[0]` 是实际选择。保留其他合法牌供检查，受保护的牌可能有更低的 `loss`。强制出牌时列表为空。猪前实际红桃候选的 `gift_probability` 表示有效送分概率。猪后的 `break_probability` 表示推演破月概率，`any_heart_probability` 只统计本座接红桃。

从 `hearts.strategies.rubis_v1_6.API` 导入 `RubisV16`，传 `keep_max=False` 复现第三轮改进 A，传 `own_only=True` 复现第二轮只奖励本座接分。两者都不启用新版的三阶段选择。历史对战结果只适用于相应旧版本。

## B2.1 缺门时保留手中最大的红桃

历史对照 [B2.1](experiments/check_b21.py) 只在改进 A 开启且另有小红桃时保护最大红桃。若推演全票预测破月，还会枚举合法后手并检查剩余手牌能否分配。当前默认策略另在 ♠Q 结算后检查确定破月。

## 对照实验

### 方案 B 对 V1.5 和 Win7

[对战程序](experiments/unanimous.py)固定比较历史方案 B 和 B2.1，按原种子 20261225 配对，未评估当前 B2。需要研究依赖和本地 `results/any_heart_4/`、`results/break_moon_4/`。每个对手各用 48 副发牌、四种布局和四次轮座。复用旧日志中尚未分歧且策略相同的动作，按原顺序推进随机流。遇到可能改牌的决策重新评分，分歧后自行续打。试跑会与完整重打逐张比较。

[核验和统计](experiments/unanimous_report.py)另用 V1.5 对 Win7 的历史存档作参照。对战续跑要求配置一致，统计输出请指定新目录。首次运行示例

```powershell
python -m hearts.strategies.rubis_v1_6.experiments.unanimous --pilot
python -m hearts.strategies.rubis_v1_6.experiments.unanimous --workers 14 --output temp/unanimous_replay
python -m hearts.strategies.rubis_v1_6.experiments.unanimous_report --input temp/unanimous_replay --output temp/unanimous_report
```

`deals.csv` 是固定副次配对结果，`games.csv` 是百分制终局，`summary.json` 汇总分差和区间，`records.zip` 另含各副牌谱。R 表示 V1.6，W 表示对应对手，座号从 0 起。每墩依次为首引座、四张牌、赢家。牌号按梅花、方块、红桃、黑桃各 13 张，从 0 起按 2 到 A 排列。`changes` 每项依次是从 0 起的出牌序号、座号、评分首选和实际改垫的牌。

### 历史局面与对战

[B2.1 局面复核](experiments/check_b21.py)只重打此前选出的 14 局。先验证 A 逐张复现，再让所有 V1.6 座位从第一墩起使用历史 B2.1。需要下述两批本地牌谱，逐局输出 JSON。详见[研究记录](../../../Research/Experiments/2026-12-25-rubis-v16.md#2026-12-27-采用-b21)。

```powershell
python -m hearts.strategies.rubis_v1_6.experiments.check_b21
```

[第三轮](Matches.md#第三轮让第二家得分)只对阵 Win7。每场前 12 副用于单副比较，必要时补齐。百分制成绩在首次有人达到 100 分时冻结。64 场共用 4 组牌序，固定的 768 副次来自 48 副独立发牌。

```powershell
python -m hearts.strategies.rubis_v1_6.tournament --opponents win7 --blocks 4 --no-archive --output temp/v16_a_replay
python -m hearts.strategies.rubis_v1_6.analysis --opponents win7 --blocks 4 --input temp/v16_a_replay
```

[对战程序](tournament.py)固定使用第三轮 A。历史目录 `results/break_moon_4/` 只供复核。重新采集需加 `--no-archive` 并指定全新的 `--output`。[分析程序](analysis.py)用 Core 核对牌谱和终局，默认输出到 `data/break_moon_4/`。若本地有完整且版本匹配的 `results/any_heart_4/`，还会比较两轮 V1.6 的分差、射月和首次改垫红桃的决策。日常对局无需历史实验数据。

### 改进 B 的垫牌实验

[留牌实验](experiments/hold_hearts.py)读取上述四组 Win7 固定牌谱，在 ♠Q 结算后分别试验单次改垫、持续垫最小红桃、持续保护最大红桃。仅实验运行时改牌。输出目录须为新路径，试跑可追加 `--case 3-09-WRRR-0`。

```powershell
python -m hearts.strategies.rubis_v1_6.experiments.hold_hearts --output temp/v16_hold_replay
```

[复盘结论](../../../Research/Experiments/2026-12-25-rubis-v16.md#2026-12-27-改进-b-先垫小红桃) · [11 局牌谱与改牌对照](../../../Research/Experiments/rubis-v16-hold-hearts.md)

### 大红桃追踪

[统计程序](experiments/trace_high_hearts.py)只读四组 Win7 固定牌谱，按发牌和座位核对换出牌、换完后的手牌和实际出牌。程序需要研究依赖，结果以 JSON 输出到终端，不调用策略。可选参数 `--extra` 后接本地 74 数据的 `processed/games.json` 路径，仅追加汇总统计。

```powershell
python -m hearts.strategies.rubis_v1_6.experiments.trace_high_hearts
```

[换牌对照、拦截机会和 11 局大红桃去向](../../../Research/Experiments/rubis-v16-high-hearts.md)

### 改进 A 的独立牌序复核

[新牌序对战](experiments/win7_fresh.py)使用种子 20261227。先检查与第三轮对战的策略快照和发牌是否可比，再用新牌序、换牌和出牌随机流跑四组 Win7 对局。需要本地第三轮牌谱作去重检查。命令行加 `--pilot` 和新目录名只试跑两局，加 `--audit` 只复核已完成的对局。对战写入 `results/win7_20261227/`，汇总写入 `data/win7_20261227/`。

```powershell
python -m hearts.strategies.rubis_v1_6.experiments.win7_fresh --audit
python -m hearts.strategies.rubis_v1_6.experiments.moon_windows
python -m hearts.strategies.rubis_v1_6.experiments.moon_windows --check-holds temp/v16_fresh_holds
```

[局面检查](experiments/moon_windows.py)默认只读新牌谱并输出 JSON，`--original` 改读第三轮。指定 `--check-holds` 时，对 ♠Q 结算后仍有防守决策、且无法由余牌直接证明必败的射月局单独续打。请将续打结果存到独立目录。[对局结果和局面分析](../../../Research/Experiments/rubis-v16-win7-fresh.md)

另有两种独立运行的续打检查，均直接输出 JSON。`--ace-checks` 对所有符合条件的末家垫 ♥A 局面分别试垫最小和次大红桃，支持 `--original`。`--spot-checks` 只复核新批中主动接分和保留 ♠K 的两个局面。
