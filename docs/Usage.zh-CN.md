# Hearts: 使用说明

基于 Python 的四人 Hearts 不完全信息博弈研究平台。默认采用普通红心大战规则，支持可配置规则、可复现的牌局、独立策略接入及批量评价。

## 快速开始

需要 Python 3.11 或更新版本。Core、Random、Win7 和 Human 仅使用 Python 标准库。老衲、Rubis 系列及其衍生策略需要 NumPy。完整测试还包括 E03、E04 的研究代码，需要 NumPy 和 SciPy。请在仓库根目录安装研究依赖后再运行完整测试。

```bash
python -m pip install -e ".[research]"
python -m unittest discover -s tests -v
python -m hearts.evaluation --mode fixed_deals --count 16 --seed 42
python -m hearts.evaluation --mode first_to_100 --count 16 --seed 42 --output results.json --save-history
```

命令行默认创建四个独立的 Random Strategy，它们通过统一 API 随机选择合法动作，可用于查看游戏流程及验证基础设施。

| 参数 | 用途 |
| --- | --- |
| `--mode fixed_deals` | 运行独立 Deal，评价每轮罚分与排名 |
| `--mode first_to_100` | 运行完整 Game，评价获胜次数、胜率、平均名次、最终分数和 Game 长度 |
| `--count N` | 实际试验次数 |
| `--seed N` | 实验随机种子 |
| `--ruleset PATH` | 加载自定义规则 JSON 文件 |
| `--display all` | 实时显示全部玩家的手牌、决策及牌局事件 |
| `--display seat0` 至 `seat3` | 实时显示指定座位的合法可见信息 |
| `--step` | 每次发牌、换牌、出牌或结算事件后按回车继续，需配合 `--display` |
| `--output PATH` | 将完整的实验结果保存为 JSON |
| `--save-history` | 在导出的结果中保留发牌种子、换牌及全部出牌历史 |
| `--strategies S S S S` | 四个位置分别从[策略目录](#策略对照)中选择，允许重复。旧参数 `rule_based` 对应 `rubis_v1` |
| `--risk-directory PATH` | 指定 Rubis V1 和四个衍生策略共用的换牌及出牌风险表目录 |
| `--v15-risk-directory PATH` | 指定 Rubis V1.5 和 V1.6 共用的快照目录，包含两张表与 provenance.json |

### 实时观察一轮牌局

显示四名玩家的手牌、换牌及每张已打出的牌。

```bash
python -m hearts.evaluation --mode fixed_deals --count 1 --display all
```

代入 Seat 0 的视角，按回车逐步查看它如何选择合法动作。

```bash
python -m hearts.evaluation --mode fixed_deals --count 1 --seed 42 --display seat0 --step
```

座位视角直接使用 Core 生成的 `PrivateObservation`。你可以看到自己的当前手牌、合法出牌集合以及自己发出和收到的换牌。公共信息包括规则、累计分数、所有已公开的出牌、墩胜者和结算结果。其他玩家的手牌、合法出牌集合及私人换牌和发牌种子均不会显示。整场游戏的可见历史可以在此前的终端输出中查阅。

实际输出示例（`seed=42`，Seat 0 视角）。

```text
Trick 1/13 | Leader: Seat 3
  Turn: Seat 3 | Lead suit: - | Hearts: unbroken
  Seat 3 played C2
  Turn: Seat 0 | Lead suit: clubs | Hearts: unbroken
  Seat 0 hand: C7 C10 CJ CK D2 D4 D9 DJ DA H4 H9 S6 S7
  Seat 0 legal: C7 C10 CJ CK
  Seat 0 played C7
  Turn: Seat 1 | Lead suit: clubs | Hearts: unbroken
```

牌使用花色加点数的简写格式。`H` 为红心、`S` 为黑桃、`D` 为方片、`C` 为梅花。`SQ` 表示黑桃 Q，`H10` 表示红心 10。

`--display seat0` 指固定的物理座位 0，Evaluation 进行多次试验时仍会按照设计轮换策略座位。想专注观察某次牌局可以设置 `--count 1`。将 `--mode` 改为 `first_to_100` 则可以持续观察一场完整 Game。

## 策略对照

每个名字都对应 `hearts/strategies/` 下一个独立目录。左列可直接用于命令行，点击链接可查看决策过程和牌例。网页的「AI 观战」也能把四个策略放到同一桌。

| 策略 | 换牌 | 出牌 |
| --- | --- | --- |
| [`random`](../hearts/strategies/random/Design.md) | 均匀抽三张 | 在合法牌里均匀选一张 |
| [`win7`](../hearts/strategies/win7/Design.md) | 按牌面规则选牌 | 确定性避分，一家对手独得分牌时可保留大牌 |
| [`learner`（老衲）](../hearts/strategies/learner/README.md) | 比较全部 286 种三张牌的组合 | 根据手牌、出牌记录与比分，在普通出牌、尝试射月和阻止对手射月之间选择 |
| [`rubis_v1`](../hearts/strategies/rubis_v1/V1.md#一手牌怎么算) | 看风险、缺色、控制力和首墩减免 | 最小化本墩罚分与剩牌风险之和 |
| [`rubis_v1_5`](../hearts/strategies/rubis_v1_5/README.md) | 冻结 V1 自博弈估值 | 用冻结 V1 模拟本墩后手 |
| [`rubis_v1_6`](../hearts/strategies/rubis_v1_6/README.md) | 沿用 V1.5 | 缺门先按 B2 保牌，实际垫出的红桃参与比较。♠Q 未出现时奖励分散红桃 0.5，上桌时为 0，结算后优先确定破月，否则按破月概率奖励 4。本座持猪或已得分、分牌已分摊时按 V1.5 避分 |
| [`moon`](../hearts/strategies/moon/Design.md) | 保留吃分潜力，重视最大的三张红心 | 整局最大化 V1 原评分 |
| [`mad_rubis_v1`](../hearts/strategies/mad_rubis_v1/Design.md) | 以 2/13 的概率随机换一整组，否则按 V1 | 每次以 2/13 的概率随机出牌，否则按 V1 |
| [`greedy_rubis_v1`](../hearts/strategies/greedy_rubis_v1/Design.md) | V1 | 最小化本墩期望罚分，最低分并列时均匀抽取 |
| [`anti_moon_rubis`](../hearts/strategies/anti_moon_rubis/Design.md) | V1 | 先争取一张红心，自己拿到任何罚分牌后恢复 V1 |

**看一局。** 同桌观察四个衍生策略，按回车逐步看换牌和出牌。

```bash
python -m hearts.evaluation --mode fixed_deals --count 1 --seed 42 --strategies moon mad_rubis_v1 greedy_rubis_v1 anti_moon_rubis --display all --step
```

**复算牌例。** 以下测试从发牌种子生成牌局，包括 Moon 的 286 个换牌候选和 Anti-Moon 的第 84 局复盘，使用仓库自带的 V1 风险表。

```bash
python -m unittest discover -s tests -p test_rubis_variants.py -v
```

**理解评分。** 先读 [V1 的一手牌怎么算](../hearts/strategies/rubis_v1/V1.md#一手牌怎么算)，分清换牌的缺色机会 $V$ 和出牌的剩牌风险 $V_E$。再看各策略改变哪一步。六种策略如何构成对阵表、怎样研究权重，另见 [Rubis V2 的 E04 设计](../hearts/strategies/rubis_v2/E04.md)。

## Rubis V1

V1 已具备 Passing、Deal Memory 与 Playing 普通避分策略。它使用 E01 的预聚合风险表，并在每次非强制出牌决策时根据自己的 Memory 抽取 256 组符合已知信息的假想牌位，选择当前墩与剩余手牌期望罚分之和最小的合法牌。

```bash
python -m pip install -e ".[research]"
python -m hearts.evaluation --mode fixed_deals --count 4 --seed 42 --strategies rubis_v1 random random random
python -m hearts.evaluation --mode fixed_deals --count 1 --strategies rubis_v1 rubis_v1 rubis_v1 rubis_v1 --display seat0 --step
```

策略默认读取 `hearts/strategies/rubis_v1/results/e01_seed42/summary_001000000/` 下的两个 NPZ 风险表。已有 E01 原始数据时，可分别执行以下命令重新生成它们。

```bash
python -m hearts.strategies.rubis_v1.passing_risk hearts/strategies/rubis_v1/results/e01_seed42
python -m hearts.strategies.rubis_v1.playing_risk hearts/strategies/rubis_v1/results/e01_seed42
```

在 Python 中使用 `hearts.strategies.rubis_v1.API.create_strategy` 接入同一套 Game 与 Evaluation 接口。把 `rubis_v1` 换成上表的目录名即可使用其他策略。V1 的完整评价公式、固定 Reduction 和参数见 [V1.md](../hearts/strategies/rubis_v1/V1.md)，生成记录见 [Experiments.md](../hearts/strategies/rubis_v1/Experiments.md)。V1 和四个衍生策略按标准 Hearts 规则设计，共用上述两份风险表。

## Python 接口

运行一场完整 Game。

```python
from hearts.core.game import Game
from hearts.core.rules import RuleSet
from hearts.strategies.random.API import create_strategy

strategies = [create_strategy(seed=seat) for seat in range(4)]
game = Game(strategies, ruleset=RuleSet.standard(), seed=42)
result = game.run()
print(result.final_scores, result.winners)
game.history.export_json("game.json")
```

组织一个可复现的策略评价实验。

```python
from hearts.evaluation import Evaluation, EvaluationConfig, EvaluationMode, StrategySpec

config = EvaluationConfig(
    mode=EvaluationMode.FIRST_TO_100,
    count=16,
    strategies=tuple(StrategySpec(f"Random {i + 1}", create_strategy) for i in range(4)),
    seed=42,
    save_history=True,
)
result = Evaluation(config).run()
result.export_json("experiment.json")
```

每组四次试验使用相同发牌种子并轮换座位。`count` 为实际试验次数，四的整数倍可以确保完整座位轮换。Fixed Deals 每次从零分及空历史独立开始，组间按规则轮换换牌方向。First-to-100 每次运行完整 Game，结束阈值由规则集决定。

## 代码结构

```text
hearts/
├── core/                  游戏环境与规则
│   ├── card.py, deck.py, hand.py
│   ├── player.py, state.py, results.py
│   ├── rules.py, rulesets/standard.json
│   ├── passing.py, trick.py, play.py
│   ├── deal.py, game.py
│   └── observation.py, history.py
├── strategies/            各策略的独立实现
│   ├── random/API.py      Random Strategy 与创建工厂
│   ├── rubis_v1/          Rubis V1、记牌、风险计算及研究记录
│   ├── moon/              主动射月
│   ├── mad_rubis_v1/      偶尔随机换牌或出牌
│   ├── greedy_rubis_v1/   只看本墩罚分
│   ├── anti_moon_rubis/   先争取一张红心
│   └── rubis_v2/          对局统计、策略池与权重研究
└── evaluation/            实验组织与结果展示
    ├── evaluation.py      实验配置、运行、统计和 JSON 导出
    ├── display.py         终端实时展示及座位视角
    └── __main__.py        命令行入口
tests/                     规则、信息隔离、复现、评价及显示测试
Research/                  研究设想、问题、实验、学习笔记和讨论记录
└── Ideas/                 项目设计记录、架构图和研究假设
```

### 模块如何协作

1. Evaluation 根据实验配置创建四个 Strategy，分配座位及随机种子，并运行 Game 或独立 Deal。
2. Core 的 Game 和 Deal 管理物理状态，完成发牌和换牌流程。
3. Player 根据自身手牌和公共游戏状态生成 `PrivateObservation`，调用对应 Strategy 选择动作。
4. Core 通过统一 RuleSet 校验和执行动作，完成出牌、胜墩与计分。
5. Evaluation 汇总 Core 的结果。启用终端显示时，`display.py` 在游戏运行过程中通过 `DealObserver` 接收不可变的状态快照和指定座位的观察，并输出相应信息。

新的 Strategy 在独立目录内提供 `create_strategy(seed=..., **parameters)`，并实现 `choose_pass(observation)`、`choose_play(observation)` 和 `choose_settlement(observation)`。策略通过不可变的 `PrivateObservation` 接收合法可见信息，并自行管理随机数、模型及内部记忆。

详细设计见 [Hearts 设计记录](../Research/Ideas/Design.md) 和 [架构图](../Research/Ideas/Infrastructure.svg)。研究问题、实验和讨论见[研究索引](../Research/README.md)。

## 本地 Web 牌桌

在项目根目录运行 `python -m hearts.web`，访问 `http://127.0.0.1:8765`。支持人机对战、AI 观战、视角切换及真实对局复盘。详见 [Hearts Arena 使用说明](../hearts/web/README.md)。
