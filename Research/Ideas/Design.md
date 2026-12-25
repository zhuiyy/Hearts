# Hearts 设计记录

本文记录已经确认的项目设计、仍待讨论的技术决定，以及各阶段的进度。后续设计与工程实现均以这里记录的已确认决定为依据。每次讨论完成后更新对应章节和进度，按 `AGENTS.md` 的五阶段协作流程确认重要变更。

## 1. 项目目标与当前阶段

Hearts 是一个以红心大战为研究对象的 Python 不完全信息博弈研究平台，融合博弈论、统计学、深度学习与强化学习。长期目标是建设正确、可复现的游戏环境，提供统一的策略接入方式，在一致的实验条件下评价策略，并通过理论与实验探索策略的形成、演化和改进机制。

平台应支持多种游戏规则和未来的策略研究方向。正式研究时可以选择其中一个最适合研究问题、最能体现模型能力的规则版本作为主要实验环境。基础设施为后续扩展提供支持，具体研究方法、模型和奖励设计在研究阶段讨论。

项目初始化、基础设施总体设计及第一版工程实现已完成。仓库包含 Core、Random Strategy、Evaluation 以及对应的验收测试。第 10 节记录具体实现接口和实验配置。后续可在此基础上讨论扩展规则及策略研究。

## 2. 术语

| 术语 | 含义 |
| --- | --- |
| Card | 一张扑克牌 |
| Deck | 完整牌组 |
| Hand | 玩家当前手牌 |
| PlayerState | 一名玩家的物理游戏状态 |
| Player | 直接关联 PlayerState 与 Strategy 的游戏参与者 |
| Trick | 一墩，四名玩家依次各出一张牌 |
| Deal | 一轮完整牌局，从发牌开始，经过换牌、13 墩出牌直至计分 |
| Game / Match | 一场完整比赛，由多个 Deal 组成，按累计分数判断结束和获胜 |
| RuleSet | 一套确定的游戏规则配置 |
| Observation | 某个玩家在当前状态下合法可见的信息 |
| PublicState | Game 中所有玩家均可见的公共信息快照 |
| PrivateObservation | 单个玩家的 Observation，包含公共信息、自身的私人信息及合法出牌集合 |
| StrategyMemory | 策略用于决策的记忆空间 |

## 3. 已确认的默认规则

默认采用四人独立竞争的普通 Hearts。在正式研究中，优先使用这一规则集。其他规则版本通过可配置的基础设施支持，并根据后续讨论决定具体实现范围。

### 3.1 牌组、发牌与换牌

| 规则 | 默认设置 |
| --- | --- |
| 玩家数量 | 4 人，各自竞争 |
| 牌组 | 标准 52 张牌，无大小王、无主牌花色 |
| 点数顺序 | 从 2 到 A，A 最大 |
| 发牌 | 每个 Deal 重新洗牌，每人获得 13 张 |
| 换牌数量 | 3 张，不换牌轮次为 0 张 |
| 换牌轮转 | 左、右、对面、不换，按 Game 内的 Deal 顺序循环 |
| 换牌时机 | 四名玩家完成选择后统一交换，再开始出牌 |

### 3.2 出牌与破心

| 规则 | 默认设置 |
| --- | --- |
| 首墩首出 | 换牌后持有梅花 2 的玩家首先出梅花 2 |
| 出牌方向 | 顺时针 |
| 跟牌 | 手中有当前首出花色时必须跟牌；没有时可以垫出其他合法花色 |
| 首墩红心 | 禁止，有被迫出牌的例外 |
| 首墩黑桃 Q（猪） | 禁止，有被迫出牌的例外 |
| 首引红心 | 只有破心后，或手中只剩红心时才允许 |
| 破心条件 | 已有红心被打出 |
| 黑桃 Q 触发破心 | 否 |
| 破心前垫出黑桃 Q | 允许，仍须遵循跟牌和首墩限制 |
| 墩胜者 | 首出花色中点数最大者获得该墩，并首出下一墩 |

首引红心与垫出红心是不同动作。某一墩的第一张牌决定首出花色。玩家无法跟随当前花色时，可以在合法范围内垫出红心，从而触发破心。下一墩首引红心的限制据此解除。

实现时需要覆盖全部合法动作边界，特别是首墩没有任何可打的非罚分牌，以及破心前手中只剩红心的情况，保证游戏能够正常推进。

### 3.3 计分与全揽

每个 Deal 完成后，根据玩家赢得的牌计算本轮分数并更新累计分数。

| 牌 | 默认分值 |
| --- | --- |
| 每张红心 | +1 |
| 黑桃 Q | +13 |
| 方片 J（羊） | 0 |
| 其他牌 | 0 |

普通 Deal 的罚分总计为 26 分。全揽（Shooting the Moon）指同一玩家赢得全部 13 张红心和黑桃 Q。此前确认的两种计分方式如下，保留为结算规则选项。

| 全揽方式 | 全揽玩家的 Deal 分数 | 其他三名玩家的 Deal 分数（各自） |
| --- | ---: | ---: |
| 自己减分 | -26 | 0 |
| 其他玩家加分 | 0 | +26 |

例如全揽者当前为 80 分，其他三人为 60、85、90 分。选择自己减 26 分后的总分为 54、60、85、90，Game 继续。选择其他玩家各加 26 分后的总分为 80、86、111、116，Game 结束且全揽者获胜。

玩家能够获得负分的处理符合直接减 26 分的设计。RuleSet 保留三种可选模式，固定自己减分、固定其他玩家各加分，以及由玩家自主选择两种结算方式。普通默认规则集沿用此前确认的自主选择模式，实际实验也可以选择两种固定模式的规则集。出牌策略始终根据可见的历史信息及当前 PrivateObservation 返回一张 Card。自主选择属于 Strategy API 的一项独立结算决策，在适用规则和结算条件满足时调用，并将选择结果作为统一计分函数的可选参数。所有计分仍由 Deal 在出牌完成后统一处理。

### 3.4 Game 获胜与结束

- 四名玩家以 0 分开始一场 Game。
- 每个 Deal 完成并应用所有计分规则后，检查四名玩家的累计分数。
- 任意玩家达到或超过 100 分时，该 Game 立即结束。
- 结算后的最低累计分数即第一名。允许多名玩家并列第一，参加者共享第一名资格。
- 相同累计分数的玩家共享排名，排名等于 1 加上累计分数严格低于该玩家的人数。例如四名玩家分数为 100、60、60、80 时，排名分别为 4、1、1、3。
- 正式评价的主要目标为最大化获得第一名的概率。模型训练时可以考虑体现名次高低的奖励，具体奖励定义在研究阶段讨论。

## 4. RuleSet 配置设计（已确认）

用户确认采用 **JSON + Python** 方案。JSON 保存规则数据，`rules.py` 定义统一的规则数据结构，并读取、校验、转换配置。游戏运行期间使用内存中的 RuleSet。

游戏开始时加载一套规则，Game 和其中的各个 Deal 共享该配置，整场 Game 使用一致的规则。规则集名称、完整配置与实验随机种子应能够在实验记录中保存，以支持复现。

```text
规则 JSON 文件
    ↓
rules.py 读取和校验
    ↓
内存中的 RuleSet
    ↓
Game → Deal 1、Deal 2、…、Deal N
```

RuleSet 按四个规则组组织，每组对应一个独立的 Dataclass，由统一的 RuleSet 管理。

| 规则组 | 职责 |
| --- | --- |
| `passing` | 换牌数量、方向轮转及相关规则 |
| `play` | 首出、跟牌、首墩罚分牌限制及红心首引条件 |
| `scoring` | 各类牌的计分及特殊结算方式 |
| `game` | Game 结束阈值及并列处理 |

统一的规则方法负责合法出牌判断、墩胜者判断和 Deal 计分，例如 `get_legal_cards(hand, context)`、`get_trick_winner(trick)` 与 `calculate_scores(tricks, choice=None)`。Player 和 Play 使用同一套合法动作判断逻辑。计分规则按配置校验和应用自主结算选择。

下面是默认普通 Hearts 配置，实现在 `hearts/core/rulesets/standard.json`，字段及校验定义在 `hearts/core/rules.py`。

```json
{
    "name": "standard",
    "passing": {
        "pass_count": 3,
        "pass_cycle": ["left", "right", "across", "hold"]
    },
    "play": {
        "opening_lead": "two_of_clubs",
        "allow_first_trick_hearts": false,
        "allow_first_trick_queen_spades": false,
        "require_hearts_broken": true,
        "queen_spades_breaks_hearts": false,
        "allow_queen_spades_before_break": true
    },
    "scoring": {
        "hearts_points": 1,
        "queen_spades_points": 13,
        "jack_diamonds_points": 0,
        "shoot_moon_mode": "player_choice"
    },
    "game": {
        "score_limit": 100,
        "tie_policy": "shared_win"
    }
}
```

设计时要考虑配置的组合有效性和默认值，并明确固定的游戏规则、可变参数及需要额外 Python 逻辑的规则。具体规则逻辑根据当前 RuleSet 和游戏状态执行，例如合法动作判断、破心、全揽及结算。

### 4.1 已调研的扩展规则（候选）

以下内容来自启动阶段的规则版本调研，供后续选择和设计使用。

| 版本 | 主要特点 |
| --- | --- |
| Omnibus Hearts | 增设方片 J（羊）奖励，常见为 -10 分，也有 -5 分等变体 |
| Pure Hearts | 基础罚分来自红心 |
| Spot Hearts | 按红心点数设置不同罚分 |
| Black Maria | 部分版本的黑桃 A、K 也携带额外罚分 |
| Turbo Hearts | 方片 J 奖励、梅花 10 特殊计分及亮牌等机制 |
| 中国拱猪 | 猪、羊、变压器，不同红心分值及亮牌机制 |

候选配置项包括换牌数量和方向、首墩罚分牌限制、首引红心条件、黑桃 Q 能否破心或在破心前垫出、牌的分值、全揽结算方式、全取 13 墩的奖励以及 Game 结束阈值。这些选项之间可能存在依赖关系，具体的扩展规则及其兼容组合均待讨论。

资料参考 [Pagat Hearts 规则](https://www.pagat.com/reverse/hearts.html)、[Pagat 中国拱猪规则](https://www.pagat.com/reverse/gongzhu.html)、[Trickster Hearts 可配置规则](https://www.trickstercards.com/help/hearts-rules/)，以及研究论文 [Quantifying the Space of Hearts Variants](https://icga.org/wp-content/uploads/2021/11/ACG_2021_paper_15.pdf)。

## 5. 基础设施总体架构（已实现）

![Hearts Infrastructure Map](Infrastructure.svg)

长期架构包含三项核心能力。

| 模块 | 职责 |
| --- | --- |
| Core | 定义游戏规则、完整游戏状态、合法动作、状态转移与结算，提供生成玩家合法观察所需的信息 |
| Strategies | 根据玩家的 Observation 选择合法动作，维护策略需要的自身状态 |
| Evaluation | 组织四名 Player 及其关联的 Strategy 参加比赛，汇总实验结果 |

数据流为 Core 提供公共游戏状态和各玩家的物理状态，Player 为自己的 Strategy 生成 Observation 并提供决策接口，Strategy 返回动作，Core 统一校验并推进游戏状态。Core 独立于具体策略实现。游戏完整内部状态和每个玩家合法可见的信息之间必须保持清晰边界。

### 5.1 Core 模块化方向（已达成一致）

实际 Core 基础文件位于 `hearts/core/`，主要职责如下。

| 文件设想 | 职责 |
| --- | --- |
| `card.py` | 定义不可变 Card、花色枚举及点数表示 |
| `deck.py` | 定义 Deck 类，构建和管理牌组 |
| `hand.py` | 定义 Hand 及手牌基础操作 |
| `player.py` | PlayerState、玩家手牌及相关物理状态 |
| `rules.py` | RuleSet 表示、规则配置加载与校验 |
| `trick.py` | CardPlay、Trick 和不可变的 TrickRecord |
| `passing.py`、`play.py` | 独立换牌与出牌操作 |
| `deal.py` | 负责一轮 Deal 的生命周期，包括随机发牌、换牌、逐墩出牌和本轮结算 |
| `game.py` | 组织多个 Deal，累计分数，按规则判断 Game 结束及最终排名 |
| `state.py`、`results.py` | 游戏物理状态与独立结果结构 |
| `observation.py`、`history.py` | 玩家可见快照、完整历史和持久化 |

每个 Deal 重新洗牌并可复现随机过程，Game 连续组织 Deal 直至满足终止条件。随机数管理及发牌机制见 5.5 节，具体接口见第 10 节。

### 5.2 Card 与 Deck（基本数据结构已确认）

**Card** 采用 Python 的不可变 Dataclass（`frozen=True`），只包含两个字段。

| 字段 | 类型或取值 |
| --- | --- |
| `suit` | `Suit` Enum，包含 `CLUBS`、`DIAMONDS`、`HEARTS`、`SPADES` |
| `rank` | 整数 2 至 14，J、Q、K、A 对应 11、12、13、14 |

Card 用于表示牌的自身属性，计分价值由 RuleSet 决定。同一张方片 J 可以参与普通 Hearts 或带羊版本。未来模型需要的整数索引编码可以根据花色和点数另行设计。

**Deck** 采用独立的类，内部使用 `list[Card]` 保存牌组中的牌。初始牌组包含 52 张不同的 Card，并从固定顺序构建。Deck 的基础方法及其职责见 5.5 节，Deal 负责组织随机洗牌与发牌流程。

### 5.3 PlayerState、Player、Hand 与策略记忆（架构已确认）

每个 Game 对应四名玩家。其物理状态由 `PlayerState` Dataclass 保存，包含以下字段。

| 字段 | 类型与含义 |
| --- | --- |
| `seat` | 座位编号，整数 0 至 3 |
| `score` | 当前 Game 的累计罚分 |
| `hand` | 当前 Deal 的 Hand 对象 |

PlayerState 在一场 Game 中保持稳定，每次开始新 Deal 时更新手牌并保留累计分数。Game 与 Deal 操作这些物理状态，Player 直接关联同一份 PlayerState 与该玩家的 Strategy，使游戏状态的处理和复制独立于具体策略实现。

Hand 采用独立的 Dataclass，内部使用 `list[Card]` 表示手牌。该设计保留确定的遍历顺序，便于实验复现。基础操作包括 `add(card)`、`remove(card)`、`of_suit(suit)` 和 `snapshot()`。查询结果及快照使用 tuple。

Player 由 PlayerState 和 Strategy 组成。出牌 Strategy 以包含历史信息的 PrivateObservation 为唯一游戏信息输入，每次返回一张 Card。Strategy API 还包含独立的换牌选牌与规则允许的自主结算选择，具体接口见 5.10 节。原先提出的 Buffer 确定命名为 `StrategyMemory`，属于 Strategy 的内部决策记忆。每个玩家的策略记忆彼此独立，具体内容和生命周期由各 Strategy 自行管理。本轮赢得的牌、已完成的墩与计分数据由 Deal 和 Trick 管理。

```text
Game / Deal ──→ PlayerState ──→ Hand
                     ↑
                   Player ──→ Strategy ──→ StrategyMemory
```

### 5.4 玩家视角、完整可见历史与合法动作接口（设计已确认）

Player 提供 `get_observation(public_state)`，结合其自身 PlayerState 中的私人信息与 Core 提供的公共游戏状态，生成独立的 PrivateObservation 快照。Player 的决策接口及 Strategy 统一使用该玩家的 PrivateObservation，公共信息包含在此快照中。

PublicState 和 PrivateObservation 使用不可变的 Dataclass 及不可变的内部数据快照，与 Core 的运行时可变状态隔离。完整的合法可见历史覆盖整场 Game，支持对手建模等跨 Deal 的研究。已完成的历史记录可以作为不可变数据复用，从而减少每次决策时的重复复制。

| PublicState | PrivateObservation 中的玩家专属信息 |
| --- | --- |
| 四名玩家当前累计分数，RuleSet | 自己的座位编号 |
| 当前 Deal 序号、当前出牌玩家、换牌方向 | 自己的当前手牌 |
| 整场 Game 完整的可见 Trick 历史（包括当前进行中的 Trick） | 自己在整场 Game 中可见的换牌记录 |
| 已完成各 Deal 的公开结算历史 | 当前合法出牌集合 |

Observation 提供完整的原始游戏信息。破心状态、黑桃 Q 是否已打出、已经或尚未打出的牌集合等推导特征均可根据 Trick 历史计算。合法性规则判断由 Core 根据历史及 RuleSet 执行。策略根据研究需求自行分析可见历史并提取所需特征。Game Seed、Deal Seed、内部随机数状态、其他玩家的隐藏手牌和私人换牌信息属于 Core 内部状态。

Player 还提供 `get_legal_cards(...)` 接口。在调用 Strategy 前，它基于玩家手牌、当前出牌上下文及所选 RuleSet，调用统一的规则判断逻辑，计算合法出牌集合并将其纳入 PrivateObservation。合法出牌集合用于约束策略的动作空间，由具体策略决定如何使用。在 Strategy 返回一张 Card 后，Play 使用同一套规则判断逻辑，根据当前物理游戏状态重新校验。只有合法动作才能执行，实现策略决策前与实际执行前的两次规则介入。

具体 Strategy 在自身目录内按需提供 Encoder，将 PrivateObservation 转换为 NumPy 数组、Tensor 或其他模型及策略需要的数据形式，并按需处理特征与相关依赖。Encoder 属于具体策略的实现。基础设施统一提供原始的结构化信息，观察和历史定义在 `observation.py` 和 `history.py`，合法动作判断统一在 `rules.py`。后续通过实际测量评估环境、数据转换与模型计算的效率。

### 5.5 随机数管理、Deck 方法与发牌流程（已确认）

采用 Game Seed 和 Deal Seed 两级随机数管理。每场 Game 根据自身种子初始化独立的随机数生成器，为每个 Deal 依次生成独立的种子。每个 Deal 根据自己的种子初始化随机数生成器并用于洗牌。每个 Strategy 另外使用独立的随机数生成器，使策略随机决策与发牌随机过程隔离。

在固定的牌组初始顺序和发牌流程下，同一 Game Seed 可以复现发牌序列，同一 Deal Seed 可以单独复现相应 Deal 的发牌。实验记录保存 Game Seed 和各 Deal Seed，以便在相同发牌条件下比较策略及复现特定牌局。发牌随机种子及随机数生成器状态属于 Core 内部信息，已从 Observation 中排除。种子生成与实验随机种子分配见第 10 节。

| Deck 方法 | 职责 |
| --- | --- |
| `Deck.standard()` | 从固定顺序创建包含 52 张不同 Card 的标准牌组 |
| `shuffle(rng)` | 使用 Deal 传入的随机数生成器洗牌 |
| `draw()` | 取出并移除一张牌 |

每个 Deal 开始时创建独立的新 Deck，初始化本轮随机数生成器，洗牌后按座位顺序循环发牌，直到每人获得 13 张。发牌结束后 Deck 为空，所有 52 张牌分别存在四名玩家的 Hand 中。

### 5.6 Trick 与 Deal 的状态（结构和主流程已确认）

一次出牌使用不可变的 `CardPlay` Dataclass 记录，包含座位编号 `seat` 和所出的 `card`。`Trick` Dataclass 包含首出者 `leader`、按时间顺序排列的 `plays` 列表和完成后确定的 `winner`。首出花色及下一名出牌者可根据现有信息计算。每个 Deal 按顺序保存 13 个 Trick，当前未完成的 Trick 和已完成的出牌历史使用同一套记录。

`DealState` 是一轮牌局的物理状态，包含以下基本字段。

| 字段 | 含义 |
| --- | --- |
| `deal_number` | 当前 Deal 的序号 |
| `seed` | 本轮随机种子 |
| `phase` | 当前所处的主要游戏阶段 |
| `players` | 四个 PlayerState 的引用 |
| `passing` | 独立 Pass 操作的相关记录（按需） |
| `tricks` | 按时间顺序保存的 Trick 列表 |
| `result` | 结算后的 DealResult |

Pass 是一个独立操作，在发牌后、开始出牌前由规则决定是否调用。出牌阶段采用统一的动作循环，Strategy 每次根据当前 Player 可见的历史信息和 Observation 返回一张 Card，由 Deal 调度 Play 执行动作。全部 13 墩完成后，Deal 依照 RuleSet 统一计分。若所选规则允许且满足自主结算的条件，通过 Player 获取 Strategy 的结算选择并交给统一计分函数。DealResult 的核心内容是四名玩家本轮的分数变化（`score_deltas`），Game 据此更新累计分数并判断结束。实际计分采用的结算选择应纳入历史记录。

实际阶段采用 `DEALING`、`PASSING`（需要换牌时）、`READY`（等待开始出牌）、`PLAYING`、`SETTLING`、`FINISHED`。

Deal、Pass、Play 的执行关系与两次合法性校验统一收录于第 5 节的 [Infrastructure Map](Infrastructure.svg)。

### 5.7 Pass 与 Play 操作（职责及规则介入方式已确认）

Deal 负责组织完整牌局流程。Pass 和 Play 是同级的独立操作，协调可信的物理状态变更。Hand 负责增加和移除 Card 等基础操作，Trick 负责记录出牌和确定墩胜者。

**Pass** 负责一次换牌操作。四名 Player 分别完成自己的选牌，默认每人三张。Pass 收到全部选牌结果后，根据 RuleSet 和当前手牌验证数量、牌的归属、重复选择及交换方向，确定完整的交换方案，再统一向四个 Hand 调用移除和增加牌的基础方法。校验完成之前保持原手牌状态。不可变的 `PassRecord` 保存每次交换的 `deal_number`、`sender`、`receiver` 和 `cards`，以供各 Player 获取自己送出及收到的牌。

**Play** 负责一次出牌操作。每次出牌依次执行以下流程。

1. Player 使用 `get_legal_cards()` 根据 RuleSet、当前手牌及公共状态计算合法出牌集合。
2. Player 生成包含可见历史、手牌、规则及合法出牌集合的 PrivateObservation。Strategy 接收 PrivateObservation 并返回一张 Card。
3. Player 提交这张 Card，Deal 将动作交给 Play。Play 根据当前物理状态使用同一套规则判断逻辑再次校验轮次、牌的归属与合法性。
4. 合法动作由 Play 调用 Hand 移除 Card，并向 Trick 提交 CardPlay 记录。Trick 完成后确定墩胜者，Deal 根据结果推进流程。
5. 非法动作报错，游戏状态保持一致。

两项操作分别由 `passing.py` 中的 `Pass.execute(state, rules, selections)` 和 `play.py` 中的 `Play.execute(state, rules, seat, card)` 实现。

### 5.8 GameState、Game 与最终结果（结构与排名已确认）

Game 负责组织多轮 Deal，GameState Dataclass 保存一场比赛的物理状态。

| 字段 | 含义 |
| --- | --- |
| `ruleset` | 整场 Game 使用的固定规则集 |
| `seed` | Game Seed，属于内部信息 |
| `players` | 四个持续存在的 PlayerState 对象 |
| `current_deal` | 当前正在进行的 DealState |
| `deal_results` | 已完成的各轮 DealResult |
| `result` | Game 完成后的 GameResult |

四名玩家的累计分数保存于 `PlayerState.score`，由 Game 在每轮 Deal 完整结算后更新。Game 根据自身随机数生成器为新 Deal 生成 Deal Seed，组织该 Deal 完成，接收 DealResult，将四名玩家的分数变化应用一次。达到 RuleSet 的结束阈值（默认 100 分）时结束 Game，计算最终排名及全部第一名；否则组织下一轮 Deal。

`DealResult` 与 `GameResult` 为独立的 Dataclass。DealResult 保存本轮四名玩家的分数变化。GameResult 保存四名玩家的最终分数、排名、全部获胜者及完成的 Deal 数量。排名规则见 3.4 节。

已完成的 Deal 使用独立的结果数据或历史快照保存。Game 与当前 Deal 共享 PlayerState，后续 Deal 更新手牌和分数时，已完成的历史数据应维持当时的内容。历史组织及持久化原则见 5.9 节。

Deal 调用 RuleSet 的 `calculate_scores(tricks, choice=None)` 统一计分，Game 应用完整的 DealResult。

### 5.9 History 与持久化（结构及保存原则已确认）

完整游戏历史在 Game 运行期间始终保存在内存中。GameHistory 管理本场 Game 的各个 DealHistory，每个完成的 Deal 产生独立的不可变历史记录。

| 结构 | 内容 |
| --- | --- |
| `GameHistory` | 本场 Game 的全部已完成 DealHistory，结合当前活动 DealState 提供进行中的完整历史 |
| `DealHistory` | PublicDealHistory、内部 Deal Seed 及全部 PassRecord |
| `PublicDealHistory` | Deal 序号、换牌方向、完整可见 TrickRecord 及公开的 DealResult |
| `TrickRecord` | 首出玩家、按顺序排列的不可变 CardPlay 记录及墩胜者 |

```text
GameHistory
  └── DealHistory × N
        ├── PublicDealHistory
        │     ├── TrickRecord × 13
        │     └── DealResult
        └── 内部记录（Deal Seed、全部 PassRecord）
```

Core 保存完整的内部历史。生成 PrivateObservation 时，复用不可变的公共历史，并向当前玩家提供其自身可见的换牌记录。每个已完成的 Trick 生成不可变 TrickRecord，避免反复复制整场 Game 的记录。进行中的 Trick 生成与内部可变状态隔离的快照。GameState 的结果列表可使用对应 DealHistory 中的不可变 DealResult，保持同一轮结算结果一致。

当需要保存或复盘某场 Game 时，应保留完整 History、当时的 RuleSet、Game Seed 和各 Deal Seed，包括换牌及出牌历史和比赛结果。随机种子有助于复现发牌，完整行动历史能够记录具体策略产生的实际行动。`GameHistory.export_json(path)` 提供可读的 JSON 导出，Evaluation 按实验配置选择是否包含完整历史。

实验统计结果由 Evaluation 管理，模型训练数据由对应 Strategy 的训练流程管理。StrategyMemory 的具体内容由 Strategy 自行设计，可保存策略推断的信息、历史特征及模型内部状态。

### 5.10 Strategy API（决策接口及内部状态管理原则已确认）

每种 Strategy 拥有独立目录，其 `API.py` 通过统一的 `create_strategy(...)` 入口提供相应 Strategy 实例。具体策略根据需求在自身目录内实现模型、Encoder 和其它内部功能。

所有 Strategy 遵循相同的决策接口。

| API 示意 | 输入 | 输出与调用时机 |
| --- | --- | --- |
| `choose_pass(observation)` | 当前玩家在换牌时的 PrivateObservation | `tuple[Card, ...]`，由独立 Pass 操作收集并校验选牌 |
| `choose_play(observation)` | 当前玩家在出牌时的 PrivateObservation | 一张 `Card`，由 Play 校验并执行 |
| `choose_settlement(observation)` | 当前玩家在结算时的 PrivateObservation | `SettlementChoice`，在规则允许自主选择结算且满足相应条件时调用 |

SettlementChoice 表示已确认的两种合法计分选择，即自己减分、其他玩家各加分。统一计分函数负责校验并应用结算选择。策略使用自己的 PrivateObservation 决策，游戏操作和状态变更由相应 Core 模块完成。

每场 Game 为每名玩家创建独立的 Strategy 实例。策略自己管理其随机数、记忆状态、初始化及跨 Game 的模型复用。通用 API 仅包含以上三项决策接口，策略可以按需要在内部定义 Reset 等生命周期方法。策略内部使用的随机源与 Core 发牌随机源相互独立，正常随机决策与需要复现的策略随机状态由对应策略自行管理。具体工厂参数及实现细节留待各 Strategy 设计。

### 5.11 Evaluation（总体设计已确认）

Evaluation 根据实验配置创建四个 Strategy 实例，分配座位，组织 Player 通过相应策略 API 参加 Deal 或 Game，再从 Core 取得完整结果进行汇总。规则、合法动作验证和计分均使用 Core 的统一实现。

| 评价模式 | 实验方式 | 评价指标 |
| --- | --- | --- |
| Fixed Deals | 指定进行 N 次独立 Deal | 累计罚分、每轮平均罚分、策略排名及各座位表现 |
| First-to-100 | 指定进行 N 场完整 Game，按 RuleSet 的分数阈值结束每场比赛 | 第一名次数、胜率、平均名次、平均 Game 长度、最终分数及达到阈值的玩家分布 |

正式研究的主要胜负评价采用 First-to-100。Fixed Deals 可用于研究单轮决策能力，以及后续分阶段训练和实验。

胜率按获得第一名的次数除以参加的 Game 数量计算。并列第一的每名玩家均计为获胜，因此同场比赛可以有多位胜者。统计结果应能够关联具体 Strategy 及该 Strategy 参加比赛的座位。

实验中轮换四名玩家的座位，并在需要对比的比赛中使用相同的发牌种子。策略随机源由各 Strategy 独立管理，具体座位轮换顺序、重复实验次数及随机种子分配接口在实验配置设计时细化。

```text
Evaluation Config（评价模式、次数、RuleSet、四个 Strategy）
    ↓
Strategy 实例、座位分配、发牌随机种子
    ↓
通过 Player 调用 Strategy API，由 Core 执行完整 Deal / Game
    ↓
DealResult / GameResult
    ↓
汇总统计与按需导出
```

Evaluation 保存实验配置、使用的规则集、发牌随机种子、座位分配以及结果统计。比赛的完整 GameHistory 可按实验需要导出。

### 5.12 开发阶段关系

Strategy 接入与 Evaluation 实现安排在 Core 稳定之后。第一种策略采用 Random Strategy，以验证 PrivateObservation 到一张合法 Card、独立换牌选牌及适用的自主结算选择等决策接口，并使用评价系统验证四个策略能够参与完整比赛。

## 6. 设计与实施进度

| 项目 | 设计状态 | 下一步 |
| --- | --- | --- |
| 项目定位与研究目标 | 已确认 | 作为后续设计依据 |
| 默认 Hearts 规则与获胜定义 | 基本规则及三种结算模式已确认 | 默认普通规则集支持玩家自主选择，研究时可另选固定模式 |
| 扩展规则调研 | 已完成初步调研 | 确认可选规则和实现范围 |
| RuleSet 采用 JSON + Python | 已实现 | 四组不可变配置、统一规则判断、JSON 加载与校验 |
| Core、Strategies、Evaluation 职责 | 已实现 | 三个 Python 子包 |
| Card、Deck 数据结构 | 已实现 | Card 为不可变 Dataclass，Deck 封装建牌、洗牌和取牌 |
| PlayerState、Player、Hand 与策略记忆 | 已实现 | 物理状态与策略接口独立，StrategyMemory 由各 Strategy 管理 |
| 随机数与发牌 | 已实现 | Game Seed 和 Deal Seed 两级随机数，独立于策略随机数 |
| Deal 与 Trick | 已实现 | 状态、阶段转移、完整出牌循环 |
| Pass 与 Play | 已实现 | 同步换牌、两次规则校验、非法动作报错 |
| GameState、Game 与 GameResult | 已实现 | 累计分数、终止阈值、共享排名 |
| Deal 结算 | 已实现 | 三种全揽模式及独立结算决策 |
| Observation 与信息隔离 | 已实现 | 不可变公共及私有历史快照、信息隔离测试 |
| History 与持久化 | 已实现 | 内存历史及 JSON 导出 |
| Strategy API | 已实现 | 三项决策接口、策略工厂与 Random Strategy |
| Evaluation | 已实现 | 两种评价模式、配对种子和座位轮换、分策略与分座位统计、JSON 导出 |
| Core 实现与测试 | 已完成第一阶段验收 | 测试覆盖第 7 节各项验收目标 |

当前已完成 Core、Strategies、Evaluation 的第一版实现及验收。后续新增或修改的设计经确认后更新本文。

## 7. Core 第一阶段验收目标

以下是启动阶段确定的验收目标，已由 `tests/` 中的测试覆盖。

- 52 张互不重复的牌，四人各 13 张，无丢牌或重复分配。
- 随机洗牌可通过 Game Seed 或 Deal Seed 复现，策略随机操作与发牌随机过程相互独立，换牌保持四人各 13 张且方向正确。
- 合法动作准确，包括首墩、跟牌、破心和被迫出牌的例外。
- Player 计算出的合法动作集合与 Play 使用同一规则再次校验的结果一致。非法动作报错，状态保持一致。每墩胜者及下一墩首出者正确。
- 13 墩能够组成完整 Deal，普通计分及两种全揽计分正确。
- 多个 Deal 能够组成完整 Game，正确累计分数，达到阈值后选出最低分玩家及并列第一名。
- 规则集加载及校验正确，同场 Game 的所有 Deal 使用一致的配置。
- Observation 信息边界经过验证，策略仅能访问当前玩家合法可见的信息。

验收完成后，才能确认相应实现阶段完成并更新本文的进度记录。

## 8. 工程实施顺序

第一版基础设施按照以下依赖顺序完成实现和测试。

1. Card、Deck 和基础 RuleSet 配置加载。
2. Hand、PlayerState、随机数管理与发牌。
3. Pass、Trick、Play 和合法动作判断。
4. Deal 状态及计分、多轮 Game 和最终排名。
5. PublicState、PrivateObservation、History 与信息隔离验证。
6. Random Strategy 的统一 API 接入，验证完整游戏流程。
7. 按确认的两种模式实现 Evaluation，验证统计与复现能力。

## 9. 后续研究设想

以下为用户提出的研究方向及候选假设，供后续实验讨论。

### 9.1 从单轮能力逐步训练整场 Game 能力

先在 Fixed Deals 条件下学习基本换牌和出牌策略。当单轮决策能力趋于稳定后，再转向 First-to-100，研究累计分数和比赛终止条件对长期策略的影响。

可进一步尝试从已经给定四名玩家累计分数的中间局面开始训练。通过抽样不同的分数分布，让模型学习领先、落后或接近结束等情况下的决策方式。候选实验包括从模拟产生的实际 Game 中抽取中间状态，以及构造符合实验目的的初始分数局面。对真实中间状态的采样可同时保留相应的 Deal 序号和可见历史，最终仍通过完整 First-to-100 Game 检验策略表现。

### 9.2 更广泛的理论和实验方向

依据最新 `AGENTS.md` 中的项目背景，研究兴趣包括多智能体自博弈中的策略收敛、循环克制、策略退化和探索不足，以及策略池、对手选择、策略采样和历史对局信息对训练过程的影响。项目将结合博弈论、统计学、论文阅读、研究假设和实验验证，探索策略演化、自主发现、泛化能力与稳健性。具体研究路线在基础设施稳定后继续讨论。

## 10. 第一版基础设施实现记录

代码采用 Python 3.11+，依赖 Python 标准库。根目录的 `README.md` 提供运行和接入示例。

| 模块 | 实现接口及约定 |
| --- | --- |
| RuleSet | `RuleSet.standard()` 加载 `hearts/core/rulesets/standard.json`，`RuleSet.load(path)` 加载自定义 JSON，`RuleSet.from_dict(data)` 支持内存配置，`to_dict()` 导出配置 |
| Deal | `Deal(players, ruleset, seed, deal_number=1, history=())`，`run()` 完成牌局，也可分步调用 `deal_cards()`、`pass_cards()`、`start_play()`、`play_next()`、`settle()` |
| Game | `Game(strategies, ruleset, seed)`，`play_deal()` 执行一轮及累计计分，`run()` 执行直到规则阈值，`history` 提供完整已完成记录 |
| Observation | `PublicState`、`PrivateObservation`、`CardPlay`、各历史记录为不可变 Dataclass，内部序列使用 tuple。Player 可获得当前手牌、合法动作、公开历史以及本人参与的换牌历史 |
| Strategy | 每个策略目录中的 `API.py` 提供工厂。Evaluation 使用 `create_strategy(seed=..., **parameters)`，同一策略在不同座位创建独立实例 |
| Evaluation | `EvaluationConfig(mode, count, strategies, seed, ruleset, save_history)`，`StrategySpec(name, factory, parameters)`，`Evaluation(config).run()` 返回实验结果 |
| 终端显示 | `hearts/evaluation/display.py` 实现实时展示，`--display all` 表示全局视角，`--display seat0` 至 `seat3` 表示固定座位的合法可见视角，`--step` 支持分步观察 |
| 持久化 | `GameHistory.export_json(path)` 和 `EvaluationResult.export_json(path)` 导出 JSON，其中实验结果同时保留完整 RuleSet、各试验种子、座位分配及统计。配置 `save_history=True` 时包含完整牌局历史 |

Deal 的实际阶段依次包含 `DEALING`、`PASSING`（适用时）、`READY`、`PLAYING`、`SETTLING`、`FINISHED`。Game RNG 生成 64 位 Deal Seed，Deal 使用独立 RNG 洗牌。策略的随机种子由各自工厂接收。Evaluation 为发牌和策略种子分别使用独立 RNG。

Evaluation 每四次试验构成一组，组内使用相同的 Game Seed，并将四个策略轮换至四个座位。每场 Game 或独立 Deal 均重新创建策略实例。`count` 表示实际试验数，最后不足四次的组照常执行。Fixed Deals 每次以零分和空历史开始，组间依次轮换换牌方向；First-to-100 逐场按 RuleSet 阈值结束。Statistics 包含每个策略的总体表现和各座位表现。

实时显示通过 `DealObserver` 在发牌、换牌、出牌和结算后接收不可变公共状态及指定座位的 PrivateObservation。全局视角接收四个座位的观察，固定座位视角只接收该座位的观察。显示方式及暂停操作独立于规则、游戏状态和策略随机数。终端命令及示例见仓库根目录的 README。

RuleSet 的当前实现覆盖已经确认的默认规则、换牌设置、首墩和破心选项、牌的基础分值与三种全揽模式，以及 Game 阈值。其他候选规则变体及模型训练接口仍按后续研究讨论确立。
