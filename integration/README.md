# 外部游戏接入 Rubis

**游戏选人菜单只读取 [strategies.json](strategies.json) 的 `strategies` 数组。** 如果你已经接入过 Rubis，保留现有的局面转换和出牌流程。把固定的对手列表换成这份清单，用 `name` 展示，用 `id` 创建实例。仓库的内部策略注册表还包含实验策略，不要直接把整张表开放给玩家。

| 字段 | 用途 |
| --- | --- |
| `schema_version` | 清单格式版本，当前为整数 `1`。增减策略无需改变此值。 |
| `interface` | 共用的 Python 输入类型和换牌、出牌、射月结算方法名。 |
| `strategies[].id` | 唯一的策略标识。用于选人请求、服务器校验和对局记录。 |
| `name`、`description` | 显示名称和玩法简介。 |
| `module`、`factory` | 本地 Python 模块路径和构造函数名。现有项目可继续用 [strategy_factory](../hearts/strategies/__init__.py) 按 ID 获取同一函数。 |

## 安装和更新

使用 Python 3.11 或更高版本。首次接入时，在游戏后端使用的 Python 环境里运行以下命令。已有仓库的项目可直接在仓库根目录执行最后一行。

```sh
git clone https://github.com/zhuiyy/Hearts.git
cd Hearts
python -m pip install -e ".[play]"
```

已接入的项目如果定期执行 `git fetch`，还要更新运行服务所用的工作区。下面的命令适用于专门跟踪 `main` 的干净副本。

```sh
git switch main
git fetch origin
git merge --ff-only origin/main
git rev-parse HEAD
```

让清单、策略代码和风险表来自同一个提交。依赖有变化时重新执行安装命令。启动新的 Python 进程加载清单并验证，再让新对局使用它。已有对局沿用原实例。研究目录中的原始牌谱和中间统计均不参与策略加载。建议把提交号和策略 ID 一起写入牌谱，便于日后复盘。

保留完整的 `hearts/` 包。V1.5 与 V1.6 都会调用冻结的 V1，依赖 [V1 风险表](../hearts/strategies/rubis_v1/results/e01_seed42/summary_001000000/) 和 [V1.5 快照](../hearts/strategies/rubis_v1_5/frozen/)。这些文件已随仓库提供，无需训练，也无需启动 Web 服务。清单位于仓库根目录下的 `integration/`，独立于 Python 包。

## 加载已发布的策略

下面的示例从仓库根目录运行。游戏在其他目录启动时，把 `manifest_path` 换成部署副本中该文件的绝对路径。客户端只需要提交策略 ID。服务器用本地清单校验 ID，拒绝未列出的策略。

```python
import json
from pathlib import Path
from hearts.strategies import strategy_factory

manifest_path = Path("integration/strategies.json")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
if manifest["schema_version"] != 1:
    raise ValueError("Unsupported strategy manifest")

catalog = {item["id"]: item for item in manifest["strategies"]}
if len(catalog) != len(manifest["strategies"]):
    raise ValueError("Duplicate strategy ID")

def create_bot(strategy_id, seed=None):
    if strategy_id not in catalog:
        raise ValueError(f"Unpublished strategy: {strategy_id}")
    item = catalog[strategy_id]
    factory = strategy_factory(strategy_id)
    if (factory.__module__, factory.__name__) != (item["module"], item["factory"]):
        raise ValueError(f"Strategy entry point mismatch: {strategy_id}")
    return factory(seed=seed)
```

每桌每个 AI 座位各创建一个实例，同一副牌内复用。实例保存自己的记牌状态和随机数状态。正式游戏可省略 `seed`，可复现实验给每个座位独立的整数种子。不要把每次轮询都当作新的决策请求。

## 接到现有牌桌

以下接口均接收该座位的 [PrivateObservation](../hearts/core/observation.py)。使用仓库的 [Deal](../hearts/core/deal.py) 时，直接用 `deal.get_observation(seat)` 获取。若已使用 `deal.run()`，引擎会自动调用策略。

| 调用时机 | 调用 | 返回给游戏的值 |
| --- | --- | --- |
| 换牌阶段，跳过不换牌的副次 | `bot.choose_pass(obs)` | 三张不同的手牌，类型为 `tuple[Card, ...]`。四家都选好后同时换牌。 |
| 轮到本座出牌 | `bot.choose_play(obs)` | 一张属于 `obs.legal_cards` 的 `Card`。 |
| 本座射月且规则允许选择结算方式 | `bot.choose_settlement(obs)` | [SettlementChoice](../hearts/core/results.py) 枚举。当前两版均选择 `subtract_self`。 |

外部引擎自行组装观察时，请按 [Player.get_observation](../hearts/core/player.py) 的格式转换游戏状态。

- 使用 [四人标准规则](../hearts/core/rules.py) `RuleSet.standard()`。座位编号为 0 到 3，下一家为 `(seat + 1) % 4`。副号从 1 开始，传牌方向依次为左、右、对家、不传。
- [Card](../hearts/core/card.py) 的花色使用 `Suit` 枚举，值为 `clubs`、`diamonds`、`hearts`、`spades`，点数为 2 到 14。黑桃 Q 对应 `Card(Suit.SPADES, 12)`。
- `obs.hand` 只含本座当前手牌。`obs.pass_history` 只含本座送出和收到的 [PassRecord](../hearts/core/history.py)。不要传入其他座位的暗牌。
- `obs.public.tricks` 按顺序包含本副全部已完成的[牌墩](../hearts/core/trick.py)及赢家。出牌时，最后一项是当前墩，赢家为 `None`，刚领牌时出牌序列为空。V1.6 用已完成的墩判断谁收了黑桃 Q 和红桃。
- 出牌时 `obs.public.current_seat == obs.seat`，阶段为 `DealPhase.PLAYING`。合法牌可由 `rules.get_legal_cards(hand, rules.play_context(tricks))` 计算。换牌和结算阶段的 `legal_cards` 为空元组。

## 验证接入

在同一 Python 进程中接着运行下面的代码。它会用清单里的策略轮流填满四个座位，按标准规则完成一副牌，检查四家的换牌和全部 52 次出牌。固定种子仅用于这次验证。

```python
from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet

ids = list(catalog)
if not ids:
    raise ValueError("No published strategies")
players = [
    Player(PlayerState(seat), create_bot(ids[seat % len(ids)], seed=100 + seat))
    for seat in range(4)
]
deal = Deal(players, RuleSet.standard(), seed=42, deal_number=1)
result = deal.run()
assert len(deal.history.passing) == 4
assert len(deal.history.public.tricks) == 13
assert all(len(trick.plays) == 4 for trick in deal.history.public.tricks)
print(result.score_deltas)
```

清单解析、入口加载或风险表校验失败时，保留上一份可用部署并报告错误。不要回退到内部策略列表。清单中移除某个 ID 时，新对局停止提供该项，旧牌谱保留原 ID 和提交号。

[发布选择记录](../Research/Discussions/2026-12-25-game-integration.md) · [V1.5 策略说明](../hearts/strategies/rubis_v1_5/README.md) · [V1.6 策略说明](../hearts/strategies/rubis_v1_6/README.md)
