# 鸿睿 V1.0 与 V1.1 研究导读

**如果两张牌的整场夺冠估值只差 0.008 个百分点，值得为了更少见的走法放弃估值最高的牌吗？** 这是两版鸿睿的主要分歧。V1.0 只在最高估值的动作之间偏好少见的牌。V1.1 还允许少数估值略低的牌参与抽样，并记录整场花掉的估值差。

两版共用同一组 512 个线性参数和同一套搜索。想看一手牌是怎样选出来的，先跑下方的同局面对照。想复核强化学习过程，直接读[三阶段训练记录](../../../Research/Experiments/2027-01-02-hongrui.md)。新增的八个系数和筛选条件见 [V1.1](../retard_v1_1/README.md)。

## 从仓库根目录运行

需要 Python 3.11 及以上、NumPy 和支持 C++17 的 GCC 或 Clang。Windows 使用 MinGW-w64。默认调用 `g++`，也可将 `CXX` 设为编译器可执行文件的路径。在可写的源码副本中执行以下命令。

```sh
python -m pip install -e ".[play]"
python -m hearts.strategies.retard.prepare
```

编译只做一次。更改 [search.cpp](search.cpp) 后须重新编译并重启 Python 进程。搜索库写在本地 `results/`，模型直接读取 [frozen/terminal.npz](frozen/terminal.npz)。准备过程不训练模型。两版使用标准四人规则和 100 分终局，通过 Python 的 `StrategySpec` 调用。每席每场各建一个实例，整场复用。

下面以同一副牌轮换四个座次。为快速检查接入，每次只采样 24 组暗牌。将两个 `worlds` 恢复为 384、模式改为 `FIRST_TO_100` 可以测整场。增加场数时建议按四场一组轮座。

```python
from hearts.evaluation.evaluation import Evaluation, EvaluationConfig, EvaluationMode, StrategySpec
from hearts.strategies.retard.API import create_strategy as v10
from hearts.strategies.retard_v1_1.API import create_strategy as v11
from hearts.strategies.win7.API import create_strategy as win7

players = (
    StrategySpec("Hongrui 1.0", v10, {"worlds": 24}),
    StrategySpec("Hongrui 1.1", v11, {"worlds": 24}),
    StrategySpec("Win7 A", win7),
    StrategySpec("Win7 B", win7),
)
config = EvaluationConfig(EvaluationMode.FIXED_DEALS, 4, players, seed=42)
result = Evaluation(config).run()
for t in result.trials:
    print(t.strategy_slots_by_seat, t.scores)
```

每行依次是按座位排列的策略编号和该副罚分。第一行在本次 Windows 环境中为 `(0, 1, 2, 3) (2, 1, 5, 18)`。固定副数模式用于检查换牌和出牌，不能给出 100 分赛制的胜率。

## 同一次搜索，两种决策

下面让 V1.1 实际出牌，再将它当时看到的同一份估值和参考概率交给 V1.0 的 `champion_policy`。这样两种选法面对相同手牌、历史和模拟样本。示例只打印 V1.1 选中但 V1.0 不会选的动作所在的墩。

```python
from hearts.core.game import Game
from hearts.core.rules import RuleSet
from hearts.strategies.retard.API import champion_policy, create_strategy as v10
from hearts.strategies.retard_v1_1.API import Style
from hearts.strategies.rubis_v1.memory import CARDS
from hearts.strategies.win7.API import create_strategy as win7

class Inspect(Style):
    def select(self, obs, actions, passing):
        move = super().select(obs, actions, passing)
        if not passing:
            masks, q, rel, p11, j = self.last
            p10, _ = champion_policy(q, self.reference, self.temp)
            if p10[j] == 0:
                print("trick", len(obs.public.tricks), "budget", self.budget)
                for k, mask in enumerate(masks):
                    card = CARDS[int(mask).bit_length() - 1]
                    print(card, q[k], self.reference[k], p10[k], p11[k], k == j)
        return move

game = Game([v10(seed=111), Inspect(seed=222), win7(seed=333), win7(seed=444)],
            RuleSet.standard(), seed=42)
game.play_deal()
```

输出列依次是牌、估计第一份额、参考概率、V1.0 选择概率、V1.1 选择概率和是否选中。在 Windows、MinGW-w64 GCC 8.1、默认 384 组暗牌下，第一副第七墩有七张合法牌，其中两张获得正的 V1.1 概率。

| 牌 | 估计第一份额 | 参考概率 | V1.0 | V1.1 |
| --- | ---: | ---: | ---: | ---: |
| ♦6 | 29.9642% | 66.47% | 100% | 7.29% |
| ♦7 | 29.9561% | 29.14% | 0% | 92.71% |

V1.1 选了 ♦7。估值差约为 0.00008138，整场剩余额度由 0.015 变成 0.01491862。这个例子展示了概率分布如何变化。它没有重放打出 ♦6 的后续牌局，无法据此判断哪张牌实际更好。不同编译器和标准库的洗牌实现可能使固定种子的样例不同。

## 从观察到估值

1. [API.py](API.py) 的 `Paths.evaluate` 用本座的 `PrivateObservation` 更新 [DealMemory](../rubis_v1/memory.py)。[采样器](../rubis_v1/sampling.py) 按剩余手牌张数、已知传牌和缺门等硬约束，均匀抽取可行暗牌分配。它没有根据对方出牌风格调整分配概率。
2. 出牌时比较所有合法动作。换牌时先生成 96 个三张牌提案，按出现顺序去重，最多比较 32 组。强制出牌直接返回。换牌和射月结算两版共用。
3. [搜索内核](search.cpp) 的 `Scenario` 给各候选复用暗牌、续打策略和随机数，打完当前副。每个模拟座位只按自己的手牌和公开局面选牌。本座后续使用微调策略，另外三家使用参考策略。模拟对手是近似模型。
4. 若本副已结束比赛，直接按最低分平分第一份额。否则 `Future` 从预先生成的 96 条共享未来轨迹中为每组暗牌取 16 条，接着算到 100 分终局。384 × 16 次估值共享样本，不能当成 6,144 场独立比赛。
5. `self.last` 保存动作位掩码、整场第一份额均值、当副相对得分均值、抽样分布和选中下标。相对得分是四席平均新增罚分减本座新增罚分。牌的位序是梅花、方块、红桃、黑桃，每门从 2 到 A。强制出牌时 `last` 为 `None`。

V1.0 保留与最高估值相差不超过 $10^{-12}$ 的动作，在其中按 $\exp(1.5r/0.12)$ 加权抽样。$r$ 是训练记录中的罕见度。这里的 1.5 是推理偏好强度，0.12 是温度。若射月后给其他三家各加 26 分能立即以第一或并列第一结束比赛，鸿睿选择加分，否则自己减 26 分。

## 模型数据与边界

[权重来源](frozen/provenance.json) 记录原始训练快照和当前精简文件的 SHA-256。保留的 `weights`、`reference` 均为形状 `(4, 64)` 的 float64 数组，分别对应微调和基础参考策略。每行按传牌、领牌、跟牌、垫牌分成四段，每段 16 个系数。特征顺序由 `describe` 定义。V1.1 还会校验这份基础快照的摘要。

研究时可先记录 `q` 的第一、第二名差值，再用多个随机种子重复估值。若差值经常换符号，单次搜索的排名不足以支持某张牌稳定占优的结论。
