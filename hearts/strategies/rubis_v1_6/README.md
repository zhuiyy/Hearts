# Rubis V1.6 · 猪落定后尝试吃一分

[对战报告](Matches.md) · [研究记录](../../../Research/Experiments/2026-12-25-rubis-v16.md) · [实现](API.py) · [局面测试](../../../tests/test_rubis_v1_6.py)

V1.6 在 [V1.5](../rubis_v1_5/README.md) 的本墩评分里增加一项偏好。黑桃 Q 被一家对手收走，而且该对手独得本副所有已结算分牌时，自己恰好吃一张红桃可以阻止他射月。此时 V1.6 愿意为此多承担一点风险。换牌、余牌估值、牌位采样、后手模型和射月结算与 V1.5 相同。

## 什么时候开启

`lone_collector(obs)` 只看当前副已经结束的墩，不用全场分数和其他人手牌。每次行动重新判断，无须跨局保存开关。

| 已结算的分牌 | 决策 |
| --- | --- |
| ♠Q 未出现，或刚在本墩打出 | V1.5 |
| 本座已经吃到任何分牌，包括自己收到 ♠Q | V1.5 |
| 至少两家得过分，或全部分牌都已归属 | V1.5 |
| 只有一家对手得分且已收到 ♠Q，仍有红桃待收 | 启用恰好一分奖励 |

只有一张合法牌时直接打出，沿用原来的空评分列表。即使别人先于自己分走一张红桃，下一墩也会关闭防守。

## 如何权衡吃分和卸大牌

令 $H$ 为本座在此墩实际拿到的红桃数，输墩记零。$C$ 为本座本墩罚分，$V_E$ 是按 V1.5 余牌表估计的后续罚分。开启时选评分最小的牌，平分按原有牌序。

$$
J(a)=E[C\mid a]+V_E(a)-2P(H=1\mid a)
$$

- 在原有 256 组可行牌位中，沿用前 16 组模拟本墩后手。每个候选使用相同分配和随机种子。只统计自己赢墩且该墩恰好一张红桃的场景，未赢或拿到多张都没有奖励。最后一位直接按牌面精确计算。
- 两张候选牌的基础风险相差超过 2 分时，奖励不足以颠倒排序。打出大牌的价值通过余牌风险体现。没有单独设置必须出大牌的指令。
- [旧 Anti-Moon](../anti_moon_rubis/Design.md) 用的是至少一张红桃的概率。这里的系数 2 是延用旧版奖励强度的实验选择。原来的绝对值推导不直接适用于“恰好一张”。
- [早期草案](Design.md)讨论的整副射月概率和系数 13 没有用于当前版本。没有新增搜索层、训练或风险表。

### 两个实局

取[原 Win7 面板](../../../Research/Experiments/win7-moon-cases.md)中的前缀，固定手牌并用种子 42 从该观察开始评分。两例均在[回归测试](../../../tests/test_rubis_v1_6.py)中复现。

- [4-07-WRWR-0](../../../Research/Experiments/win7-moon-cases.md#case-4-07-wrwr-0) 第 7 墩，桌面为 ♣4、♠9、♥7。末家出 ♣3 的评分为 1.707，出 ♣5 的基础评分为 2.576。后者必拿一张红桃，奖励后为 0.576。V1.6 改出 ♣5，正式对战也重现了这个变化。
- [1-12-RWWW-2](../../../Research/Experiments/win7-moon-cases.md#case-1-12-rwww-2) 第 9 墩，桌面为 ♥10、♦8。跟 ♥J 并赢墩至少会吃两张红桃，奖励为零。V1.6 与 V1.5 都选 ♥2。旧复盘表明强行接走 3 分可以破月，这正是该简化规则的一个盲区。

## 使用

命令行和网页策略名为 `rubis_v1_6`，网页显示 Rubis V1.6。需要 NumPy 及 V1、V1.5 已冻结表。命令行沿用 `--v15-risk-directory` 切换同一快照。Python 入口为 `from hearts.strategies.rubis_v1_6.API import RubisV16`。默认 `samples=256`、`rollouts=16`。开启防守时，`last_scores` 里的 `DefenceScore.one_heart_probability` 给出每个动作恰好吃一分的概率。

```powershell
python -m hearts.evaluation --mode fixed_deals --count 1 --seed 42 --strategies rubis_v1_6 random random random
python -m unittest tests.test_rubis_v1_6 -v
```

## 复现三组对战

在仓库根目录运行，需要 NumPy 和 SciPy。程序不改动冻结源码与表。

```powershell
python -m hearts.strategies.rubis_v1_6.tournament --blocks 4 --workers 12
python -m hearts.strategies.rubis_v1_6.analysis --blocks 4
```

[对战程序](tournament.py)按发牌、阵容与轮换量独立保存到 `results/panel/`。中断后重复命令会跳过已经完成的副次。每场计算至一人达到 100 分且取得至少 12 副固定观测，整场成绩在首次达到 100 分时冻结。可用 `--opponents win7 v15 random` 的子集分别跑。

- 对 Win7，若本机有相同配置的 V1.5 原局，核实种子和传牌后只在公共历史仍相同、奖励关闭时复用旧动作，同时推进记忆和随机流。防守决策重新计算，首次偏离后全部重新决策。`--no-archive` 可禁用旧局复用。要从头重算，应另传新的 `--output` 目录，再让分析程序以 `--input` 指向该目录。
- 对 V1.5，同一副、同一次轮换中四桌换牌和各座随机种子相同。仅复用同一座位、同一出牌前缀和同一随机状态下的等价计算。开启奖励时区分两种策略。各座实际手牌、记忆和对局状态独立。
- [分析程序](analysis.py)用 Core 检查每次出牌、结算与终局，重算 Win7 和 Random 的行动，输出 `data/` 中各组的 JSON、整场 CSV 和改牌 CSV。CSV 中 R 是 V1.6，W 是该组对手。手牌编码沿用 E05，0 至 51 按梅花、方块、红桃、黑桃排列，各门从 2 到 A。改牌记录把同一观察下的基础最低分动作与最终动作并列，后续局面可能已与旧版不同。
