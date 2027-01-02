# 跨策略实验

## 实验入口

| 实验 | 采集 | 分析 | 专项 |
| --- | --- | --- | --- |
| [E03 · V1 与随机对手](E03.md) | [collect.py](e03/collect.py) | [analysis.py](e03/analysis.py) | — |
| [E04 · 四人经验博弈](E04.md) | [collect.py](e04/collect.py) | [analysis.py](e04/analysis.py) | — |
| [E05 · Win7 和 V1 对照](E05.md) | [collect.py](e05/collect.py) | [analysis.py](e05/analysis.py) | [阶段替换](e05/cross.py) · [领牌诊断](e05/diagnosis.py) |
| [E07 · 九进四初筛](e07/README.md) | [collect.py](e07/collect.py) | [analysis.py](e07/analysis.py) | [吞吐量与牌谱复核](e07/benchmark.py) · [本机接手](e07/README.md#本机终端接手) |

[E04 的对照策略](E04.md) 仅供历史实验使用。日常对局用[策略目录](../../../docs/Usage.zh-CN.md#策略对照)中的独立模块。[E06](E06.md) 保留实验条件与证据，混合策略和候选加载入口已移除。

在仓库根目录查看采集参数。

```sh
python -m hearts.evaluation.experiments.e05.collect --help
```

## 本地数据与续跑

[路径设置](paths.py)保留旧批次目录。历史结果只供读取。使用 `--output` 为新批次指定独立目录。采集器继续严格核对配置和实现版本。[只读校验](archive.py)仅接受已核对的文件清单与相同实验参数，不允许跨版本续跑。

[设计记录](Design.md) · [实验索引](../../../Research/Experiments/README.md) · [路径测试](../../../tests/test_experiment_paths.py)
