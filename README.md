# Hearts

Four-player Hearts is a testbed for studying imperfect information, self-play and strategy evolution. The experiments ask how passing, card play and opponent choice affect a strategy’s performance.

Created and maintained by [Zhuiy](https://github.com/zhuiyy).

## Play or watch

From a checkout of this repository, use Python 3.11 or newer.

```bash
python -m pip install -e ".[play]"
python -m hearts.web
```

Open <http://127.0.0.1:8765>. The [web guide](hearts/web/README.md) covers human play, AI matches and replays. The repository includes the strategy tables. No training or experiment downloads are required.

## Use a strategy

Rubis V1, V1.5 and V1.6 remain available as baselines. [Mad Rubis](hearts/strategies/mad_rubis/Design.md), [Greedy Rubis](hearts/strategies/greedy_rubis/Design.md), [Anti-Moon Rubis](hearts/strategies/anti_moon_rubis/Design.md), [Moon](hearts/strategies/moon/Design.md) and [Cypher](hearts/strategies/cypher/README.md) use Rubis V1.6 as their base.

```python
from hearts.strategies import STRATEGY_LABELS, strategy_factory

print(list(STRATEGY_LABELS))
bot = strategy_factory("rubis_v1_6")(seed=42)
```

Create one instance per seat. See the [strategy catalog and Python examples](docs/Usage.zh-CN.md#策略对照) for the internal registry, including [learner](hearts/strategies/learner/README.md). External games should use the [integration guide](integration/README.md) and [published roster](integration/strategies.json), currently [Rubis V1.5](hearts/strategies/rubis_v1_5/README.md) and [Rubis V1.6](hearts/strategies/rubis_v1_6/README.md).

To compare one [Rubis V1](hearts/strategies/rubis_v1/README.md) with three random opponents on the same deal across all four seat rotations, run

```bash
python -m hearts.evaluation --mode fixed_deals --count 4 --seed 42 --strategies rubis_v1 random random random
```

## Research and development

The [research archive](Research/README.md) and [experiment index](Research/Experiments/README.md) summarize the methods, findings and limitations. Raw game logs and intermediate outputs stay local.

```bash
python -m pip install -e ".[research]"
python -m unittest discover -s tests
```

To add a strategy, see the [factory and registration guide](docs/Usage.zh-CN.md#新增策略). Issues and pull requests are welcome. Please include tests or experimental evidence for changes to strategy behaviour.

[How to cite Hearts](CITATION.cff) · [MIT License](LICENSE)
