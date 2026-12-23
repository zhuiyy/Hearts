# Hearts

A personal research project on multi-agent learning and imperfect-information games, with four-player Hearts as the testbed. The focus is on self-play, strategy evolution, and robustness against diverse opponents.

Created and maintained by [Zhuiy](https://github.com/zhuiyy).

## Quick start

Requires Python 3.11 or later. From the repository root:

```bash
python -m pip install -e ".[research]"
python -m hearts.web
```

Open <http://127.0.0.1:8765> to play against the agents or watch their games. The current strategy pool includes Random and Rubis V1; Rubis V2 is under research.

Run a reproducible evaluation:

```bash
python -m hearts.evaluation --mode fixed_deals --count 4 --seed 42 --strategies rubis_v1 random random random
python -m unittest discover -s tests
```

See the [web guide](hearts/web/README.md), [Rubis V1](hearts/strategies/rubis_v1/V1.md), and [CLI guide (Chinese)](docs/Usage.zh-CN.md).

## Contributing

Issues and pull requests are welcome, especially on strategy design, evaluation, opponent modelling, and reproducible experiments. Please include tests or experimental evidence for changes to strategy behaviour.

If you use Hearts in research, please cite the original repository using [CITATION.cff](CITATION.cff).

[MIT License](LICENSE).
