# Hearts Arena

本地实验牌桌。运行真实 Core / Evaluation，而不是 JavaScript 游戏模拟器。

## 启动

在 VS Code 打开 `D:\projects\github\Hearts`（包含 `pyproject.toml`）。在该目录的 PowerShell 终端运行：

```powershell
python -m hearts.web
```

浏览器访问 `http://127.0.0.1:8765`。服务只绑定本机，按 `Ctrl+C` 停止。端口占用时使用 `python -m hearts.web --port 8766`。

可选择 Human、Random、Win7、[老衲](../strategies/learner/README.md)、Rubis V1、V1.5、[V1.6](../strategies/rubis_v1_6/README.md)、Moon、Mad Rubis V1、Greedy Rubis V1 和 Anti-Moon Rubis。各策略怎么选牌见[策略对照](../../docs/Usage.zh-CN.md#策略对照)。老衲需要 NumPy 和随包提供的模型权重。Rubis 系列需要 NumPy 和 V1 的两份风险表。若显示不可用，检查 `python -m pip install -e ".[research]"` 以及 V1 的 `results/e01_seed42/summary_001000000` 中两份 NPZ 文件。V1.5 与 V1.6 还需要 `rubis_v1_5/frozen/` 中的两张表和来源清单。Win7、Random 和 Human 不依赖额外的 Python 库。

### 可选动画依赖

仍在项目根目录运行：

```powershell
npm install --prefix hearts/web/frontend
```

这会安装 GSAP 到该前端目录。无需打包或启动另一个服务，刷新浏览器即可使用 GSAP。没有安装 GSAP 时，自动使用原生 Web Animations API；两种实现都尊重减少动态效果设置。若 npm 网络不可用，仍可直接玩。

## 使用方式

- **人机对战**：固定一个 Human 策略槽位，选择另外三个对手。每次换牌选择三张并确认；出牌时点击合法牌；射月后按 Core 规则选择结算方式。
- **AI 观战**：四个策略可独立配置。上帝视角显示所有手牌，各座位视角只展示对应玩家可见的信息；支持暂停、单步、进度条、加速或无动画。
- **对局复盘**：已完成或主动停止的记录可重新打开、切换视角。真人进行中的对局不能切换其他视角，服务端不会返回其他玩家的私有观察或自动生成的 seed。
- **单局**是 `fixed_deals` 的 count=1。固定局数按原 Evaluation 的四场一组复用牌组、轮转策略槽位；First-to-100 每场打到 100 分，按原 Evaluation 轮换。

固定局数、First-to-100 的相邻旋转试验不是独立样本；人类记忆也可能影响后续决策。若希望收集独立的自然对局，建议多次开单局并使用自动随机 seed。这是实验设计差异，不是新策略规则。

## 数据

`hearts/web/results/<session_id>.json` 是版本化记录，结束或主动停止后以原子替换保存，包括：

- `meta`：时间（UTC）、赛制、策略槽位、seed、状态。
- `events`：实际 Evaluation trial、当时座位映射、每次 Core 状态快照、公开出牌、每位玩家的真实手牌、合法动作和可见换牌记录。私有信息只在服务端保留至真人对局结束。
- `decisions`：Human 动作 ID、对应状态帧、自己的观察、备选动作、选择结果、决策时间。`decision_seconds` 是服务端从请求到收到操作的墙钟时间，包含轮询、动画及人的思考时间，不应直接当作纯思考时长。
- `summary`：完成的 Evaluation 原始结果、逐场 seed、策略 seed、座位映射、分数、排名、胜率和历史。取消或运行异常的记录可能没有完整 summary，但保留已采集的状态与人类动作。

保存目录、外部 Skill 克隆及 `node_modules/` 均由 Git 忽略；不发布原始对局或第三方 Skill 源码。保留 `package.json`，以后可正常安装依赖。强制终止 Python 或电脑断电时，尚未保存的对局可能丢失。

## 组织

- `hearts/strategies/human/API.py`：通过注入的决策提供者实现统一的 Strategy 接口，不依赖 Web。
- `hearts/web/session.py`：策略注册、Evaluation observer、阻塞式 Human 请求、事件隔离和保存。
- `hearts/web/__main__.py`：Python 标准库本地 HTTP 入口。
- `hearts/web/frontend/`：HTML / CSS / JavaScript 与可选 GSAP；只根据真实状态渲染，可接入未来策略。

新增 AI 策略时，在[共用策略目录](../strategies/__init__.py)注册模块名和显示名，在模块的 `API.py` 提供 `create_strategy`，并核对 `session.py` 的依赖检查。网页展示 Core 可观察的动作与数据。
