<div align="center">

<a href="https://wade-eda.pages.dev/"><img src="https://wade-eda.pages.dev/assets/wordmark.svg" alt="WADE" width="300"></a>
<p><strong>Learning User Intent for Interactive Data Exploration</strong></p>

**[Visit the Project Website ↗](https://wade-eda.pages.dev/)**

[Method](#method) · [Results](#results) · [Model Weights](#weights) · [Reproduce](#setup)

</div>

Two agents can explore the same galaxy table and uncover different insights. **WADE learns which exploration trajectories experts prefer** and uses that signal to refine both a PPO policy and a Qwen language model.

<a name="method"></a>
## 🧭 Method

```mermaid
flowchart TD
    A["Paired Galaxy exploration trajectories"] --> B["Expert preferences"]
    B --> C["Fit a trajectory reward"]
    C --> D["Terminal reward + stepwise feedback"]
    D --> E["RL: refine PPO"]
    D --> F["LLM: refine Qwen with GRPO + LoRA"]
    classDef data fill:#dbf3e8,stroke:#267055,color:#153d30
    classDef feedback fill:#e9e2f7,stroke:#725599,color:#33244d
    classDef agent fill:#fff0c6,stroke:#9b772d,color:#47340d
    class A,B data
    class C,D feedback
    class E,F agent
```

Both agents start with feedback fitted before training. **At the midpoint**, a fresh set of expert comparisons updates the feedback used in the second half.

**AEWO handles execution, not reward learning.** It shares database work across concurrent exploration queries, reducing the number of physical scans needed to execute the same trajectories.

<a name="results"></a>
## 📊 Results

**Insight discovery on SDSS Galaxy.** Recall@20 measures insight recovery over 20 exploration decisions. Compare each refined agent with its own baseline: PPO uses 20 sessions per seed across five seeds; Qwen uses 50 matched sessions.

| Agent | Baseline Recall@20 | With WADE |
|:--|--:|--:|
| [RL · PPO](trajectory-data/rl-trajectories_insights.md) | 4.67% | **9.67%** |
| [LLM · Qwen3.5-9B](trajectory-data/llm-trajectories_insights.md) | 18.67% (frozen) | **24.33%** |

**Shared execution on matched trajectories.** Each cell shows **mean time over three runs / physical scans**. AEWO recorded the shortest time and the fewest scans at every tested concurrency.

| Method | 4 concurrent | 8 concurrent | 12 concurrent |
|:--|--:|--:|--:|
| Independent execution | 11.36 s / 1,000 | 11.57 s / 1,000 | 11.64 s / 1,000 |
| Exact-result caching | 5.16 s / 485 | 5.29 s / 485 | 5.89 s / 485 |
| **AEWO** | **2.78 s / 316** | **2.84 s / 309** | **2.80 s / 309** |

[Execution ablation archive](evaluation/aewo-execution-ablation.zip) · [Reward ablations](trajectory-data/reward-ablation-trajectories_insights.md) · [Galaxy distribution shift](trajectory-data/galaxy-distribution-shift-scores.md)

<a name="weights"></a>
## 📦 Model Weights

| Agent | Artifact | How to use it |
|:--|:--|:--|
| **RL · PPO** | [PPO policies (.zip)](weights/WADE-RL-EDA-PPO-weights-only.zip) | Load the `policy.pth` for the desired training seed (0–4). |
| **LLM · Qwen3.5-9B** | [LoRA adapter (.tar.gz)](weights/WADE-LLM-EDA-GRPO-LoRA-weights-only.tar.gz) | Load the adapter on the [pinned base model](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). Base weights are not included. |

<a name="setup"></a>
## 🛠️ Setup

From the repository root, use Python 3.11 or 3.12 and Bash (Git Bash on Windows):

```bash
python -m pip install -e '.[dev]'
python -m pytest -q rl-agents/tests llm-agents/grpo/test_grpo.py
```

## 🌌 Galaxy Data

Restore the Galaxy table (2,616,449 rows), verify its checksum and make it available to both agents:

```bash
set -e
mkdir -p evaluation/galaxy
cat evaluation/galaxy_parts/galaxies.tar.gz.a{a,b,c,d,e,f} | tar -xz -C evaluation/galaxy
echo '4a8af7c032745039e43fd7dd3abf2720da84a021e3f81c6e67f2e0d970f2e072  evaluation/galaxy/galaxies.csv' | sha256sum -c -
for agent in rl-agents llm-agents; do
  mkdir -p "$agent/data/galaxy"
  cp -n evaluation/galaxy/galaxies.csv "$agent/data/galaxy/galaxies.csv"
done
```

## 🎯 RL Experiments

Train each policy for **204,800 interactions per seed** (seeds 0–4). PPO + WADE fits feedback before training and refreshes it at step 102,400. Each round collects 500 trajectory pairs across the five seeds. Evaluation uses 20 sessions per seed and 20 decisions per session.

Run PPO + WADE with the five-seed runner. Set `KREDA_JUDGE_API_KEY`, `JUDGE_BASE_URL` and `MAX_CALLS` (the expert call budget per round) before labeling.

```bash
run() { python rl-agents/run_five_seeds.py cpu "$@" --method ppo; }
label() { run label --round "$1" --base-url "$JUDGE_BASE_URL" --max-calls "$MAX_CALLS"; }
run prepare
label initial
run fit --round initial
run midpoint
run refresh
label refresh
run fit --round refresh
run refine
```

For plain PPO, use `run controls`. The runner also supports A2C, DQN and REINFORCE (`cpu`), and DORA and ATENA (`native`). The WADE transfer experiments use A2C, DORA and ATENA.

## 💬 LLM Experiments

Install `python -m pip install -e '.[llm]'` and download the pinned [Qwen3.5-9B base model](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). The training launchers use Ascend, CANN and `torch_npu`; mount the base model at `/model` and the restored Galaxy directory at `/galaxy`.

For GRPO + LoRA + WADE, use `llm-agents/supervision/` to prepare initial feedback, then `llm-agents/grpo/phase-one/` for groups 1–16. Collect and label midpoint pairs, then use `llm-agents/grpo/phase-two/launch.sh fit` and `train` on the staged server. Training uses rank-4 LoRA and 32 groups of four 20-decision trajectories (2,560 decisions). Final evaluation uses 50 matched sessions (`llm-agents/evaluation/final50/`).

Comparisons include frozen Qwen3.5 (0.8B, 4B and 9B), Gemma 3 4B IT, DeepAnalyze-8B and Qwen3.5-9B trained with execution feedback. Reward ablations compare fixed WADE feedback with curiosity and ATENA-style rewards.

## 🗂️ Experiment Artifacts

- **Expert review inputs:** [RL trajectories](rl-agents/main-method-expert-trajectories/) and [LLM trajectories](llm-agents/main-method-expert-trajectories/) contain the initial and midpoint pairs without labels: 500 RL pairs and 1,000 LLM pairs per round.
- **Evaluation records:** [Trajectory data](trajectory-data/) includes insight recall and Galaxy distribution-shift results.
- **Shifted Galaxy table:** [Data, sampling script and manifest](evaluation/galaxy_shift/) for a 523,290-row subset. The share of bright galaxies rises from about 50% to 75% to test frozen agents under a change in brightness distribution.
- **Execution ablation:** [Implementations, trajectories and runtimes](evaluation/aewo-execution-ablation.zip) for independent execution, exact-result caching and AEWO at concurrency 4, 8 and 12.
