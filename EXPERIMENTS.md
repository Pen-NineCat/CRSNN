# 化学场 RSNN 实验运行说明

设计与预先规定的验收要求见[阶段实验方案](<chemical-field-snn-experiment-plan.md>)。环境由 [pyproject.toml](<pyproject.toml>)、[.python-version](<.python-version>) 和 [uv.lock](<uv.lock>) 配置，支持 Windows x64 上的 CUDA 版 PyTorch；代码也可在这个环境中用 CPU 跑。命令从项目根目录运行。

## 技术验收和 A 预跑

```powershell
uv sync --locked --inexact --check
uv run --no-sync python -B -m unittest discover -s tests -v
uv run --no-sync python -B -m nsan.diagnostics preflight --device cpu --out results/stage-0-local
uv run --no-sync python -B -m nsan.run --stage A --profile pilot --device cuda --out results/pilot-a-local
uv run --no-sync python -B -m nsan.diagnostics a --run results/pilot-a-local --out results/pilot-a-local-diagnostics --device cpu --with-direction
```

结果目录必须是新的。同一个训练种子在各组共用拓扑、初始化和数据；数据生成器按用途分流。在确认前，`smoke` 和 `pilot` 不读取测试集。预跑只看验证集，不能用于确认效应。`--profile confirm` 默认使用 20 个不同于预跑的种子、每组 12,800 条训练试次、独立测试集；启动前应另行记录选定配置及验收门槛，不用确认测试结果回选配置。GPU 可用时默认尝试 CUDA Graph，加速执行前逐张量验证首批与 eager 路径等价；用 `--cuda-graph off` 禁用捕获。

训练目录的 `manifest.json` 包含数据和模型配置、运行选项、源码指纹与环境。每个种子和组别的目录保存 `metrics.jsonl`、结果和初始/中途/终点权重，根目录的 `summary.json` 汇总配对结果。阶段 A 的传播诊断使用相同 A1 快照、独立校准试次，比较直达、直接保留和扩散，避免把动态轨迹差异解释为教学算子的因果效应。诊断可另外记录完整 BPTT 替代梯度方向；角度对齐不等于更新幅度或任务收益。

## 复跑已锁定的正式实验

以下命令对应[确认锁定记录](<results/confirmation-lock.md>)。当前机器使用 `--device cuda`；替换为 `cpu` 也可运行，但不会承诺与 CUDA 逐位相同。输出目录须未存在；复跑可另建父目录并对应改写后续输入路径。

```powershell
uv run --no-sync python -B -m nsan.run --stage A --profile confirm --groups A0,A1,A-ret,A-scale --scale 1.4203240462719329 --input-gain 2 --lr-rec 0.003 --lr-out 0.03 --device cuda --out results/confirm-a
uv run --no-sync python -B -m nsan.run --stage A --profile pilot --groups A1 --train-trials 12800 --eval-every 1280 --input-gain 2 --lr-rec 0.003 --lr-out 0.03 --device cuda --out results/pilot-a-long-gain2-d200
uv run --no-sync python -B -m nsan.run --stage B --profile pilot --groups B1,B2,B3 --train-trials 12800 --eval-every 1280 --input-gain 2 --lr-rec 0.003 --lr-out 0.03 --device cpu --out results/pilot-b-calibration
uv run --no-sync python -B -m nsan.calibrate --run results/pilot-a-long-gain2-d200 --run results/pilot-b-calibration --device cpu --out results/bc-overrides.json --report results/bc-calibration.json
uv run --no-sync python -B -m nsan.run --stage B --profile confirm --groups A1,B1,B2,B3,B2-constant,B2-shuffled,B3-constant,B3-shuffled --condition-overrides results/bc-overrides.json --reuse-run results/confirm-a --input-gain 2 --lr-rec 0.003 --lr-out 0.03 --device cuda --out results/confirm-b
uv run --no-sync python -B -m nsan.probe --mode bf --run results/confirm-a --groups A1 --device cpu --out results/confirm-b-frozen-a1.json
uv run --no-sync python -B -m nsan.run --stage C --profile confirm --groups C-L,C-S,C-I,C-S-matched,C-I-matched --condition-overrides results/bc-overrides.json --reuse-run results/confirm-b --input-gain 2 --lr-rec 0.003 --lr-out 0.03 --device cuda --out results/confirm-c
```

`--reuse-run` 只在条件、任务、训练规模、数据种子和模型/任务/运行器源码指纹一致时复用 A1 或 B3。下列命令重建验收取证；探索性探针显式标记为 pilot，不与 20 种子的主 B-F 检验合并。

```powershell
uv run --no-sync python -B -m nsan.diagnostics preflight --input-gain 2 --device cpu --out results/stage-0-gain2
uv run --no-sync python -B -m nsan.diagnostics a --run results/pilot-a-long-gain2-d200 --with-direction --device cpu --out results/pilot-a-locked-diagnostics
uv run --no-sync python -B -m nsan.diagnostics timing --run results/pilot-a-long-gain2-d200 --device cpu --trials 64 --out results/pilot-a-timing
uv run --no-sync python -B -m nsan.diagnostics b-gate --run results/pilot-a-long-gain2-d200 --run-alt results/pilot-b-calibration --device cpu --out results/b-gates-verified
uv run --no-sync python -B -m nsan.report --run results/confirm-a --out results/confirm-a-report
uv run --no-sync python -B -m nsan.report --run results/confirm-b --out results/confirm-b-report
uv run --no-sync python -B -m nsan.report --run results/confirm-c --out results/confirm-c-report
uv run --no-sync python -B -m nsan.spatial --run results/confirm-c --trials 32 --device cpu --out results/confirm-c-spatial-verified
uv run --no-sync python -B -m nsan.probe --mode c-forward --run results/confirm-c --groups C-L,C-S --seeds '7201,7202,7203,7204,7205' --profile pilot --train-trials 400 --validation-trials 160 --eval-trials 400 --device cpu --out results/c-forward-probe.json
uv run --no-sync python -B -m nsan.probe --mode c-gate --run results/confirm-b --groups B3 --seeds '7201,7202,7203,7204,7205' --profile pilot --gate-trials 32 --bptt-trials 8 --eval-trials 128 --virtual-step --device cpu --out results/c-gate-replay.json
uv run --no-sync python -B -m nsan.verify --results results
```

## 口径

- **技术放行**：单测、稳定性预跑以及指定机制诊断通过。
- **任务放行**：A1 在预跑验证集上达到原计划区分度，且能稳定学习；不要求 A1 必须优于 A0。任一条件不满足，先诊断，不直接进入 B/C 的确认训练。
- **研究支持**：预定条件下的配对效应、区间与机制对照同时支持指定解释。单个验证集好看、预跑分数提高、或闭环总效果都不能代替这种证据。
