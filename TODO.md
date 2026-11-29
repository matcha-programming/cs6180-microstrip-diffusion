# 待办清单（haoran/dev）

最后更新：2026-11-11。按执行顺序排列；规则见 [CLAUDE.md](CLAUDE.md)。

## 已完成

- [x] 写规则文件 `CLAUDE.md`（本地，尚未提交）
- [x] 本地新建分支 `haoran/dev`
- [x] 集群生成 `~/.ssh/id_ed25519_github`，配置 `~/.ssh/config`；公钥已加到 GitHub（CharlieRK），`ssh -T git@github.com` 认证成功，账号有 push 权限
- [x] 集群 clone 到 `/courses/CS6180.202710/students/lyu.haor/cs6180-microstrip-diffusion`，分支 `haoran/dev`（基于 main 0f634de）
- [x] 数据校验：`em2d_task.h5` SHA-256 = `7670297247077ee223a572b724e45236a6970a1f38da02f9a96e074ca0215af2`，与 README 一致（srun 作业 11820759）
- [x] 建环境 `/scratch/lyu.haor/envs/microstrip`：Python 3.11（conda-forge），torch 2.5.1+cu124、numpy 2.2.6（与 Round 3 provenance 一致），scipy 1.17.1、h5py 3.16.0、scikit-learn 1.9.1、matplotlib 3.11.2
- [x] CPU 节点跑 `experiments-round-3/test_round3.py`：8 个测试全部通过（20 秒）

## 进行中（11/25 更新）

- [x] **Round 3 确认训练：作业 12143806 已完成**（11/25 17:29 → 11/26 00:33，4 个任务都是 COMPLETED，每个 220,500 次更新，约 3.5 小时）
  - 4 个 run 的 config 都与冻结计划的 15 项设置一致，phase 都记为 confirm。
  - 初步汇总（我手工算的，不是 choose.py 的正式输出）：3 个 seed 的 validation MSE 均值，DDIM-20 下 cosine 为 5.98e-5 ± 2.15e-6，constant 为 6.04e-5 ± 1.17e-6，差距约 1%，小于 seed 间的标准差。screening 里看到的 4.6% 优势大部分是 seed 带来的波动。
  - 好几个 run 的最佳 epoch 是 480–500，也就是到训练结束还在改善，说明没有收敛。
  - 包装脚本：`/scratch/lyu.haor/round3/run_confirm.sbatch`；输出目录：`/scratch/lyu.haor/round3/confirm/`
  - **数据路径变了**：课程方在 11/25 把数据移到了 `/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5`（大小、日期都没变，run.py 也校验了哈希）。旧路径 `final_proj/` 已不存在，所有默认使用旧路径的脚本都要用 `--data` 覆盖。
  - **源码要用冻结版本**：最新提交 0f634de 改过 `experiments-round-3/report.py`，和 confirmation-plan 记录的哈希对不上，会导致 choose.py 拒绝结果。所以训练改在 71d47b1 的 worktree `/courses/CS6180.202710/students/lyu.haor/cs6180-r3-frozen-71d47b1` 里运行；19 个源文件的哈希已逐一核对，全部一致。之后跑 choose.py / evaluate.py 也要在这个 worktree 里。
  - 已核对：任务 0 的 config.json 与计划的 15 项设置完全一致（GPU 为 V100-SXM2-32GB）。
  - 之前失败或取消的作业：12143663（找不到数据文件，1 秒就失败）、12143724（源码哈希不一致，已取消）。
- [ ] **找队友要 seed 6180 的两个 screening run**（R3-S0-constant-seed6180、R3-S2-warmup-cosine-seed6180，需要 config.json、validation.json、best-field.pt）。它们在队友的 `/scratch/he.zit/...` 里，我们不能读别人的路径，choose.py confirm 必须用到。

## 下一步（按顺序）

1. [x] **GPU 检查**：已通过（11/25），nvidia-smi 显示 Tesla V100-SXM2-32GB，训练正常启动。：在 v100-sxm2 节点确认 `torch.cuda.is_available()` 和显卡型号。
   - 原作业 11820474 已取消（11/11）：courses-gpu 每人最多同时 2 个作业（`QOSMaxJobsPerUserLimit`），当时名额被 moe_homework 的 11819198 / 11819199 占满，时限各 8 小时。
   - 等 moe 作业让出名额后，改用 sbatch 提交，不依赖本机。**提交前先给用户看命令。**
2. [ ] **PCA-GP baseline（第 6 步）**：用 `experiments/pca_gp/run.sbatch` 提交到 CPU 分区（8 核、32G、2 小时），通过 `MICROSTRIP_PYTHON` 指定自己的环境。**提交前先给用户看命令。**
   - 结果和 `results/pca_gp/11601747/metrics.json`（test 3.67%、extrap 2.51%）对比。历史结果用的是 sklearn 1.0.2 / numpy 1.21.5，数值可能有微小差异，要如实报告。
3. [x] **Round 3 确认实验 dry-run（第 7 步）**：已完成（11/25），并已正式提交，见上面的"进行中"。：基于 `results/round3/11802771/confirmation-plan.json`，用 `run.py --phase confirm --dry-run` 生成 4 个作业（cosine 和 constant × seed 6181/6182）的命令。**只生成，不提交。**
4. [ ] **提交 Git**：把 `CLAUDE.md`、`TODO.md` 提交到 `haoran/dev`。**push 前先给用户看 diff**，不提交 `.pt`/`.npz`。集群那份随后执行 `git pull`。

## 之后（需要逐项确认）

5. [x] **提交 Round 3 确认训练**（11/25 已提交，作业 12143806）：4 个 run，每个约 3.4 个 V100 小时，上限 8 小时。
   - 受每人同时 2 个 GPU 作业的限制，最少要分两批跑，还要避开 moe 作业占用的名额。
   - 用 `sbatch --array=0-3%2`，设置环境变量 `MICROSTRIP_PYTHON`、`ROUND3_OUTPUT`（放在 `/scratch/lyu.haor/` 下）、`ROUND3_PLAN`、`ROUND3_PHASE=confirm`。
6. [ ] **确认选择**：`choose.py confirm`，用 6 个 run 目录（seed 6180 的 2 个 + 新跑的 4 个）选出最终调度和 DDIM 步数。
7. [ ] **最终评估**：`evaluate.py`，对胜出调度的 3 个 seed 分别在 test 和 test_extrap 上评估（单次采样 + 三次采样平均）；再运行 `report.py` 生成报告。
8. [ ] **整理结果**：精简后的结果、校验和、provenance（含本环境的 `pip freeze`）放到 `results/round3/`，然后提交（不含大文件）。

## 待讨论 / 备选方向（来自会议纪要 11/07 和 next-steps）

- diffusion 的 validation 曲线"平滑得可疑"：检查验证流程有没有 bug
- 换 L1 loss、调 batch size、用更小的网络
- flow matching 替代 diffusion；DDIM 增加到 100 步
- 更多数据（要先通过 Palace 求解器的保真度检查，见 `docs/next-steps-20261104.md`）
- 文档不一致：`experiments-round-3/README.md` 开头仍写着 plateau 未完成，和主 README 不符

## 注意事项

- 长任务一律用 `sbatch`（不依赖本机），短检查才用 `srun`。
- `/scratch` 可能被定期清理；环境丢了就按上面的版本重建。
