# EMCAD 断点续训（全部训练入口）

- 所有训练、验证、文件名及日志的 Epoch 使用 1 起始；恢复第 E 轮结束的检查点后从 E+1 开始。
- Python 参数：`--resume_enabled 0|1`，Shell：`RESUME_ENABLED=0|1`，默认 1（保持原行为）。0 时不生成完整续训检查点/快照，即使最终轮也不保存；不允许同时指定 RESUME_FROM。原 best/Top-N/最终纯权重照常保存。旧版完整续训文件仍兼容。
- Python 参数：`--resume_save_every N`，正整数。Shell：`RESUME_SAVE_EVERY=N`。不传则为 `max(1, max_epochs // 4)`，启用时最终轮无条件保存。比如 300 -> 75，150 -> 37（37/74/111/148/150）。
- 每个独立实验正常只保留一个 `resume_latest.pth` 完整训练检查点，新文件成功落盘后原子替换旧文件；另有匹配的 `resume_snapshots/` 历史最佳权重/Top-N/CSV 快照。两者必须一起保留和迁移。没有保存过的进度（包括首次保存前）无法恢复。崩溃在保存过程中时，已经成功发布的前一个检查点仍可用（文件系统和存储设备正常的前提）。
- 保留原 `best.pth`、Synapse Top-N 和最终权重的裸 state_dict 格式，原测试命令不变。不要把 resume_latest.pth 当作测试权重。
- 完整状态包含模型/BN、optimizer、scheduler（存在时）、AMP GradScaler（存在时）、已完成 epoch、全局步数、配置、Python/NumPy/Torch CPU/CUDA RNG、DataLoader generator、最优分数和 Synapse Top-N/历史评估计时等。保留断点处的 best/Top-N 文件和 CSV/JSON 历史，避免后续未提交 epoch 的记录污染续训。
- 只加载自己生成的可信检查点。严格校验训练参数、随机种子、数据划分清单/加载器身份。保持原总轮数、训练参数、数据集、数据路径和可见设备数量；可修改保存间隔与输出目录。不同硬件/软件环境、非确定性算子仍不保证位级复现。启用续训时，二分类训练/验证 DataLoader 不使用 persistent workers，从而使 epoch 边界可恢复；关闭时恢复原有 worker 策略（num_workers > 0 时持久化），测试默认配置不变。开关变化可能改变二分类的数据随机序列。
- 续训创建新实验目录，避免覆盖原始实验日志及后续（未保存）指标。新目录复制断点时的历史指标和权重，TensorBoard/文本日志从续训开始独立记录，原始目录保留。新检查点在下一个保存轮生成；此前若再次中断仍可使用原检查点。新目录首次成功保存完整状态后，仅清理本次实际恢复的、未发生变化的原目录 `resume_latest.pth` 及对应快照；原目录的普通 best/Top-N 权重、日志、CSV 等不删除。改名的检查点副本、其他独立实验、已被更新的源检查点不自动清理。Linux 下检查点发布和跨目录清理使用文件锁；不支持该锁的平台保守跳过跨目录删除。请勿让多个训练进程同时写同一个实验目录；清理失败会记录警告并保留新检查点。完成总轮数的检查点不能继续同一训练计划。

## 保存耗时日志

每次实际保存时输出 `RESUME_SAVE_START`，成功后输出 `RESUME_SAVED epoch=... global_step=... elapsed_seconds=... path=...`。`elapsed_seconds` 是从保存开始到清理旧快照结束的实际墙钟秒数（含 TensorBoard flush、历史快照、状态收集、GPU 张量序列化、磁盘 fsync/原子替换与清理），不包含本轮正常训练/验证、原有 best/Top-N 保存或 worker 重启的时间。关闭时不输出保存耗时，只记录 `RESUME_CONFIG enabled=0`。旧文件原子替换输出 `RESUME_OLD_CHECKPOINT_REPLACED`，跨目录旧断点删除输出 `RESUME_OLD_CHECKPOINT_REMOVED`，对应旧快照删除输出 `RESUME_OLD_SNAPSHOT_REMOVED`；安全检查未通过或清理失败会输出 `RESUME_CLEANUP_SKIPPED` / `RESUME_CLEANUP_FAILED`。清理耗时包含在保存总耗时中。

## Shell

正常训练（以下示例需使用实际 Conda、GPU 和数据路径设置）：

```bash
RESUME_ENABLED=1 MAX_EPOCHS=300 RESUME_SAVE_EVERY=20 bash sh/run_seed_queue.sh synapse 2222 3407 5678
```

关闭完整续训保存：

```bash
RESUME_ENABLED=0 MAX_EPOCHS=300 bash sh/run_seed_queue.sh synapse 2222 3407 5678
```

假设 seed=2222 已经完成，3407 中断，最新检查点保存于第 160 轮：

```bash
MAX_EPOCHS=300 RESUME_SAVE_EVERY=20 \
RESUME_FROM="/absolute/path/to/seed_3407/run/resume_latest.pth" \
bash sh/run_seed_queue.sh synapse 3407 5678
```

将原命令中其他显式训练超参数保持一致。RESUME_FROM 只应用于队列第一个 seed；随后 seed 独立从 1 开始，不会复用检查点。队列不自动判断哪些种子已经完成，需要列出中断的 seed 和尚未完成的 seed。支持 synapse、acdc、polyp、isic、busi、cell（DSB18/EM）。原 `CHECKPOINT` 参数仍为仅加载权重，不可与 RESUME_FROM 同时使用。

单 seed 可用原 start_train_*.sh，设置相同的 RESUME_FROM 和原 SEED。训练日志会输出 RESUME_SAVED / RESUME_LOADED 及 RESUME_CHECKPOINT 路径。

## Python regression

```bash
python -m pytest -q tests/test_resume_training.py
```
