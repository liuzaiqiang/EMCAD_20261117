# 实现与验证记录

## 文件

- 新增 `lib/replacement_upsampling.py`、`lib/replacement_skip.py`，分别定义两个替换插槽的候选机制。
- 新增 `lib/replacement_options.py`（参数解析、配置回读及工厂）与 `lib/replacement_pair.py`（各分支固定机制）；修改 `lib/decoders.py`、`lib/networks.py` 的构造接口和 `lib/experiment_paths.py` 的消融目录标识。
- 修改 `train_{synapse,acdc,polyp}.py`、`test_{synapse,acdc,polyp}.py` 和 `utils/{acdc,polyp}_utils.py`。BUSI/ISIC 通过已有二分类核心入口接入，Cell 通过原 shell 转发接入。
- 新增 `sh/replacement_options.sh`；修改 `sh/start_{train,test}_{synapse,acdc,polyp,busi,isic}.sh`。直接启动可等待并传播子进程退出状态，种子队列继续等待各自 PID。
- 新增 `tests/test_emcad_replacements.py` 与本研究目录的分析、实验、配置说明和记录模板。

## 运行

```bash
python -m pytest -q tests
```

训练和单权重测试的六类入口见 [ablation_commands.md](ablation_commands.md)。当两项关闭时，默认工厂仍是原 `EUCB` 与 `LGAG`，并且不在基线 JSON 或完整 checkpoint 中加入研究配置字段。开启后在配置、日志和运行目录记录实际方法与参数，测试会比对权重配套配置中的方法身份。原断点续训状态校验、Synapse Top-N、优化器、选模准则和作者统计代码保持基线实现。

## 口径和限制

- 当前环境使用独立 CPU 虚拟环境，Python 3.12、PyTorch 2.5.1+cpu、torchvision 0.20.1+cpu、timm 0.9.16、Albumentations 1.1.0。基线 timm 0.6.12 在这台 Python 3.12 机器遇到上游 dataclasses 导入错误，CPU 验证环境单独选择兼容版，仓库依赖声明没有调整。
- 作者口径 `utils/utils.py:cal_params_flops` 需要 CUDA，CPU 时沿用基线的 unavailable 状态。未用替代 profiler 数字填表。动态访存和函数式重排、逐元素计算可能未被作者 THOP 完整计入。
- 工作区没有私有 12 数据集、训练集划分或正式 ImageNet 权重，也没有 CUDA。正式训练、GPU AMP 行为、作者计算量、数据上的 Dice 和 HD95 效果都待实测。

## 实测证据

- 原基线独立检出 `2a60ab7` 后与双关路径分别初始化。同一随机种子、B0、9 输出类别、64×96 单通道输入，三项 SHA-256 匹配：完整权重及 buffers `519a4f239a214e58193a76a1bfa9a4749e95e10dac0e87f11052c86c941e4042`，四个输出 `e509c091cd47ce99fde9f10e0cb2959cb70b201215a359174e4efcc0f9ab523c`，RNG `09db6f4aeed1de5a24c47fc32a7339b3bf02063be97343a268b1bbb1d242f96b`。
- `git diff --check`、Python 编译和全体 `sh/` 脚本的 `bash -n` 通过。
- `python -m pytest -q tests` 共 61 项通过。新增测试覆盖九种候选模块的不同空间尺寸、参数梯度、有限值与状态加载；PVTv2-B0/ResNet18 的四种开关；20 个固定候选配对的整网前向；联合模型一次 AdamW 更新和生产续训函数保存、恢复后验证输出一致。回归套件包含原作者统计接口和表面距离的现有检查。
- 训练、测试十个 Python 入口均能解析两个开关，Cell 的两个 shell 入口沿用 Polyp 转发。独立 shell 预检通过四种模式并拒绝非法开关。原 `test_topn_port.py` 的 300 轮候选板模拟通过。
- 合成 ClinicDB 在隔离目录使用 PVTv2-B0、64×64、两图 batch，联合开启 `centerphase` 与 `signagree`。原 `run_seed_queue.sh` 串行完成 2222 与 3407 两个 seed。每个 seed 完成一步优化及验证，并写出 `best.pth`、`resume_latest.pth` 和模块配置。
- `bash sh/start_test_polyp.sh` 在隔离目录成功用训练产出的 `best.pth` 做单次合成测试并写指标 CSV。显式以 `use_module1=0` 选择联合权重时，预检拒绝结构冲突并返回 2。第一次单权重测试因临时存储耗尽退出，在释放本次下载产生的临时空间后以全新测试目录重试成功。
- 最终研究模块测试 `python -m pytest -q tests/test_emcad_replacements.py` 共 49 项通过。实际指标仅用于确认合成链路运行，结果表留空等待正式数据。
