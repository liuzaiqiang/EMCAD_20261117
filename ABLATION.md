# PCDS · 渐进式组合深监督

以末轮选点上的真实标签误差为依据，仅在最终头相对前三头均值有净改善时，将部分组合监督转移给最终头。参数为末轮转移比例上限。关闭点细化时用全图。 MECHANISM_STRENGTH 默认 0.15，范围 (0, 1]。仅在 MECHANISM_ENABLED=1 时读取。
可独立关闭任一原模块。
PCDS 必须使用多头监督，不能用 last_layer。
不新增推理网络参数。关闭时运行原训练计算路径，config.json 增加开关记录。
实验性设计，未在真实数据上测定效果。源提交 fc9082fd12060ef6a6fff9117115d20c8091913f。

在仓库根目录执行。训练和测试均后台启动。队列按顺序等待每个种子，默认失败停止。
训练开关以命令环境变量为准。通过 experiment.sh 启动时也可以直接调整该文件中的默认开关。
训练日志检查 MECHANISM 和 RESEARCH_FLAGS。测试请保留与权重配套的 config.json。

```bash
export CONDA_BASE=/home/lzq/lzqEnvs/miniconda3
export CONDA_ENV_PREFIX="$CONDA_BASE/envs/sld_emcad"
export CUDA_DEVICE=0
DYSAMPLE_ENABLED=1 POINTREND_ENABLED=1 MECHANISM_ENABLED=1 MECHANISM_STRENGTH=0.15 bash sh/experiment.sh train synapse 2222 3407 5678
# 等上一个队列结束后再做对照
DYSAMPLE_ENABLED=1 POINTREND_ENABLED=1 MECHANISM_ENABLED=0 bash sh/experiment.sh train synapse 2222 3407 5678
bash sh/experiment.sh test synapse /absolute/path/best.pth
DATASET_NAME=ColonDB MECHANISM_ENABLED=1 bash sh/experiment.sh train polyp 2222 3407
DATASET_NAME=ColonDB bash sh/experiment.sh test polyp /absolute/path/best.pth
```

训练与测试共用组名 synapse / acdc / polyp / busi / isic / cell。子集通过 DATASET_NAME 指定。
沿用原启动器的路径、预训练权重、数据划分和超参覆盖。若改动仓库目录层级，确认数据路径。
不同实验用独立工作目录，避免队列运行期间切换分支。用 python tests/check_mechanism.py 进行 CPU 冒烟检查。

## 版本 2（开启时 config.json 保存 mechanism_revision=2）

旧版 c2b98d4 仅按时间线性转移。新版计算逐位置 Brier 误差差值 d = 前三头平均误差 − 最终头误差，每图门值为正部 mean(d) / (mean(abs(d)) + 0.01)，先截负再按批平均。转移比例 = 强度 × 训练进度 × 门值。门值停止梯度。组数 K 不变，总系数仍为 K，原始点损失另算。首轮或单轮训练进度为 0。

相关工作：3D deeply supervised network for automated segmentation of volumetric medical images (https://openreview.net/pdf?id=SylkRYqvgE)。选点参考 PointRend (https://arxiv.org/abs/1912.08193)。这些来源已有监督或选点思想，新增规则为待验证的实验假设。旧版与新版结果请分开记录。

运行 python tests/check_revision.py 验证机制边界条件。
