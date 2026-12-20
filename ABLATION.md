# RMMS · 原生尺度软标签监督

对 p4、p3、p2 三个原生粗尺度头追加面积占比软标签交叉熵，三头取均值后乘以参数值。保留原有全分辨率损失。 MECHANISM_STRENGTH 默认 0.1，范围 (0, 1]。仅在 MECHANISM_ENABLED=1 时读取。
可独立关闭任一原模块。

不新增推理网络参数。关闭时运行原训练计算路径，config.json 增加开关记录。
实验性设计，未在真实数据上测定效果。源提交 fc9082fd12060ef6a6fff9117115d20c8091913f。

在仓库根目录执行。训练和测试均后台启动。队列按顺序等待每个种子，默认失败停止。
训练开关以命令环境变量为准。通过 experiment.sh 启动时也可以直接调整该文件中的默认开关。
训练日志检查 MECHANISM 和 RESEARCH_FLAGS。测试请保留与权重配套的 config.json。

```bash
export CONDA_BASE=/home/lzq/lzqEnvs/miniconda3
export CONDA_ENV_PREFIX="$CONDA_BASE/envs/sld_emcad"
export CUDA_DEVICE=0
DYSAMPLE_ENABLED=1 POINTREND_ENABLED=1 MECHANISM_ENABLED=1 MECHANISM_STRENGTH=0.1 bash sh/experiment.sh train synapse 2222 3407 5678
# 等上一个队列结束后再做对照
DYSAMPLE_ENABLED=1 POINTREND_ENABLED=1 MECHANISM_ENABLED=0 bash sh/experiment.sh train synapse 2222 3407 5678
bash sh/experiment.sh test synapse /absolute/path/best.pth
DATASET_NAME=ColonDB MECHANISM_ENABLED=1 bash sh/experiment.sh train polyp 2222 3407
DATASET_NAME=ColonDB bash sh/experiment.sh test polyp /absolute/path/best.pth
```

训练与测试共用组名 synapse / acdc / polyp / busi / isic / cell。子集通过 DATASET_NAME 指定。
沿用原启动器的路径、预训练权重、数据划分和超参覆盖。若改动仓库目录层级，确认数据路径。
不同实验用独立工作目录，避免队列运行期间切换分支。用 python tests/check_mechanism.py 进行 CPU 冒烟检查。
