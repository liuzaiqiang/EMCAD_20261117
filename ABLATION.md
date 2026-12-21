# TADS · 双时间尺度学习轨迹驱动组合监督

## 研究差异及依据

短长EMA比值与类别均衡Brier残差联合评估每头；按组合平均评分，保持最终单头权重1且其他组合权重和不变。DWA按任务历史损失比值调整，ADS按尺寸/感受野放置监督；本机制改动依据、分配粒度、预算约束。

参考工作：DWA (CVPR 2019) https://arxiv.org/abs/1803.10704; ADS https://arxiv.org/abs/2402.02649。均需在论文中正确引用。设计为可检验的候选方案，无法证明全球原创或用行数计算20%的学术创新。仅用普通密集预测、真实标签或共享编码器优化信息，不读取动态偏移、PointRend选点、细化残差或点辅助信息。源提交 fc9082fd12060ef6a6fff9117115d20c8091913f。原模型结构、原点损失及推理保持原样。无新增推理参数。启用可能影响训练后的指标，真实数据结果待验证。

## 开关

DYSAMPLE_ENABLED=1、POINTREND_ENABLED=1 为原分支默认；MECHANISM_ENABLED=0 为新机制默认。参数 MECHANISM_STRENGTH=0.25，开启时读取，范围 (0,1]。关闭时不实例化机制、不读取强度，仅记录配置。三开关可独立控制。权重配套 config.json 必须保留。训练日志查看 MECHANISM。测试机制不参与推理。

## 12个数据集后台命令

从工程原来同级路径克隆。保留原数据划分、路径、优化器和默认参数。以下每行单独执行，等一个队列结束后再在同一GPU运行下一队列。环境变量可在命令前覆盖。

```bash
export CONDA_BASE=/home/lzq/lzqEnvs/miniconda3
export CONDA_ENV_PREFIX="$CONDA_BASE/envs/sld_emcad"
export CUDA_DEVICE=0
export DYSAMPLE_ENABLED=1 POINTREND_ENABLED=1 MECHANISM_ENABLED=1
# optional: export MECHANISM_STRENGTH=0.25
bash sh/experiment.sh train synapse 2222 3407 5678
bash sh/experiment.sh train acdc 2222 3407 5678
bash sh/experiment.sh train kvasir 2222 3407 5678
bash sh/experiment.sh train clinicdb 2222 3407 5678
bash sh/experiment.sh train colondb 2222 3407 5678
bash sh/experiment.sh train etis 2222 3407 5678
bash sh/experiment.sh train bkai 2222 3407 5678
bash sh/experiment.sh train busi 2222 3407 5678
bash sh/experiment.sh train isic2017 2222 3407 5678
bash sh/experiment.sh train isic2018 2222 3407 5678
bash sh/experiment.sh train dsb18 2222 3407 5678
bash sh/experiment.sh train em 2222 3407 5678
```

ETIS、BKAI目录按上表拼写，实际文件夹名称不同可使用 DATASET_NAME=实际名称 bash sh/experiment.sh train polyp 2222 3407。ISIC 默认上4级/data/isic/target，启动器自动拼接 ISIC2017 或 ISIC2018。可用 DATA_ROOT 覆盖父目录。其他原变量如 IMG_SIZE、MAX_EPOCHS、BATCH_SIZE、BASE_LR、NUM_WORKERS、SUPERVISION、USE_PRETRAIN、N_GPU 等沿用对应启动器。本项目默认值可能不同于原论文。

```bash
# 逐条指定对应实验的权重，不共用一个权重。
bash sh/experiment.sh test synapse /path/to/synapse/best.pth
bash sh/experiment.sh test acdc /path/to/acdc/best.pth
bash sh/experiment.sh test kvasir /path/to/kvasir/best.pth
bash sh/experiment.sh test clinicdb /path/to/clinicdb/best.pth
bash sh/experiment.sh test colondb /path/to/colondb/best.pth
bash sh/experiment.sh test etis /path/to/etis/best.pth
bash sh/experiment.sh test bkai /path/to/bkai/best.pth
bash sh/experiment.sh test busi /path/to/busi/best.pth
bash sh/experiment.sh test isic2017 /path/to/isic2017/best.pth
bash sh/experiment.sh test isic2018 /path/to/isic2018/best.pth
bash sh/experiment.sh test dsb18 /path/to/dsb18/best.pth
bash sh/experiment.sh test em /path/to/em/best.pth
```

通过 tests/check_third.py 运行无预训练权重的CPU检查。真实训练、CUDA AMP、多卡以及实际指标仍需服务器实验验证。禁止以测试集反复调参，先锁定验证协议。

启用时需要多头监督（mutation/paper/deep_supervision，按原任务支持方式选择）。last_layer 不适用，显式报错。

CPU 检查：tests/check_third.py；数学检查：tests/check_math.py。
