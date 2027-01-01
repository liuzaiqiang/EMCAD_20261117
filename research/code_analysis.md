# 基线代码与数据流

分析对象为仓库分支 `261216_baseline_supportDdxx` 的提交 `2a60ab7c61231c41ad9aeb2729c32005c5d0f980`。本次核对了远程 SHA 和本地干净的 qa-baseline，工作区顶层含既有未跟踪实验材料，另建独立副本。基线提交保留周期性完整断点的原子覆盖策略。复用 261230 系列研究接口，替换候选算子与研究内容。单卡优先设 N_GPU=1，先检查 CUDA_DEVICE 和批量显存预算。

## 模型调用链

`lib/networks.py` 的 `EMCADNet` 把一通道影像经 1×1 Conv、BN、ReLU 映射为三通道。RGB 直接进入 PVTv2 或 ResNet。编码器输出 `x1…x4`。PVTv2-B2 的通道依次为 64、128、320、512，分辨率依次为输入的 1/4、1/8、1/16、1/32。B0 通道改为 32、64、160、256。ResNet 使用其实际分级通道。EMCAD 以 x4 为输入，先后用 CAB、SAB、MSCB 得到 d4，然后 EUCB ×2、LGAG 筛选同尺度跳连、逐元素相加、CAB/SAB/MSCB，重复三次得到 d3、d2、d1。代码中可直接定位 MSDC、MSCB、MSCAM 的组合、EUCB、LGAG、CAB、SAB，没有名为 MSRF 的独立解码模块。EUCB 的固定倍率和四头插值都继承了输入尺寸约束，常规使用可被 32 整除的图像高宽。

模型返回 p4、p3、p2、p1 四个全分辨率 logits。四个头都是 1×1 Conv，原始双线性插值倍率分别为 32、16、8、4。推理使用末级 p1。训练根据监督配置使用末头、深监督或输出组合。插入点和维度见 [架构](architecture_overview.md)。

## 数据与入口

| 系列 | 数据集 | 训练 / 测试入口 | 训练和验证协议 |
| --- | --- | --- | --- |
| Synapse | Synapse | `train_synapse.py → trainer.py` / `test_synapse.py` | 训练切片 NPZ，测试按列表读取 H5 体数据；9 类；训练旋转翻转和缩放；CE/Dice，默认权重 0.3/0.7；AdamW、原配置 LR 策略；验证 Dice 和表面距离，保留 Top-N |
| ACDC | ACDC | `train_acdc.py` / `test_acdc.py` | 训练切片，验证测试用独立列表及体数据；4 类；旋转翻转和缩放；CE/Dice，默认权重 0.3/0.7；AdamW，默认恒定 LR；逐病例和逐器官评估 |
| Polyp | BKAI、ClinicDB、ColonDB、ETIS、Kvasir | `train_polyp.py` / `test_polyp.py` | 按 `target/<数据集>/<划分>/{images,masks}` 读取；单前景 logit；结构加权 BCE + IoU；数据增强、多尺度训练、病灶阈值走原参数；Dice、IoU 等，开启 surface 时计算 HD95/ASD |
| ISIC | ISIC2017、ISIC2018 | `train_isic.py` / `test_isic.py` | 复用二分类主体；保留划分 manifest、summary、数据泄漏检查和阈值恢复 |
| BUSI | BUSI | `train_busi.py` / `test_busi.py` | 复用二分类主体；保留患者 / 图像划分约束与规范清单指纹 |
| Cell | DSB18、EM | `start_train_cell.sh` / `start_test_cell.sh` 委托 Polyp | 一份 launcher 用 DATASET_NAME 选择；DSB18 实例掩膜合并，EM 配对单掩膜；默认固定输入尺度 |

二分类训练及 ACDC 都经自己的共享工厂，Synapse 经显式模型构造。权重策略分三类。PVT 初始化从 `PRETRAINED_DIR/<encoder>.pth` 读取骨干权重，ResNet 走原有 Torch model zoo。推理加载同目录 `config.json` 和单个权重文件，原始形状和严格载入约束继续生效。续训读取 `resume_latest.pth` 的模型、优化器、调度器、scaler、随机状态、DataLoader 签名和选模记录，恢复后写新目录。单权重测试和完整续训使用不同入口。

原 launcher 保留每个系列的超参数默认值。日志记录启动参数，训练目录写 `config.json`、各系列的验证记录和模型复杂度报告。Synapse 的候选筛选、阈值、保留数与 Top-N CSV/JSONL/manifest 属于原训练器，研究分支直接使用。作者复杂度函数沿用 `utils/utils.py::cal_params_flops`，以 CUDA 三通道方形输入交给 THOP。

验证环境为 Windows，RTX 3060 Laptop 6 GiB，Python 3.10.19，PyTorch 1.11.0+cu113，CUDA 11.3，timm 0.6.12。正式 Linux 运行要使用匹配的 `requirements.txt` 和项目原安装脚本。尤其应确认 NumPy 版本与 MedPy 兼容。
