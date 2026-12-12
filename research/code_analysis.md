# 基线代码审计
基准：261208_baseline @ 437d6ffffa1e824b086f89b2d706467a941c7eb0。实际读取 Git 树、networks.py、decoders.py、训练/测试入口及 shell 参数链路。远端提交可读，但本执行容器无法 DNS 克隆仓库，不能检查用户本地未提交文件。
EMCADNet 支持 PVTv2 B0-B5、ResNet18/34/50/101/152；PVT-B2 224 输入的 E1/E2/E3/E4 通道 64/128/320/512，分辨率 56/28/14/7。Decoder 由 CAB/SAB/MSCB、EUCB、LGAG 和跳连加法构成。预测头为四个 1x1 Conv + 原始双线性插值。
Synapse：train_synapse.py、trainer.py、test_synapse.py；ACDC：train_acdc.py、test_acdc.py、utils/acdc_utils.py；其余二分类使用 train_polyp.py/test_polyp.py 和 utils/polyp_utils.py，BUSI/ISIC 是包装器，Cell shell 转发到 Polyp。保留数据加载、损失、优化器、默认训练超参、增强、TopN、队列和原始复杂度统计。
基线安装脚本指定 torch 2.5.1+cu121、torchvision 0.20.1+cu121、timm 0.6.12；本地独立模块测试使用 torch 2.10.0 CPU，无 GPU/真实数据/预训练。固定 2 倍 EUCB 和固定头倍率要求与原始 EMCAD 一致的可整除空间尺寸，新增模块没有固定空间尺寸。
