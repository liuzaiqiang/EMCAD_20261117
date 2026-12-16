# 架构总览
```
image ──(现有1->3适配器，必要时)── PVT/ResNet -> x1,x2,x3,x4
                                        x1,x2,x3 -> [module1 可选] -> x1'
x4 + skips[x3,x2,x1 或 x1'] -> 原 EMCAD (EUCB/LGAG/MSCAM 全保留)
                         -> d4,d3,d2,d1 -> 原四个 1x1 prediction heads
                         -> 原 bilinear 32/16/8/4 -> p4,p3,p2,p1
原始图像 + 原生 p1 + p1(全分辨率) -> [module2 可选] -> p1'
return [p4,p3,p2,p1 或 p1']
```
module1：输入 encoder x1/x2/x3，返回同形 x1。仅改变最浅 skip，深层特征不被覆盖。
module2：原生 K 类 logits、现有 full-resolution p1、原始图像，返回同形 p1。无标签、无测试时参数拟合，无预测阈值改动。
两个模块都只是有界残差候选；关闭时无实例、无注册参数、无计算。训练和测试均沿同一模块路径，不额外更改损失或输出。
