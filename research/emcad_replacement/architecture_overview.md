# 网络连接

```text
image -> 输入适配 -> encoder -> x1, x2, x3, x4
x4 -> CAB/SAB/MSCB -> d4
for i in [3,2,1]:
  g_i = EUCB_i(d_{i+1})     # use_module1=1 选择 PhaseReconstruction
  s_i = LGAG_i(g_i, x_i)    # use_module2=1 选择 SkipEvidence
  d_i = CAB/SAB/MSCB(g_i + s_i)
[d4,d3,d2,d1] -> 四个独立 1x1 分类头 -> 原插值 -> 四尺度监督
```

两开关分别注入三个相邻尺度的构造工厂。零开关走同一原版类、原构造顺序和原状态键。替换发生在解码器初始化，优化器和状态字典只遍历实际注册层。每个交付分支的模块身份固定在 `lib/replacement_pair.py`，训练配置保存已启用方法身份，单权重测试和完整续训用于结构核验。
