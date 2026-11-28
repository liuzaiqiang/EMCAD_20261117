# 261129_DySampledtscy_PointRendkndxh

基线提交：`977a31c9e4f3d1ce9e5274c5f33a6f223a111ef5`（261119_baseModel）。此分支为研究候选，不是已经证明有效或新颖的论文成果。

## 研究机制与来源

- DySample：Learning to Upsample by Learning to Sample (ICCV 2023)，https://github.com/tiny-smart/dysample 。保留分组动态坐标采样；新增语义和局部高频两个偏移预测路径，基于高频强度及可学习门控混合，约束位移幅值。验证：原始DySample、单路偏移、双路门控。
- PointRend: Image Segmentation as Rendering (CVPR 2020)，https://github.com/facebookresearch/detectron2/tree/main/projects/PointRend 。保留点选择和点预测头；新增不确定性、相邻预测分歧、预测小前景类别面积联合选点；两级细化预测残差，训练随机探索及点级辅助损失0.2。验证：原始不确定性选择、加分歧、加面积、残差细化。推理不读取GT。

共同实现位于 lib/research_261129.py；本分支配置 PAIR 仅允许这两个模块构造及参与前向。未直接复制上述第三方源码；引用原论文并核查授权仍是发表前的责任。

## 独立消融

环境变量 DYSAMPLE_ENABLED、POINTREND_ENABLED 均为 0/1，默认1。四组实验 00、10、01、11；例如：

```bash
DYSAMPLE_ENABLED=0 POINTREND_ENABLED=0 bash sh/start_train_synapse.sh
DYSAMPLE_ENABLED=1 POINTREND_ENABLED=1 bash sh/start_train_synapse.sh
```

训练配置记录开关，测试从对应 checkpoint config 恢复。两开关关闭时走原始模型路径，不构造新模块。保留原损失及数据划分、TopN和指标逻辑。对于训练辅助项，PointRend 或 GSCNN 启用时权重0.2；其他模块沿用原分割损失。

## 验证要求

```bash
python -m compileall -q lib utils trainer.py train_*.py test_*.py
python -m unittest discover -s tests -p test_research_261129.py
```

测试覆盖4组开关、二分类/4类/9类、前向、反向、有限数值与严格权重重载。本次仅提交代码和测试，未执行真实项目训练，不能把测试文件存在说成测试通过。先以小批量试跑，再进行固定划分、至少3随机种子配对实验，报告 Dice、HD95、逐类指标和资源消耗。原模块忠实复现也是必要对照，当前不提供所有原模块的直接实现。复杂度统一沿用main原作者cal_params_flops，不乘2、不附加估算；THOP可能漏计自定义算子。不能保证Dice升高、HD95降低，也没有公认20%学术创新量指标。

## 2026-11-29 复杂度统计口径更新

原作者 utils/utils.py 的 cal_params_flops(model, size, logger) 函数体从 main 原样恢复。Synapse、ACDC、Polyp、ISIC、BUSI、Cell和旧SLDGroup入口均通过兼容适配器调用该唯一统计函数。固定输入[1,3,size,size]、THOP原始值除以1e9、参数量除以1e6；不乘2、不补算、不使用其他统计工具。保留日志及model_complexity.txt；适配器仅处理GPU设备、模型模式、随机数状态及日志。原函数需要CUDA，失败会明确记录，不另行替代。原作者称flops的THOP返回值通常是MACs；自定义算子可能漏计。本次只更改复杂度统计及其说明、测试，候选模块计算机制不变。

新增验证命令（尚未在实际环境执行）：

```bash
python -m unittest discover -s tests -p test_author_complexity_261129.py
```

## Shell启动器的模块开关（2026-11-29）

六个 start_train_*.sh 文件在严格模式之后、Conda及数据集配置之前显示 `DYSAMPLE_ENABLED` 与 `POINTREND_ENABLED` 两个0/1开关（默认1，可修改 `:-1` 为 `:-0`；调用时的环境变量优先）。所有值都在启动前校验并export，写入训练启动日志与config.json；Cell复用Polyp启动器并保留其已export的开关。run_seed_queue.sh 顶部提供可选的两行覆盖配置，默认沿用选定训练启动器。测试入口继续从checkpoint同目录config.json恢复实际训练开关，不单独设置，以免权重结构不一致。
