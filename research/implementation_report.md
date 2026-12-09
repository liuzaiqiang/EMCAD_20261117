# 实现报告

原始基线提交 437d6ffffa1e824b086f89b2d706467a941c7eb0。
新增：lib/research_runtime.py、lib/research_variant.py、lib/research_skip.py、lib/research_boundary.py、sh/research_options.sh、tests/test_research_modules.py、tests/test_research_emcad.py、research/ 文档。
改动：train_synapse.py、test_synapse.py、train_acdc.py、test_acdc.py、train_polyp.py、test_polyp.py、utils/acdc_utils.py、utils/polyp_utils.py、sh/start_{train,test}_{synapse,acdc,polyp,isic,busi}.sh。Cell 复用 Polyp 启动器；ISIC/BUSI Python 复用 Polyp parser 和模型构造。
不改：lib/networks.py、lib/decoders.py、lib/pvtv2.py、lib/resnet.py、trainer.py、sh/run_seed_queue.sh、Top-N、损失/优化器默认行为、原始数据集划分、utils/utils.py:cal_params_flops。
训练 Shell → research_options.sh 显式 CLI → parser → config.json → attach_research → 只实例化已启用模块；测试恢复 config.json 并拒绝不匹配的显式开关。
待在实际服务器验证：全模型 CPU/GPU、正式数据、预训练、checkpoint、队列、真实 THOP、运行时间和指标。本目录中的测试脚本是可执行检查而非性能结果。未提供 Dice/HD95 预测值。

## 实际执行的 CPU 检查（2026-12-09）
在独立容器复制九种模块、共享 research_runtime.py、test_research_modules.py，计算 Git blob SHA，和远程精确匹配。CPU PyTorch 2.10.0。20 组合各 3 个 unittest，合计 60 个全部通过；覆盖独立前向、反向、梯度存在且有限、3 组空间尺寸、参数保存恢复、Toy 模型四种组合、AdamW 更新、状态字典严格恢复、config 自动恢复及冲突拒绝。另外验证 00 返回原对象、RNG 状态不变；10、01 不导入关闭模块。此处 Toy 不是完整 EMCAD。
20 份 Shell helper 在 Bash 中通过语法、4 模式、显式覆盖、非法开关拒绝、测试自动恢复参数、重复 source 时原 OUTPUT_DIR 不变及派生路径不重复嵌套。训练启动器使用 RESEARCH_OUTPUT_DIR，原始种子队列不动。
未运行完整 EMCAD（缺 timm 等依赖）、真实数据迭代、GPU、真实 checkpoint、THOP profile、正式端到端 Shell 队列。结果不可视为 Dice/HD95 改善证据。 
