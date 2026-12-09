# 实现报告

原始基线提交 437d6ffffa1e824b086f89b2d706467a941c7eb0。
新增：lib/research_runtime.py、lib/research_variant.py、lib/research_skip.py、lib/research_boundary.py、sh/research_options.sh、tests/test_research_modules.py、tests/test_research_emcad.py、research/ 文档。
改动：train_synapse.py、test_synapse.py、train_acdc.py、test_acdc.py、train_polyp.py、test_polyp.py、utils/acdc_utils.py、utils/polyp_utils.py、sh/start_{train,test}_{synapse,acdc,polyp,isic,busi}.sh。Cell 复用 Polyp 启动器；ISIC/BUSI Python 复用 Polyp parser 和模型构造。
不改：lib/networks.py、lib/decoders.py、lib/pvtv2.py、lib/resnet.py、trainer.py、sh/run_seed_queue.sh、Top-N、损失/优化器默认行为、原始数据集划分、utils/utils.py:cal_params_flops。
训练 Shell → research_options.sh 显式 CLI → parser → config.json → attach_research → 只实例化已启用模块；测试恢复 config.json 并拒绝不匹配的显式开关。
待在实际服务器验证：全模型 CPU/GPU、正式数据、预训练、checkpoint、队列、真实 THOP、运行时间和指标。本目录中的测试脚本是可执行检查而非性能结果。未提供 Dice/HD95 预测值。
