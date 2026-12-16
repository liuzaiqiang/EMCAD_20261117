# DDXX 研究候选
基线锁定在 2a60ab7c61231c41ad9aeb2729c32005c5d0f980，不修改原始分支。
使用现有 sh/install_sld_emcad.sh 或已建 sld_emcad 环境；无需给研究模块新增依赖。先阅读 code_analysis.md、innovation_design.md、related_work.md、implementation_report.md、experiment_plan.md。
模块开关：use_module1=0/1、use_module2=0/1；训练默认均0，测试未显式指定则自动恢复同目录 config.json 中的研究配置，显式不匹配时报错。test 传裸权重，不是 resume_latest.pth。
其余训练和验证参数直接沿用 HYPERPARAMETER_OVERRIDES.md、RESUME_TRAINING.md、原启动器。配置写至训练目录 config.json，活动模块及其分支标识随完整续训 checkpoint 保存；baseline 双关清除研究配置字段以保留旧断点兼容。shell 输出模式目录 baseline/module_a/module_b/module_ab，原数据集层级、时间戳、根 logs 保留。
执行所有 full test 前确认真实数据与权重目录、合法尺寸以及同版本依赖；无需改原始代码。
