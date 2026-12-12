# EMCAD 261212 研究候选
两个开关默认 0；原始 EMCAD 源文件未改。使用当前仓库的 sh/install_sld_emcad.sh 安装环境，按既有 CONDA_BASE/CONDA_ENV_PREFIX 配置，不覆盖权重或数据。
请先运行：
```bash
python -m unittest discover -s tests -p 'test_261212_modules.py'
python -m unittest discover -s tests -p 'test_261212_model.py'
```
再按 ablation_commands.md 使用种子队列训练。测试默认从权重同目录 config.json 恢复模块；若显式指定不一致开关，报错。日志在原项目 logs，权重目录按 baseline/module_a/module_b/module_ab 分离。
状态：9 个独立模块源码的本地 CPU 张量测试和 blob SHA 核对已通过；完整 EMCAD、真实数据和 CUDA 训练待实际环境验证。不要将候选当作已证实指标改进。
