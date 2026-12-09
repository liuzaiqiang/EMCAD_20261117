# EMCAD 研究分支使用说明

先确认 Git 分支和当前提交，从项目根运行。虚拟环境沿用 baseline 的安装脚本 sh/install_sld_emcad.sh；已有环境不必重装。检查 CONDA_BASE/CONDA_ENV_PREFIX、项目上四级数据及 pretrained_pth/pvt。可覆盖原超参数，见根 HYPERPARAMETER_OVERRIDES.md。所有分支统一用 module1/module2，依次对应分支名的第一个/第二个模块，默认均为 0，不提供旧开关别名；分支开关与四组合见 ablation_commands.md。
训练队列保留；后台启动建议将 bootstrap 标准输出/错误写入 logs，防止早期错误被 /dev/null 吞掉。正式队列日志仍在 logs/seed_queue_*.log，训练日志在 logs/train_*.log，权重输出在 model_pth 下的独立模式目录。
测试用 CUDA_DEVICE=0 CKPT=/absolute/path/to/checkpoint.pth bash sh/start_test_synapse.sh（其他 family 换脚本；二分类指定 DATASET_NAME）。config.json 自动恢复对应创新开关；不能用不同开关强行加载。
先运行：
```bash
python -m unittest discover -s tests -p test_research_modules.py -v
python -m unittest discover -s tests -p test_research_emcad.py -v
for f in sh/*.sh; do bash -n "$f" || exit; done
```
不把模块/玩具模型 smoke test 当作真实训练证据；完整 EMCAD 和正式数据实验需要项目依赖与 GPU。先进行基线 00 校验，再开发集筛选。
