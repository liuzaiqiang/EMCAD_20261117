# 四种消融启动命令

本分支固定映射：`module1` = `fxyzjz`，`module2` = `fxlkhf`。默认均为 0；仅使用这两个开关，专属超参数名称不变。Python 直接启动用 `--module1 1 --module2 1`。

从项目根运行，先 `mkdir -p logs`。以下保留本分支所有其他训练默认超参数；三个独立种子为示例，允许重复。

```bash
mkdir -p logs
module1=0 module2=0 CUDA_DEVICE=0 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 >"logs/bootstrap_00_$(date +%Y%m%d_%H%M%S)_$$.log" 2>&1 </dev/null &
module1=1 module2=0 CUDA_DEVICE=0 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 >"logs/bootstrap_10_$(date +%Y%m%d_%H%M%S)_$$.log" 2>&1 </dev/null &
module1=0 module2=1 CUDA_DEVICE=0 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 >"logs/bootstrap_01_$(date +%Y%m%d_%H%M%S)_$$.log" 2>&1 </dev/null &
module1=1 module2=1 CUDA_DEVICE=0 nohup bash sh/run_seed_queue.sh synapse 2222 3407 5678 >"logs/bootstrap_11_$(date +%Y%m%d_%H%M%S)_$$.log" 2>&1 </dev/null &
```
同一张 GPU 不应同时启动这四条；按需逐个运行，或指定不同 GPU。模块超参数显式覆盖：fxyzjz_stages=1,2,3 fxyzjz_gain=0.1 fxyzjz_window=3 fxyzjz_eps=1e-4 fxlkhf_stages=1,2 fxlkhf_gain=0.1 fxlkhf_window=3 fxlkhf_eps=1e-4。开关为 0 时模块及其参数不会被构建。

其他数据集使用相同开关，替换队列 key：acdc、polyp、isic、busi、cell。Polyp 指定 DATASET_NAME=Kvasir/ClinicDB/ColonDB/ETIS/BKAI；ISIC 指定 ISIC2017/ISIC2018；Cell 指定 DSB18/EM。路径按现有目录及训练协议确认。

测试无需重复指定开关，按 checkpoint 的 config.json 恢复：
```bash
CUDA_DEVICE=0 CKPT=/absolute/path/to/checkpoint.pth bash sh/start_test_synapse.sh
```
显式测试开关只允许与 checkpoint 一致。测试其他任务换相应 start_test_*.sh 并指定数据集名。
