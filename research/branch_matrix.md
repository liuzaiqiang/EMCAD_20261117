# 30 个 EMCAD 研究分支

基线为 `2a60ab7c61231c41ad9aeb2729c32005c5d0f980`。六种粗尺度区域模块与五种末级边界模块形成完整 6×5 组合。每条新分支直接从这一提交派生，有两个独立 Python 实现、四档统一开关和同一套训练/测试脚本。每对机制的工程成熟度、算子假设和证伪实验见本分支的 `research/innovation_design.md`。

下表参数与 FLOPs 来自作者 `cal_params_flops` 在 PVTv2-B2、9 类、224×224 CUDA 输入上的实测，全部 11，baseline 为 26.772623 M / 4.28757817 G。函数式运算的代价需要结合耗时和显存。所有组合均通过四档回归、小张量梯度和 CUDA autocast；真实 ACDC smoke 覆盖 crossfitproto+rivalproto。查看 [统一启动命令](ablation_commands.md)。

| 分支 | Module1 | Module2 | Params M | 作者 FLOPs G |
| --- | --- | --- | ---: | ---: |
| [261230_crossfitproto_hysteresis](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_crossfitproto_hysteresis) | 跨格点交叉拟合原型 | 邻域证据迟滞传播 | 26.789824 | 4.29002425 |
| [261230_crossfitproto_impulsetest](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_crossfitproto_impulsetest) | 跨格点交叉拟合原型 | 环邻域共识冲击校正 | 26.789824 | 4.29002425 |
| [261230_crossfitproto_saddleroute](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_crossfitproto_saddleroute) | 跨格点交叉拟合原型 | 外观约束对角鞍点校正 | 26.789824 | 4.29002425 |
| [261230_crossfitproto_cyclebonds](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_crossfitproto_cyclebonds) | 跨格点交叉拟合原型 | 方格备用路径邻接修正 | 26.789824 | 4.29002425 |
| [261230_crossfitproto_rivalproto](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_crossfitproto_rivalproto) | 跨格点交叉拟合原型 | 局部对手类别原型校正 | 26.789824 | 4.29002425 |
| [261230_influencetrim_hysteresis](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_influencetrim_hysteresis) | 影响函数稳健区域共识 | 邻域证据迟滞传播 | 26.789552 | 4.290011706 |
| [261230_influencetrim_impulsetest](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_influencetrim_impulsetest) | 影响函数稳健区域共识 | 环邻域共识冲击校正 | 26.789552 | 4.290011706 |
| [261230_influencetrim_saddleroute](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_influencetrim_saddleroute) | 影响函数稳健区域共识 | 外观约束对角鞍点校正 | 26.789552 | 4.290011706 |
| [261230_influencetrim_cyclebonds](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_influencetrim_cyclebonds) | 影响函数稳健区域共识 | 方格备用路径邻接修正 | 26.789552 | 4.290011706 |
| [261230_influencetrim_rivalproto](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_influencetrim_rivalproto) | 影响函数稳健区域共识 | 局部对手类别原型校正 | 26.789552 | 4.290011706 |
| [261230_corrdiffuse_hysteresis](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_corrdiffuse_hysteresis) | 双程一致性非局部传播 | 邻域证据迟滞传播 | 26.789552 | 4.290011706 |
| [261230_corrdiffuse_impulsetest](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_corrdiffuse_impulsetest) | 双程一致性非局部传播 | 环邻域共识冲击校正 | 26.789552 | 4.290011706 |
| [261230_corrdiffuse_saddleroute](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_corrdiffuse_saddleroute) | 双程一致性非局部传播 | 外观约束对角鞍点校正 | 26.789552 | 4.290011706 |
| [261230_corrdiffuse_cyclebonds](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_corrdiffuse_cyclebonds) | 双程一致性非局部传播 | 方格备用路径邻接修正 | 26.789552 | 4.290011706 |
| [261230_corrdiffuse_rivalproto](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_corrdiffuse_rivalproto) | 双程一致性非局部传播 | 局部对手类别原型校正 | 26.789552 | 4.290011706 |
| [261230_subspaceshrink_hysteresis](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_subspaceshrink_hysteresis) | 二阶协方差子空间收缩 | 邻域证据迟滞传播 | 26.789552 | 4.290011706 |
| [261230_subspaceshrink_impulsetest](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_subspaceshrink_impulsetest) | 二阶协方差子空间收缩 | 环邻域共识冲击校正 | 26.789552 | 4.290011706 |
| [261230_subspaceshrink_saddleroute](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_subspaceshrink_saddleroute) | 二阶协方差子空间收缩 | 外观约束对角鞍点校正 | 26.789552 | 4.290011706 |
| [261230_subspaceshrink_cyclebonds](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_subspaceshrink_cyclebonds) | 二阶协方差子空间收缩 | 方格备用路径邻接修正 | 26.789552 | 4.290011706 |
| [261230_subspaceshrink_rivalproto](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_subspaceshrink_rivalproto) | 二阶协方差子空间收缩 | 局部对手类别原型校正 | 26.789552 | 4.290011706 |
| [261230_annularcontext_hysteresis](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_annularcontext_hysteresis) | 不交叠环域共识校正 | 邻域证据迟滞传播 | 26.789552 | 4.290011706 |
| [261230_annularcontext_impulsetest](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_annularcontext_impulsetest) | 不交叠环域共识校正 | 环邻域共识冲击校正 | 26.789552 | 4.290011706 |
| [261230_annularcontext_saddleroute](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_annularcontext_saddleroute) | 不交叠环域共识校正 | 外观约束对角鞍点校正 | 26.789552 | 4.290011706 |
| [261230_annularcontext_cyclebonds](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_annularcontext_cyclebonds) | 不交叠环域共识校正 | 方格备用路径邻接修正 | 26.789552 | 4.290011706 |
| [261230_annularcontext_rivalproto](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_annularcontext_rivalproto) | 不交叠环域共识校正 | 局部对手类别原型校正 | 26.789552 | 4.290011706 |
| [261230_tailbalance_hysteresis](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_tailbalance_hysteresis) | 双尾区域响应标定 | 邻域证据迟滞传播 | 26.789552 | 4.290011706 |
| [261230_tailbalance_impulsetest](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_tailbalance_impulsetest) | 双尾区域响应标定 | 环邻域共识冲击校正 | 26.789552 | 4.290011706 |
| [261230_tailbalance_saddleroute](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_tailbalance_saddleroute) | 双尾区域响应标定 | 外观约束对角鞍点校正 | 26.789552 | 4.290011706 |
| [261230_tailbalance_cyclebonds](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_tailbalance_cyclebonds) | 双尾区域响应标定 | 方格备用路径邻接修正 | 26.789552 | 4.290011706 |
| [261230_tailbalance_rivalproto](https://github.com/liuzaiqiang/EMCAD_20261117/tree/261230_tailbalance_rivalproto) | 双尾区域响应标定 | 局部对手类别原型校正 | 26.789552 | 4.290011706 |
