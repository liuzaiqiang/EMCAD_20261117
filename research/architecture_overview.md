# 结构
原始 lib/networks.py 和 lib/decoders.py 完全不变。工厂先构建原始模型。
- module1=1：在 decoder.mscb2 的现有 Sequential 末尾注册 research_module1；输入/输出均 B,C2,H/8,W/8；D2 预测和后续 EUCB1 都接收校正结果。
- module2=1：将 out_head1 包装为 NativeLogitHead，内部原始 Conv2d + research_module2(feature,logits)；B,C1,H/4,W/4 -> B,K,H/4,W/4；四头输出和插值均不变。
- 00：直接返回原始 EMCADNet，无新模块导入、实例化、参数、hook 或随机初始化；原始 checkpoint 的键和模型 forward 保持不变。11/01 的 out_head1 权重名变为 out_head1.base.weight/bias；必须按 config 严格恢复。
