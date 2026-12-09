# 结构概览

```mermaid
flowchart TD
  I[Input] --> E[PVTv2 encoder]
  E --> D4[CAB SAB MSCB4]
  D4 --> U3[EUCB3]
  U3 --> G3[LGAG3]
  E --> G3
  G3 --> A3[Optional skip residual correction]
  U3 --> S3[Add]
  A3 --> S3
  S3 --> D3[CAB SAB MSCB3]
  D3 --> U2[EUCB2]
  U2 --> G2[LGAG2]
  E --> G2
  G2 --> A2[Optional skip residual correction]
  A2 --> S2[Add]
  U2 --> S2
  S2 --> D2[CAB SAB MSCB2]
  D2 --> B2[Optional boundary refinement]
  B2 --> U1[EUCB1]
  U1 --> G1[LGAG1]
  E --> G1
  G1 --> A1[Optional skip residual correction]
  A1 --> S1[Add]
  U1 --> S1
  S1 --> D1[CAB SAB MSCB1]
  D1 --> B1[Optional boundary refinement]
  D4 --> H[Four original heads]
  D3 --> H
  B2 --> H
  B1 --> H
```

默认 A 应用第 1/2/3 级 LGAG，B 第 1/2 级 MSCB；关闭时相应 wrapper 不实例化，不调用模块。A/B 均关闭时返回原始 EMCADNet 对象，网络四文件不改。使用真实 C，原尺度不变。开启后 wrapper 的原子模块键包含 original.，旧 baseline 整网权重只保证可在 00 模式严格加载；研究 checkpoint 使用自身 config.json 重建，严禁将其他组合的权重当作匹配权重。
