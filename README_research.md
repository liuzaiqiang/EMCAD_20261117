# EMCAD + content-aware dynamic sampling + pixel reliability fusion

## Scope and switches
The source single-module branch is the parent of this implementation. Original encoder, decoder, four 1x1 prediction heads and existing loss/metric/data protocols are retained. The optional content-aware upsampler is unchanged. Switches are independent; default 1 for each:
- DYSAMPLE_ENABLED: semantic and high-frequency guided grouped dynamic sampling.
- PIXELRELIABILITY_ENABLED: pixel reliability fusion of the four existing prediction heads.
- RELIABILITY_LOSS_WEIGHT: auxiliary quality supervision strength (default 0.1; range [0,1], 0 removes the auxiliary term). Recorded in config.json.
- Each disabled module is not instantiated and adds no weights or forward computation. Training records both research_flags; testing restores the exact pair from adjacent config.json. Configs from a different pair are not accepted as this branch's experiment configs.

| Dynamic sampling | Fusion | Experiment |
|---|---|---|
| 0 | 0 | inherited EMCAD base |
| 1 | 0 | dynamic sampling only |
| 0 | 1 | reliability fusion only |
| 1 | 1 | both |

## Fusion mechanism
Four aligned logits p4,p3,p2,p1 are converted to categorical probabilities (binary uses two complementary probabilities). For each pixel and head, normalized entropy H, leave-one-out total variation D, its 3x3 local mean, and local probability variation discrepancy with peers form four detached evidence channels. Shared 4->8->1 scorer learns their interaction. Add confidence (1-H), agreement (1-D), and a learnable scale prior; softmax over four heads gives weights. Weighted probability mixture M=sum(w_i P_i). Fine-head anchor P1 is preserved via P_final=(1-a)P1+a M where a=0.5 sigmoid(t+4*(sum(w_i sigmoid(score_i))-sigmoid(score_1)))(0.25+0.75 H1). t is initialized to -1.5. Thus maximum mixture contribution is 0.5; a nonzero floor allows correction of confident errors. Convert to binary logit or multiclass log-probability before existing loss functions. The original first three logits and final fused fourth slot retain the list contract and existing 15/4/1 supervision grouping; the raw finest head contributes through fusion rather than being separately supervised when fusion is enabled. In addition to the unchanged segmentation loss groups, fit the score sigmoid to detached true-class probability with a boundary-weighted BCE (weight 1+local ground-truth boundary response, bounded by 2). Labels are only used in training; no extra annotations or inference-time labels are used. The quality advantage term adapts the fine-head gate according to the estimated reliability of competing heads. The exact trainable parameter count is 54: (4*8+8)+(8*1+1)+4+1=54. Evidence is not calibrated uncertainty; ensemble agreement can be wrong. Boundary discrepancy is a local proxy, not an explicit HD95 loss.

## Attribution and differences
- Liu et al., Learning to Upsample by Learning to Sample, ICCV 2023: https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Learning_to_Upsample_by_Learning_to_Sample_ICCV_2023_paper.html . Existing adapted sampling uses semantic/detail offset proposals and content-dependent blending rather than copying the official operator.
- Chen et al., Attention to Scale, CVPR 2016: https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Chen_Attention_to_Scale_CVPR_2016_paper.html . Learns scale/location weights from resized-input features; here one forward with four output heads, explicit peer exclusion and local probability cues, detached scoring evidence, probability-space anchor correction.
- Tao et al., Hierarchical Multi-Scale Attention, 2020: https://arxiv.org/abs/2005.10821 . Hierarchical attention fuses multi-scale inference; here simultaneous four-head competition and bounded finest-head anchor, not hierarchical pairwise multi-input inference.
- Multi-organ Segmentation over Partially Labeled Datasets with Multi-scale Feature Abstraction (PIPO-FAN): https://pmc.ncbi.nlm.nih.gov/articles/PMC7665851/ . Adaptive fusion uses GAP+GMP global scale scores; here per-pixel entropy, leave-one-out disagreement and neighborhood/boundary evidence, no global pooling, bounded probability mixing.
These are explicit computational differences, not renaming or tensor alignment. The literature already contains multi-scale prediction attention and uncertainty-based fusion. URPC (Luo et al., Medical Image Analysis 2022, https://doi.org/10.1016/j.media.2022.102517) derives uncertainty from multi-scale discrepancy for semi-supervised consistency; this module instead learns supervised quality scores to route final predictions. Layer Ensembles (Kushibar et al., MICCAI 2022, https://arxiv.org/abs/2203.08878) estimates uncertainty using multiple layer outputs; the present module performs quality-conditioned anchored segmentation correction. No claim of first use, plagiarism-free certification, or numeric percentage of originality. No external implementation copied; broader literature/code audit and transparent attribution are required before submission.

## Experiments
Example: DYSAMPLE_ENABLED=1 PIXELRELIABILITY_ENABLED=1 SEED=2222 bash sh/start_train_synapse.sh
Override the two switches for four ablation settings; train/test checkpoint configs must match. Use the inherited multi-seed queue and Top-N settings. Keep data, original segmentation loss weights, hyperparameters and metrics identical; only enabled fusion adds its optional quality loss. Compare final-head-only, uniform probability averaging, confidence-only, full fusion, and ablate peer/local/anchor cues in future controlled experiments; separately set RELIABILITY_LOSS_WEIGHT=0 to isolate the supervised reliability term. Report Dice, HD95, organ-level and case-level outcomes, multiple seeds and variance. Do not treat a test set used for checkpoint selection as an independent test.
CPU tests: python -m unittest discover -s tests -p 'test_pixel_reliability.py' -v
Also run test_research_261129.py. Actual GPU training, AMP and latency/memory measurement remain necessary; improvement is a hypothesis, not a measured result.
