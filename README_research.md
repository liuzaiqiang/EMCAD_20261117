# EMCAD + retained DySample + pixel fusion variant 2

Base: 7cbc3ce31ed71adf28e185f036a38a97cf493415 (261210_only_DySam). Original encoder, decoder, DySample implementation and all original loss and training files retained. Only optional final prediction fusion added; first three output logits unchanged. Four-head supervision retains original grouping, final slot is fused when enabled. Both switches independent, default 1. Scores computed on finest native head grid (e.g. 56x56 for 224 input); bilinearly upsample the correction and add to original full-resolution p1. Pixel-varying, not independently estimated at each full-resolution pixel. Same forward for training and inference. No ground truth used for fusion itself.

Class-conditioned pairwise competitive fusion (CPCF). Align centered logits on the native finest prediction grid. Each class at each location is evaluated independently using confidence, neighborhood stability and local consensus support. Six pairwise head comparisons use an antisymmetric scorer; accumulated wins produce class-specific scale weights, and a disagreement penalty limits logit corrections. Unlike the earlier PRF, weights differ across classes, no entropy or BCE reliability supervision is used, and the routing is based on pairwise comparisons instead of independent head scores. Trainable parameter count 49+4K (85 for Synapse, 65 for ACDC, 53 for binary).

## Prior art and limitations
Attention to Scale (CVPR 2016), https://openaccess.thecvf.com/content_cvpr_2016/html/Chen_Attention_to_Scale_CVPR_2016_paper.html ; PIPO-FAN https://pmc.ncbi.nlm.nih.gov/articles/PMC7665851/ ; URPC https://doi.org/10.1016/j.media.2022.102517 . Related scale attention and disagreement ideas are established. This candidate uses internal four-head class-conditioned antisymmetric pair comparisons and conflict-limited centered-logit correction, not global scale attention or semi-supervised consistency loss. Consensus can be wrong, particularly for rare classes; no validated calibration or accuracy guarantee.
DySample attribution: Liu et al., ICCV 2023, https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Learning_to_Upsample_by_Learning_to_Sample_ICCV_2023_paper.html . Retained parent adaptation unchanged. This is an independently implemented research candidate; no numeric novelty percentage, guaranteed Dice/HD95 improvement or exhaustive prior-art check. Test-set checkpoint selection protocol is inherited and must be disclosed.

## Parameters
DYSAMPLE_ENABLED and PIXELRELIABILITY_ENABLED: 0/1. Disabled modules are not instantiated; fusion options ignored when off. Options validated at Python training startup, recorded in config.json and persistent buffers in enabled checkpoints. Training passes the captured options explicitly to the model. Testing reconstructs the module from saved config.json options and strict checkpoint loading restores the numeric buffers; the environment cannot silently override the test configuration. New configs include pixel_fusion_variant; a different variant is rejected. Do not load checkpoints across variants.

- FUSION_STRENGTH: default 0.6, range [0, 1]
- FUSION_CONFLICT_PENALTY: default 0.5, range [0, 5]
- FUSION_TEMPERATURE: default 1, range [0.1, 5]

Example:
```bash
DYSAMPLE_ENABLED=1 PIXELRELIABILITY_ENABLED=1 FUSION_STRENGTH=0.6 FUSION_CONFLICT_PENALTY=0.5 FUSION_TEMPERATURE=1 CUDA_DEVICE=0 BATCH_SIZE=16 MAX_EPOCHS=300 SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=10 SYNAPSE_TOPK_DICE_THRESHOLD=83.90 bash sh/run_seed_queue.sh synapse 2222 3407 5678
```
Tests: OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_pixel_reliability.py -v ; repeat for test_research_261129.py. Test definitions do not imply execution. Compare both modules off, DySample only, fusion only, both; compare three variants under identical seeds and protocols. Measure organ/case Dice and HD95, runtime, memory and failure cases. Core fusion hyperparameters are separate from existing model/training defaults.
