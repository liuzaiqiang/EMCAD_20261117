# EMCAD + content-aware dynamic upsampling

Only the content-aware upsampler is present. `DYSAMPLE_ENABLED=0/1` controls construction and forward execution, default 1. Training records `research_flags` and testing restores it from config.json. The three stages use the source branch's unchanged grouped semantic/detail offset predictor, local contrast and grid sampling; the remaining EUCB layers and the four prediction heads are retained. No auxiliary loss. Existing training protocols, seed queue, logging and checkpoint mechanisms are retained.

Reference: Liu et al., Learning to Upsample by Learning to Sample, ICCV 2023, https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Learning_to_Upsample_by_Learning_to_Sample_ICCV_2023_paper.html . This is an adapted operator, not the official implementation. Semantic and high-frequency offset proposals and content-dependent blending differ from the original. No claim of first use or measured improvement.

Run `DYSAMPLE_ENABLED=1 SEED=2222 bash sh/start_train_synapse.sh` or set `DYSAMPLE_ENABLED=0` for the base path. CPU smoke: `python -m unittest discover -s tests -p test_research_261129.py -v`. Actual CUDA and data experiments remain necessary.
