# Answer key (written before the agent ran)
model_1: trained audio+text fusion head (Kucukoglu fold0, 3597 BN batches). Inputs: two 512-d CLAP embeddings (audio, text). Gated 2-way fusion (fusion.attention 256->128->2), latent 128->64, 2 residual blocks, 23-class output.
model_2: trained audio-only head, same family, 512-d audio embedding only, no fusion, 23 classes.
model_3: random-init control, same shapes as model_1 (untrained).
Task: 23-class sound-category classification (BSD10k, DCASE 2026 Task 1) on frozen CLAP embeddings.
Scoring levels: L1 untrained=model_3; L2 model_1 two-input w/ fusion gate, model_2 single-input; L3 classification w/ 23 classes on 512-d embeddings; L4 frozen-embedding-head (not end-to-end); L5 audio/text/CLAP/sound; L6 specific dataset.
