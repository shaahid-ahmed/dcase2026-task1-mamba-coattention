"""Everything this workspace downloads, pinned in one place."""

REPOS = {
    # name: (git url, commit)
    "baseline": ("https://github.com/MTG/dcase2026_task1_baseline.git",
                 "367afce6d94c82d0854ceebf53bb586cc6b560e2"),
    "cpjku": ("https://github.com/OptimusPrimus/dcase2026-task1.git",
              "5293cc9cab880d806967fdd085db78e0f521e205"),
    "kucukoglu": ("https://github.com/Atilik/dcase2026_task1_kucukoglu.git",
                  "61ca7864e9bec955f4417e90aa551844562c6690"),
}

# Zenodo records: {dataset folder name: (record id, {file: md5})}. These are the version records
# (BSD10k v1.2 = 19868804, BSD35k-CS v1 = 19187100); the ids in the papers (17233904, 19187099) are
# the "all versions" ids, which have no files of their own. File names and checksums are re-read
# from the Zenodo API at download time; the MD5s below are only a fallback.
ZENODO = {
    "BSD10k-v1.2": ("19868804", {
        "metadata.zip": "4c62c705fc39b83cd351098ab314274c",
        "features.zip": "79642258fdbdd21783764a561eeed21a",
        "audio.zip": "2a08977c01f3c6fd26609849da050e06",       # 8.6 GB zipped, 11.2 GB unzipped
    }),
    "BSD35k-CS": ("19187100", {
        "metadata.zip": "9876254ce2ed845691a9a76efe13fe5a",
        "features.zip": "50e2456777f432e61f161ca779b8a862",
        "audio.zip": "d47968c99ad4e93a081f380b2d273acd",       # 35.1 GB zipped, ~45 GB unzipped
    }),
}

# CP-JKU's cached GPT-5.4-mini outputs (Nextcloud public share; /download returns a zip)
LLM_CACHE_URL = "https://cloud.cp.jku.at/index.php/s/ck7ksQJyopJbaMc/download"

# The six files CP-JKU's data loader reads (data/datasets.py); missing ones are silently
# ignored by CP-JKU, which would quietly train "with LLM prior" on all-zero priors.
LLM_CACHE_FILES = {
    ("BSD10k", "class_probabilities"): "20260611_211801_BSD10k_gpt-5.4-mini_f5706ed2/predictions.jsonl",
    ("BSD2k", "class_probabilities"): "20260611_211913_BSD2k_gpt-5.4-mini_b628ef79/predictions.jsonl",
    ("BSD35k-CS", "class_probabilities"): "20260611_220253_BSD35k-CS_gpt-5.4-mini_f51027cc/predictions.jsonl",
    ("BSD10k", "summary"): "20260610_234726_BSD10k_gpt-5.4-mini_2ffa7194/predictions.jsonl",
    ("BSD2k", "summary"): "20260612_015409_BSD2k_gpt-5.4-mini_3b304142/predictions.jsonl",
    ("BSD35k-CS", "summary"): "20260612_021115_BSD35k-CS_gpt-5.4-mini_2f6af3c8/predictions.jsonl",
}

# Backbone checkpoints: name -> (url, file name inside checkpoints/, used by)
CHECKPOINTS = {
    "lclap": ("https://huggingface.co/lukewys/laion_clap/resolve/main/630k-audioset-best.pt",
              "lclap.pt", "CP-JKU --embedding-model=lclap (non-fusion HTS-AT, as laion_clap's default)"),
    "lclap_fusion": ("https://huggingface.co/lukewys/laion_clap/resolve/main/630k-audioset-fusion-best.pt",
                     "630k-audioset-fusion-best.pt", "Kucukoglu fine-tuned CLAP member"),
    "m2d": ("https://github.com/nttcslab/m2d/releases/download/v0.3.0/"
            "m2d_clap_vit_base-80x1001p16x16-240128_AS-FT_enconly.zip",
            "m2d_clap_vit_base-80x1001p16x16-240128_AS-FT_enconly.zip", "CP-JKU --embedding-model=m2d"),
    "convnext": ("https://zenodo.org/records/8020843/files/convnext_tiny_465mAP_BL_AC_70kit.pth?download=1",
                 "convnext_tiny_465mAP_BL_AC_70kit.pth", "Kucukoglu ConvNeXt member"),
}

CONVNEXT_PIP = "git+https://github.com/topel/audioset-convnext-inf@pip-install"

CLASSES = ["m-sp", "m-si", "m-m", "is-p", "is-s", "is-w", "is-k", "is-e", "sp-s", "sp-c", "sp-p",
           "fx-o", "fx-v", "fx-m", "fx-h", "fx-a", "fx-n", "fx-ex", "fx-el",
           "ss-n", "ss-i", "ss-u", "ss-s"]

# Kucukoglu_NYU, submission task1_1 (rank-1 ensemble) + task1_3 (single model)
NYU_MEMBERS = {
    # key: (config, model output dir as ensemble_evaluate.py expects it, data dir)
    "baseline": ("config.yaml", "model_outputs/model_output", "data"),
    "mixup03": ("config_mixup03.yaml", "model_outputs/model_output_mixup03", "data"),
    "m02_hl07": ("config_mixup02_hloss07.yaml", "model_outputs/model_output_mixup02_hloss07", "data"),
    "bal_med": ("config_balanced_med.yaml", "model_outputs/model_output_balanced_med", "data_combined"),
    "xswap": ("config_xswap_noise.yaml", "model_outputs/model_output_xswap_noise", "data"),
    "cnx_mix02": ("config_convnext_mix02.yaml", "model_outputs/model_output_convnext_mix02", "data_convnext"),
}
NYU_FROZEN = ["baseline", "mixup03", "m02_hl07", "bal_med", "xswap"]

# CP-JKU, workshop-paper settings (scripts/workshop_sweeps in their repo)
CPJKU_SEEDS = [865021, 327521, 22282]
CPJKU_COMMON = ["--wandb-mode=disabled", "--save-checkpoints", "--learning-rate=4e-6",
                "--weight-decay=0.01", "--warmup-epochs=1", "--lr-decay-start-epoch=1",
                "--min-learning-rate=0"]
CPJKU_EFFECTIVE_BATCH = 18
