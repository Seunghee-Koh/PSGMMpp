# PSGMM++: Pulmonary Segment Segmentation with Anatomical Insights

Official implementation of **PSGMM++** for pulmonary segment segmentation.

---

# Installation

All experiments were conducted using

- Python 3.10+
- PyTorch 2.1.0
- CUDA 11.8

Example Docker image

```text
pytorch/pytorch:2.1.0-cuda11.8-cudnn8-devel
```

Install the required packages

```bash
pip install -r requirements.txt
```

---

# Dataset Preparation

This repository assumes that lobe-wise binary masks have already been prepared.

Scripts for CT loading, lobe extraction, and other institution-specific preprocessing steps are **not included**, as they depend on private preprocessing pipelines.

## Binary Mask Directory (`data_dir`)

The `data_dir` should be organized as follows.

```text
<data_dir>/
├── LLL/
│   ├── <json_name>.json
│   └── all/
│       ├── Bronchus/
│       │   ├── Case001.npy
│       │   ├── Case002.npy
│       │   └── ...
│       ├── Artery/
│       │   ├── Case001.npy
│       │   ├── Case002.npy
│       │   └── ...
│       ├── LS6/
│       │   ├── Case001.npy
│       │   ├── Case002.npy
│       │   └── ...
│       ├── LS78/
│       │   ├── Case001.npy
│       │   ├── Case002.npy
│       │   └── ...
│       ├── LS9/
│       └── LS10/
├── LUL/
├── RLL/
├── RML/
└── RUL/
```

The anatomical directories (`Bronchus` and `Artery`) are used for skeleton preprocessing.

The segment label directories (e.g., `LS6`, `LS10`, `LS78`, `LS9`) are used as segmentation targets.

For a given lobe, **all directories must contain identical filenames**.

For example,

```text
Bronchus/
    Case001.npy
    Case002.npy

LS10/
    Case001.npy
    Case002.npy
```

The correspondence between each lobe and its segment labels is defined in `utils/config_util.py`.

---

## Dataset Split

Each lobe directory additionally contains a dataset split file named

```text
<json_name>.json
```

Example

```json
{
    "train": [
        "Case001.npy",
        "Case002.npy",
        "Case003.npy"
    ],
    "valid": [
        "Case004.npy",
        "Case005.npy"
    ],
    "test": [
        "Case006.npy",
        "Case007.npy"
    ]
}
```

Each entry specifies the filenames belonging to the corresponding split.

> If a separate validation set is unavailable, the same filenames may be used for both `"valid"` and `"test"`.

The dataset split is specified through the `json_name` argument (without the `.json` extension).

---

# Preprocessing

Generate anatomical tree structures by running

```bash
python cropped_to_tree_dict.py \
    --data_root <data_dir> \
    --save_root <skel_dir> \
    -n_gmm 128 \
    --num_proc 20
```

The command above corresponds to the main PSGMM++ configuration (`Bronchus + Artery`, `n_gmm = 256`).

Specifically, the preprocessing script generates **128 FPS initialization points for each anatomical structure**, resulting in **256 Gaussian components** during training.

The generated `skel_dir` has the following structure.

```text
<skel_dir>/
├── LLL/
│   └── all/
│       ├── Bronchus/
│       │   ├── Case001.pkl
│       │   ├── Case002.pkl
│       │   └── ...
│       ├── Artery/
│       └── Vein/
├── LUL/
├── RLL/
├── RML/
└── RUL/
```

Each `.pkl` file contains

- skeleton point clouds
- tree topology
- farthest point sampling (FPS) initialization indices

The filenames should correspond to those in `data_dir`.

For example,

```text
data_dir/LLL/all/Bronchus/Case001.npy
↓

skel_dir/LLL/all/Bronchus/Case001.pkl
```

---

# Training

The following command reproduces the main PSGMM++ configuration used in the paper.

```bash
python train.py \
    --task <Lobe> \
    --data_dir <data_dir>/<Lobe> \
    --skel_dir <skel_dir>/<Lobe> \
    --json_name <json_name> \
    --log_dir <log_dir> \
    --run_name <run_name> \
    --cloud_name Bronchus,Artery \
    --gpu 0 \
    --seed 42 \
    --batch_size 1 \
    --num_workers 10 \
    --num_samples 15000 \
    --inf_batch_size 100000 \
    --inf_worker 4 \
    --dim_feat 1024 \
    --dim_z 256 \
    --n_gmm 256 \
    --num_blocks 4 \
    --knn_neighbor 80 \
    --epochs 500 \
    --max_lr 1e-5 \
    --min_lr 1e-6 \
    --warmup 30 \
    --cls_weighted_loss True \
    --dsc_loss_weight 1.0 \
    --em_weight 2.0 \
    --fps_mu True \
    --norm group \
    --wandb False
```

where `<Lobe>` is one of

```text
LLL
LUL
RLL
RML
RUL
```

Example ablations include

- Bronchus only
- Artery only
- Bronchus + Artery
- different numbers of Gaussian components (`n_gmm`) (corresponding preprocessed pkl files are required)

> **Note:** The released implementation processes one volume per forward pass (`batch_size = 1`). Parallelism is instead controlled by the number of sampled points (`num_samples` during training and `inf_batch_size` during inference), which determines how many points from a single volume are processed in each forward pass.

---

# Training outputs

Training outputs are stored as

```text
<log_dir>/
└── <task>/
    └── <run_name>/
        └── <timestamp>/
            ├── configs.json
            ├── model_train_best.pth
            ├── model_val_best.pth
            ├── stats_pred_best.csv
            └── stats_avg_pred_best.csv
```

where

- `configs.json` stores the training configuration.
- `model_train_best.pth` is the checkpoint with the lowest training loss.
- `model_val_best.pth` is the checkpoint with the best validation performance.
- `stats_pred_best.csv` contains per-case evaluation metrics.
- `stats_avg_pred_best.csv` contains averaged evaluation metrics.


---

# Prediction

Prediction results are written to the directory specified by `output_dir`.
```bash
python predict.py \
    --model_root <model_root> \
    --data_dir <data_dir>/<Lobe> \
    --skel_dir <skel_dir>/<Lobe> \
    --output_dir <prediction_output_dir>
```

where

```text
<model_root>/
├── configs.json
└── model_val_best.pth
```

---

# Citation

The BibTeX entry will be added once the paper becomes publicly available.

---

# Acknowledgements

This implementation builds upon or was inspired by several excellent open-source projects. We sincerely thank the original authors for making their code publicly available.

- **[Llama Cookbook](https://github.com/meta-llama/llama-cookbook)**  
  Configuration management.

- **[PointGMM](https://github.com/amirhertz/pointgmm)**  
  GMM decoder implementation.

- **[NaviAirway](https://github.com/AntonotnaWang/NaviAirway)**  
  Skeletonization and tree detection utilities.

- **[DGCNN](https://github.com/WangYueFt/dgcnn)**  
  Dynamic Graph CNN implementation.

- **[ImPulSe](https://github.com/HINTLab/ImPulSe)**  
  Logging decorators and reproducibility utilities.