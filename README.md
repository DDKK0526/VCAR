<h1 align="center">VCAR</h1>

<p align="center"><b>Training-Free 3DGS Segmentation via View Completeness and Axis-Aware Boundary Refinement</b></p>

<p align="center">Official code release · ACM Multimedia 2026</p>

<p align="center"><a href="https://arxiv.org/abs/2608.30870">Paper</a> · <a href="https://drive.google.com/drive/folders/1g7k9FrohbMRiE1hOBcpCj46nEJyY5hUg?usp=drive_link">Dataset</a> · <a href="Install.md">Installation</a> · <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

[![Overview of the original VCAR framework](assets/vcar_framework.png)](assets/vcar_framework.png)

## News

> [2026-11-05] **Interactive segmentation**: Building on VCAR, we introduce an arbitrary-view interactive extension. Load only a 3DGS PLY, choose a view and annotate an object to extract its Gaussians. Welcome to try the [interactive interface](#interactive-segmentation) and share your feedback through [GitHub Issues](https://github.com/DDKK0526/VCAR/issues)!

## Overview

VCAR segments objects from a trained 3D Gaussian Splatting scene using view completeness and axis-aware boundary refinement. The original method requires no additional training. Its training-view workflow and benchmark runners are provided for paper reproduction.

The interactive extension brings the same multi-view segmentation idea to freely chosen viewpoints, without requiring the original training cameras or source images. It provides:

- Browser navigation and point, box or text prompts, with an automatically updated Query mask overlay.
- Automatic camera planning, multi-view mask screening and continuous evidence voting.
- Independent result refinement and inspection of 3D stage selections, per-frame masks and spatial planning.

The extension adds new planning and aggregation strategies beyond the original paper. Its optional DINO screening freezes the backbone and fits a small Query-specific linear classifier, so that option is not training-free. The 3DGS scene is not retrained.

## Contents

- [Installation](Install.md)
- [Interactive segmentation](#interactive-segmentation)
- [Training-view segmentation](#training-view-segmentation)
- [Benchmark reproduction](#benchmark-reproduction)
- [Repository layout](#repository-layout)
- [License](#license)
- [Stay in touch](#stay-in-touch)
- [Citation](#citation)

## Usage

### Interactive segmentation

After following [Install.md](Install.md), run the following commands from the VCAR root. Start the SAM3 API in one terminal:

```bash
python sam3_segment_api.py
```

The service listens on `http://localhost:8000`; its API page is available at `http://localhost:8000/docs`.

Start Viser in another terminal:

```bash
python seg_interactive_viewer.py \
  --ply-path /path/to/point_cloud.ply \
  --dino-model-path ./checkpoints/dinov3-vitl16-pretrain-lvd1689m
```

The DINO local foreground check is enabled by default. If the checkpoint is not available, pass the directory above (or set `VCAR_DINOV3_MODEL_PATH`) or turn off **DINO local foreground check** in the interface; the remaining pipeline does not require DINO.

Open **[http://localhost:8080](http://localhost:8080)** to choose a view, annotate the target and run segmentation.

Two segmentation presets are available:

- **General (six-face)**: for general objects such as tabletop items and statues. Uses six-face sampling with 32 frames by default, without full-scene background veto.
- **Large building (rendered evidence)**: for buildings and stadiums. Uses two half-rings with 25 frames and enables full-scene background checks; unsuitable Query directions automatically fall back to six-face sampling.

Set **Map up axis**, navigate with **WASD/QE** and mouse dragging, then click **Freeze View**. Add point or box prompts (hold **Shift** to draw a box), check the green Query mask, select a preset and click **Segment**. Text prompts are also supported separately from point/box prompts.

<details>
<summary>Interface parameters</summary>

Defaults below refer to a new session. Frame counts include Query; spatial lengths use the input model's coordinate units.

| Parameter | Default | Meaning |
|---|---|---|
| **Enable completion** | On | Enables multi-view completion; General supports Query-only segmentation when off. |
| **Six-face SAM frames (including query)** | 32 | Total sampling frames; Building fixes this to 25. |
| **SAM predicted-IoU threshold** | 0.5 | Minimum SAM quality score for supplemental masks to participate. |
| **DINO local foreground check** | On | Checks supplemental foreground with a Query-trained classifier on frozen DINO features; withdraws unsupported positive evidence. |
| **DINO foreground threshold** | 0.5 | DINO score threshold for retaining foreground evidence. |
| **Rendered Query votes (three-state)** | General off; Building on | Enables rendered Query evidence in three-state voting; continuous voting always uses it. |
| **Multi-view background veto** | General off; Building on | Uses additional full-scene rendering and SAM masks to veto background candidates. |
| **Depth mask weight α** | 0.75 | Depth-band evidence weights: α for the mask, 1−α for foreground-point neighborhoods; effective α is 1 without valid point evidence. |
| **Support R coverage (%)** | 90 | Mask-contribution-weighted distance percentile defining support radius R. |
| **Camera planning center** | T | C: estimated support center; T: depth-adjusted center. Independent of radius selection. |
| **Camera planning radius** | r | R: support radius; r: projection-adjusted radius. A planning scale, not the camera orbit radius. |
| **Projection scale k** | 0.75 | Projected mask extent multiplier used to derive r. |
| **Center depth scale β** | 0.35 | Sets the center-depth prior relative to the front surface using βr. |
| **Deeper-peak guard** | On | Limits center depth using a detected deeper density peak. |
| **Voting method** | Continuous evidence | Continuous contribution aggregation or discrete three-state voting. |
| **Foreground contribution share** / **Multi-view voting threshold** | 0.7 | Foreground share required for retention; Building's three-state default is 1.0. |
| **Enable 3D connectivity** | On | Retains Voting: Saved candidates connected to a strong-evidence core; excludes Unknown. |
| **Core minimum positive views** | 4 | Minimum discrete positive-view count for core candidates. |
| **Core minimum view separation (deg)** | 45° | Minimum separation of at least one positive-view pair for a core candidate; unused when the minimum view count is 1. |
| **Connectivity radius / Gaussian scale** | 1.2 | Connection-distance multiplier applied to the 75th percentile of core Gaussians' largest scales. |
| **ABR minimum compression** | 0.2 | Minimum retained axis scale relative to its original value. |
| **ABR overflow tolerance** | 0.2 | Overflowing-view fraction required before boundary compression. |
| **Apply ABR after segmentation** | Off | Automatically applies ABR after segmentation. |
| **Save background model** | Off | Exports `background.ply`; not required for viewing Final Background. |

Use **Rerun segmentation with current settings** for changes to planning, completion, SAM or DINO. **Update voting** reuses saved evidence and resets connectivity/ABR; **Update connectivity** uses the last confirmed voting result. ABR has separate **Apply / update ABR** and **Remove ABR** buttons.

</details>

Inspect **Final Foreground**, **Final Background** and intermediate selections under **3D model**. **Analyze result** opens per-frame masks and the saved spatial plan, and accepts earlier experiment directories. Results are saved beside the input PLY by default (`--output-path` overrides this); `segment.ply` is the latest foreground, and `planning/` contains its spatial plan.

Default ports are **8080** (Viser), **8081** (analysis) and **8082** (spatial planning), configurable with `--port`, `--analysis-port` and `--spatial-port`. Forward all three for remote access.

### Training-view segmentation

For the original two-round workflow, prepare a trained 3DGS model directory and the original source scene with RGB images and camera reconstruction:

```text
<model_path>/
├── cfg_args
└── point_cloud/iteration_30000/point_cloud.ply
```

Keep the SAM3 service running and launch the original Gradio interface:

```bash
export PYTHONPATH="$PWD:$PWD/gaussiansplatting:${PYTHONPATH:-}"
python seg_iter_gradio.py
```

Open **http://localhost:7860**, enter the model and source paths, select a training view, annotate, and run the two-round segmentation. Optional voting, outlier filtering and ABR controls remain available. Results are saved under the model directory, and `segment.ply` represents the latest foreground result.

## Benchmark reproduction

Download the combined [VCAR LERF-OVS and NVOS benchmark package from Google Drive](https://drive.google.com/drive/folders/1g7k9FrohbMRiE1hOBcpCj46nEJyY5hUg?usp=drive_link). The package starts from trained iteration 30000 3DGS models. Place or extract the two downloaded directories under `data/` as:

```text
data/
├── lerf_ovs/
└── nvos/
```

The data directories include their own README files with layouts, provenance, and annotation details. Prompt and parameter fields are documented in [configs/lerf_ovs/README.md](configs/lerf_ovs/README.md) and [configs/nvos/README.md](configs/nvos/README.md).

### LERF-OVS

The curated VCAR release contains 222 masks for 81 targets. Its 24 changes relative to the upstream annotations are documented under `data/lerf_ovs/curation`. The original annotations and COLMAP data are available from the [LangSplat LERF-OVS archive](https://drive.google.com/file/d/1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt/view).

Four `teatime` rows (`hooves2`, `hooves3`, `three_cookies1`, `three_cookies2`) are provisional end-to-end reproduction placeholders; recheck their prompts and tune their parameters before reporting final numbers (see [configs/lerf_ovs/README.md](configs/lerf_ovs/README.md)).

With the SAM3 service running:

```bash
export PYTHONPATH="$PWD:$PWD/gaussiansplatting:$PYTHONPATH"

python eval_utils/run_lerf_ovs.py --dry-run
python eval_utils/run_lerf_ovs.py --output outputs/lerf_ovs
```

Run selected zero-based rows or evaluate existing `segment.ply` files:

```bash
python eval_utils/run_lerf_ovs.py \
    --config configs/lerf_ovs/figurines.csv \
    --rows 0 3 7 \
    --output outputs/lerf_ovs

python eval_utils/run_lerf_ovs.py \
    --output outputs/lerf_ovs \
    --evaluate-only
```

Metrics are written to `outputs/lerf_ovs/lerf_ovs_summary.csv`.

### NVOS

Every default NVOS experiment runs the required second fine-segmentation round. With the SAM3 service running:

```bash
python eval_utils/run_nvos.py --dry-run
python eval_utils/run_nvos.py --output outputs/nvos
```

Run selected zero-based rows or evaluate existing outputs:

```bash
python eval_utils/run_nvos.py \
    --rows 0 3 6 \
    --output outputs/nvos

python eval_utils/run_nvos.py \
    --output outputs/nvos \
    --evaluate-only
```

Metrics are written to `outputs/nvos/nvos_summary.csv`.

## Repository layout

```text
VCAR/
├── seg_interactive_viewer.py  # Arbitrary-view Viser interaction
├── seg_analysis_viewer.py     # Saved-result analysis, no GPU required
├── seg_iter_gradio.py         # Original training-view Gradio workflow
├── sam3_segment_api.py        # Shared SAM3 service
├── seg_utils/                 # Segmentation, planning, rendering and UI
├── eval_utils/                # Benchmark runners and evaluation
├── configs/                   # LERF-OVS / NVOS prompts and parameters
└── assets/                    # README figures
```

## License

This project is released under the [MIT License](LICENSE).

## Stay in touch

If you find VCAR useful, please consider [citing our paper](#citation) and giving this repository a **Star**. You are also welcome to scan the QR code below to connect on WeChat and discuss the project.

<center>
  <img src="assets/WeChatQR.png" alt="WeChat QR code" width="240" />
</center>

## Citation
```bibtex
@inproceedings{cao2026vcar,
  author = {Cao, Kun and Wang, Di and Zhu, Haibin and Huang, Haozhi and Wang, Xu and Shi, Zheng and Yang, Guanghua},
  title = {{VCAR}: Training-Free {3DGS} Segmentation via View Completeness and Axis-Aware Boundary Refinement},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  series = {MM '26},
  year = {2026},
  month = nov,
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  location = {Rio de Janeiro, Brazil},
  isbn = {979-8-4007-2213-4},
  doi = {10.1145/3767308.3836080},
  url = {https://doi.org/10.1145/3767308.3836080},
  numpages = {10}
}
```