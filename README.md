<h1 align="center">VCAR</h1>

<p align="center"><b>Training-Free 3DGS Segmentation via View Completeness and Axis-Aware Boundary Refinement</b></p>

<p align="center">Official code release · ACM Multimedia 2026</p>

<p align="center"><a href="https://arxiv.org/abs/2608.30870">Paper</a> · <a href="https://drive.google.com/drive/folders/1g7k9FrohbMRiE1hOBcpCj46nEJyY5hUg?usp=drive_link">Dataset</a> · <a href="Install.md">Installation</a> · <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

[![Overview of the original VCAR framework](assets/vcar_framework.png)](assets/vcar_framework.png)

## News

> [2026-12-09] **Arbitrary-view segmentation & removal update**: Upgraded the arbitrary-view segmentation and removal pipeline with a faster 26-view general preset, pose-gated soft view weighting, DINO three-zone gating, single-pass hidden-background stripping, automatic foreground edge refinement, and unified post-removal background remnant cleanup for exporting both the extracted object and cleaned scene. Try the updated [interactive interface](#interactive-segmentation)!

> [2026-11-05] **Interactive segmentation**: Building on VCAR, we introduce an arbitrary-view interactive extension. Load only a 3DGS PLY, choose a view and annotate an object to extract its Gaussians. Welcome to try the [interactive interface](#interactive-segmentation) and share your feedback through [GitHub Issues](https://github.com/DDKK0526/VCAR/issues)!

## Overview

VCAR segments objects from a trained 3D Gaussian Splatting scene using view completeness and axis-aware boundary refinement. The original method requires no additional training. Its training-view workflow and benchmark runners are provided for paper reproduction.

The interactive extension brings the same multi-view segmentation idea to freely chosen viewpoints, without requiring the original training cameras or source images. It provides:

- Browser navigation and point, box or text prompts, with an automatically updated Query mask overlay.
- Automatic camera planning, multi-view mask screening and continuous evidence voting.
- Independent result refinement and inspection of 3D stage selections, per-frame masks and spatial planning.

Two steps in the interactive extension can use optimization. DINO screening fits a small classifier on frozen features for the selected object. Foreground edge refinement adjusts the scales and opacities of Gaussians along its boundary.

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
  --ply-path /path/to/point_cloud.ply
```

DINO foreground checking is enabled by default and looks for weights in `./checkpoints/dinov3-vitl16-pretrain-lvd1689m`. To use another location, pass `--dino-model-path` (or set `VCAR_DINOV3_MODEL_PATH`), or turn off **DINO foreground check** in the interface; the remaining pipeline does not require DINO.

Open [http://localhost:8080](http://localhost:8080) to choose a view, annotate the target and run segmentation.

Two segmentation presets are available (frame counts include Query):

- **General (six-face)**: for general objects such as furniture, tabletop items and statues. Uses six-face sampling with 26 frames by default, applies pose-gated soft view weighting, and automatically refines foreground edges.
- **Large building (ring & contour prune)**: for buildings and stadiums. Uses two half-rings with 25 frames and falls back to six-face sampling with the same frame budget when Query directions are unsuitable; automatic foreground edge refinement is off by default.

Set **Map up axis**, navigate with **WASD/QE** and mouse dragging, then click **Freeze View**. Add point or box prompts (hold **Shift** to draw a box), check the green Query mask, select a preset and click **Segment**. Text prompts are also supported separately from point/box prompts.

<details>
<summary>Interface parameters</summary>

Defaults below refer to a new session. Frame counts include Query; spatial lengths use the input model's coordinate units.

| Control | Default | What it changes |
| --- | --- | --- |
| **Enable multi-view completion** | On | Adds views around the target. In General, turn it off to segment from the Query alone. |
| **SAM predicted-IoU threshold** | 0.50 | Minimum SAM quality score for a supplemental mask. |
| **DINO foreground check** | On | Checks supplemental SAM masks with a classifier fitted to the Query. Pixels can contribute foreground evidence, contribute background evidence or abstain. |
| **DINO positive threshold** / **DINO negative-exempt threshold** | 0.50 / 0.85 | Inside the SAM mask, a DINO score above 0.50 confirms foreground. Outside it, a score of at least 0.85 lets a pixel abstain from background voting. |
| **Pose-gated soft view weighting** | On | In six-face sampling, excludes steep upward and severely occluded views, and weights retained views by full-scene visibility and DINO consistency for voting and fit-view selection. |
| **Foreground contribution threshold** | 0.70 | Minimum weighted foreground share of the combined foreground and background evidence for a Gaussian to enter the initial foreground. |
| **Strip hidden & overflowing background** | On | Runs a single-pass exposure-spill check to remove Gaussians buried under visible surfaces or projecting outside the target in multiple unobstructed views. |
| **Run edge refinement automatically** / **Joint fine-tune steps** | General on, Building off / 40 | Applies axis-aware boundary compression, then adjusts boundary scales and opacities. Set the step count to 0 for compression alone. |
| **Minimum scale ratio** / **Overflow view tolerance** | 0.40 / 0.70 | Sets the minimum scale retained during analytic compression and the fraction of visible views in which a Gaussian must overflow the mask to trigger compression. |
| **Enable unified background cleanup** / **Contour prune steps** | On / 160 | Hides the foreground, peels newly exposed interior object Gaussians on shared fit views, and prunes remaining outlines and contact shadows. |
| **Save background PLY** | Off | Also writes the cleaned scene to `background.ply`. The background preview is available in either setting. |

Under **Spatial support & cameras**, the defaults use a mask weight of 0.75 for depth estimation, 90% weighted coverage for the support radius, and the depth-adjusted center **T** with the projection-adjusted radius **r**. **Analyze result** opens the saved camera plan.

</details>

Inspect **Final Foreground**, **Final Background** and intermediate selections under **3D model**, and use **Analyze result** for per-frame masks and the saved spatial plan. Use **Rerun segmentation** for changes to the preset, camera planning or SAM/DINO thresholds. To adjust only the voting threshold, click **Update voting & hidden-BG filter**, then **Apply / update refinement** if desired. **Update background cleanup** reruns remnant removal for the current foreground.

Results are saved beside the input PLY by default (`--output-path` overrides this), including `segment.ply`, `selection.npz` and optionally `background.ply`. After interactive edits, check the subdirectory named by the `version` field in `active_version.json` for the latest outputs.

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

Open [http://localhost:7860](http://localhost:7860), enter the model and source paths, select a training view, annotate, and run the two-round segmentation. Optional voting, outlier filtering and ABR controls remain available. Results are saved under the model directory, and `segment.ply` represents the latest foreground result.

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