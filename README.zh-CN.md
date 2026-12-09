<h1 align="center">VCAR</h1>

<p align="center"><b>Training-Free 3DGS Segmentation via View Completeness and Axis-Aware Boundary Refinement</b></p>

<p align="center">官方代码发布 · ACM Multimedia 2026</p>

<p align="center"><a href="https://arxiv.org/abs/2608.30870">论文</a> · <a href="https://drive.google.com/drive/folders/1g7k9FrohbMRiE1hOBcpCj46nEJyY5hUg?usp=drive_link">数据集</a> · <a href="Install.md">安装说明</a> · <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

[![原始 VCAR 方法框架](assets/vcar_framework.png)](assets/vcar_framework.png)

## 更新

> **[2026-12-09] 任意视角分割与移除升级**：升级任意视角分割与目标移除流程，通用预设默认采样视角精简至 26 帧，引入姿态可见门控与软权重视角投票、DINO 三区门控、单轮隐藏背景剥离、前景边界自动精修以及移除后的统一背景残影清理，可更精准、快速地分别导出前景物体与清理后的背景场景。欢迎[体验交互界面](#任意视角交互分割)

> **[2026-11-05] 交互分割扩展**：基于 VCAR 的思想，我们进一步开发了支持任意视角的交互版本。直接加载 3DGS PLY，选择视角、标注目标，即可提取对应的三维高斯。欢迎[体验交互界面](#任意视角交互分割)，并通过 [GitHub Issues](https://github.com/DDKK0526/VCAR/issues) 反馈使用情况

## 项目介绍

VCAR 利用视图完整性与轴向边界细化，对已训练的 3D Gaussian Splatting 场景进行物体分割。原始方法无需额外训练，仓库保留了训练视图分割入口与基准评测脚本，便于复现论文结果

交互扩展将多视图分割思想应用到用户自由选择的视角，无需原始训练相机或源图像，支持：

- 在浏览器中自由浏览，使用点、框或文本提示，并查看自动更新的 Query 掩码覆盖图
- 自动规划相机，结合多视图掩码筛查与连续证据投票完成分割
- 独立调整结果，查看三维阶段集合、逐帧掩码和空间规划

交互扩展中有两步可以使用优化。启用 DINO 筛查时，会固定特征网络，只针对当前物体拟合一个小型分类器。启用前景边界精修时，还会局部调整边界高斯的尺度和不透明度。

## 目录

- [安装说明](Install.md)
- [任意视角交互分割](#任意视角交互分割)
- [训练视图分割](#训练视图分割)
- [基准复现](#基准复现)
- [仓库结构](#仓库结构)
- [许可证](#许可证)
- [交流与支持](#交流与支持)
- [引用](#引用)

## 使用

### 任意视角交互分割

按照 [Install.md](Install.md) 完成安装后，在 VCAR 根目录执行以下命令。首先在第一个终端启动 SAM3 API：

```bash
python sam3_segment_api.py
```

服务默认监听 `http://localhost:8000`，可在 `http://localhost:8000/docs` 查看接口页面

在第二个终端启动 Viser：

```bash
python seg_interactive_viewer.py \
  --ply-path /path/to/point_cloud.ply
```

DINO 前景检查默认开启，程序默认从 `./checkpoints/dinov3-vitl16-pretrain-lvd1689m` 加载权重。若权重位于其他目录，可通过 `--dino-model-path`（或环境变量 `VCAR_DINOV3_MODEL_PATH`）指定；若不需要 DINO，可在界面中关闭 **DINO foreground check**，其余流程不依赖 DINO

打开 [http://localhost:8080](http://localhost:8080)，选择视角、标注目标并运行分割

提供两种分割预设（以下视角数均包含 Query）：

- **General (six-face)**：适用于家具、桌面物品、雕像等一般物体，采用六面采样（默认 26 帧），采用姿态可见门控与软权重视角投票，并默认开启前景边界自动精修
- **Large building (ring & contour prune)**：适用于建筑、体育馆等大物体，采用共 25 帧的双半环采样；Query 方向不适合时自动回退到同帧数的六面采样，默认关闭前景边界自动精修

设置 **Map up axis**，使用 **WASD/QE** 和鼠标浏览，点击 **Freeze View** 后添加点或框标注（按住 **Shift** 画框），确认绿色 Query 掩码，选择预设并点击 **Segment**。也支持文本提示，但不能与点／框混用

<details>
<summary>界面参数</summary>

下表默认值对应新会话，帧数包含 Query，空间长度使用输入模型的坐标单位

| 界面控件 | 默认值 | 用途 |
| --- | --- | --- |
| **Enable multi-view completion** | 开 | 从其他方向补充观察目标。使用通用预设时，关闭后可只用参考视角分割。 |
| **SAM predicted-IoU threshold** | 0.50 | 补充视角的掩码需要达到这一 SAM 质量分数，才能参与后续分割。 |
| **DINO foreground check** | 开 | 用参考视角学到的前景特征检查其他视角的 SAM 掩码。各像素可以提供前景证据、提供背景证据或弃权。 |
| **DINO positive threshold** / **DINO negative-exempt threshold** | 0.50 / 0.85 | 掩码内的像素，DINO 分数高于 0.50 才确认为前景。掩码外的像素，如果分数达到 0.85，则免投背景票。 |
| **Pose-gated soft view weighting** | 开 | 在六面采样中排除底面仰视与严重遮挡视角，并按全场景可见率与 DINO 一致性为保留视角赋软权重，用于加权投票与拟合视角选择。 |
| **Foreground contribution threshold** | 0.70 | 对每个高斯按视角权重汇总前景和背景证据。当前景贡献占两者之和的比例达到阈值时，该高斯进入初始前景。 |
| **Strip hidden & overflowing background** | 开 | 通过单轮外溢检查，剔除藏在可见表面之下或在多个无遮挡视角中投影越出目标轮廓的高斯。 |
| **Run edge refinement automatically** / **Joint fine-tune steps** | 通用开、建筑关 / 40 步 | 先沿高斯主轴压缩越界部分，再微调边界高斯的尺度和不透明度。步数设为 0 时只执行前一步。 |
| **Minimum scale ratio** / **Overflow view tolerance** | 0.40 / 0.70 | 前者规定沿主轴压缩后至少保留原尺度的多少。后者规定一个高斯在其可见视角中有多大比例出现越界时，才触发压缩。 |
| **Enable unified background cleanup** / **Contour prune steps** | 开 / 160 步 | 隐去前景后，在共享拟合视角上先剥离新露出的内部目标残留，再清理轮廓残边与接触阴影。 |
| **Save background PLY** | 关 | 勾选后额外导出移除目标后的场景 `background.ply`。两种设置都可以在界面中预览背景。 |

在 **Spatial support & cameras** 中，估计深度时掩码的默认权重为 0.75，确定目标支撑半径时取按贡献加权的 90% 分位数；相机规划默认使用经过深度校正的中心 **T** 和根据目标投影大小校正的半径 **r**。运行结束后，可在 **Analyze result** 中查看相机规划图。

</details>

在 **3D model** 中查看 **Final Foreground**、**Final Background** 和中间阶段集合，点击 **Analyze result** 可逐视角检查掩码与空间规划。若修改预设、相机规划或 SAM/DINO 阈值，点击 **Rerun segmentation** 重新运行；若仅调整投票阈值，点击 **Update voting & hidden-BG filter**，需要时再点击 **Apply / update refinement** 精修边界；点击 **Update background cleanup** 可按当前前景重算背景残留清理

结果默认保存在输入 PLY 所在目录（可用 `--output-path` 指定），包含前景模型 `segment.ply`、索引记录 `selection.npz` 以及可选的 `background.ply`；在界面中交互更新结果后，可按 `active_version.json` 的 `version` 字段读取对应子目录中的最新输出

默认端口为 **8080**（Viser）、**8081**（逐帧分析）、**8082**（空间规划），分别通过 `--port`、`--analysis-port` 和 `--spatial-port` 修改；远程使用时需转发这三个端口

### 训练视图分割

使用原始两轮分割流程时，需要训练好的 3DGS 模型目录，以及包含 RGB 图像和相机重建结果的原始场景目录。模型目录结构如下：

```text
<model_path>/
├── cfg_args
└── point_cloud/iteration_30000/point_cloud.ply
```

保持 SAM3 API 运行，启动原有 Gradio 界面：

```bash
export PYTHONPATH="$PWD:$PWD/gaussiansplatting:${PYTHONPATH:-}"
python seg_iter_gradio.py
```

打开 [http://localhost:7860](http://localhost:7860)，填写模型与源场景路径，选择训练视图、标注目标并运行两轮分割。可继续使用投票阈值调整、离群过滤和 ABR。结果保存在模型目录下，`segment.ply` 始终代表最新前景结果

## 基准复现

从 Google Drive 下载 [VCAR LERF-OVS 与 NVOS 基准数据包](https://drive.google.com/drive/folders/1g7k9FrohbMRiE1hOBcpCj46nEJyY5hUg?usp=drive_link)。数据包包含 iteration 30000 的已训练 3DGS 模型，解压后放置为：

```text
data/
├── lerf_ovs/
└── nvos/
```

数据目录内的 README 记录布局、来源和标注信息。提示与参数字段见 [LERF-OVS 配置说明](configs/lerf_ovs/README.md) 和 [NVOS 配置说明](configs/nvos/README.md)。复现使用这些配置，不使用交互扩展的默认参数

### LERF-OVS

整理后的 VCAR 数据包含81个目标、222张掩码。相较上游标注的24项调整记录在 `data/lerf_ovs/curation`；原始标注和 COLMAP 数据可从 [LangSplat LERF-OVS 数据包](https://drive.google.com/file/d/1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt/view) 获取

`teatime` 的 `hooves2`、`hooves3`、`three_cookies1`、`three_cookies2` 四行是端到端复现的临时占位，正式报告数字前请先按 [配置说明](configs/lerf_ovs/README.md) 复核提示并调参

保持 SAM3 API 运行：

```bash
export PYTHONPATH="$PWD:$PWD/gaussiansplatting:${PYTHONPATH:-}"
python eval_utils/run_lerf_ovs.py --dry-run
python eval_utils/run_lerf_ovs.py --output outputs/lerf_ovs
```

选择从0开始编号的配置行，或仅评估已有结果：

```bash
python eval_utils/run_lerf_ovs.py \
  --config configs/lerf_ovs/figurines.csv \
  --rows 0 3 7 --output outputs/lerf_ovs
python eval_utils/run_lerf_ovs.py --output outputs/lerf_ovs --evaluate-only
```

汇总指标保存到 `outputs/lerf_ovs/lerf_ovs_summary.csv`

### NVOS

默认 NVOS 实验均执行所要求的第二轮细分割。保持 SAM3 API 运行：

```bash
python eval_utils/run_nvos.py --dry-run
python eval_utils/run_nvos.py --output outputs/nvos
```

选择部分配置行或仅评估已有结果：

```bash
python eval_utils/run_nvos.py --rows 0 3 6 --output outputs/nvos
python eval_utils/run_nvos.py --output outputs/nvos --evaluate-only
```

汇总指标保存到 `outputs/nvos/nvos_summary.csv`

## 仓库结构

```text
VCAR/
├── seg_interactive_viewer.py  # 任意视角 Viser 交互入口
├── seg_analysis_viewer.py     # 已保存结果分析，无需 GPU
├── seg_iter_gradio.py         # 原始训练视图 Gradio 入口
├── sam3_segment_api.py        # 共用 SAM3 服务
├── seg_utils/                 # 分割、规划、渲染与界面
├── eval_utils/                # 基准运行与评测
├── configs/                   # LERF-OVS / NVOS 提示与参数
└── assets/                    # README 图片
```

## 许可证

本项目采用 [MIT License](LICENSE)

## 交流与支持

如果 VCAR 对您有帮助，欢迎[引用我们的论文](#引用)，并给项目点一个 **Star**。也欢迎扫描下方二维码添加微信，交流使用体验与研究想法

<center>
  <img src="assets/WeChatQR.png" alt="WeChat QR code" width="240" />
</center>

## 引用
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