<h1 align="center">VCAR</h1>

<p align="center"><b>Training-Free 3DGS Segmentation via View Completeness and Axis-Aware Boundary Refinement</b></p>

<p align="center">官方代码发布 · ACM Multimedia 2026</p>

<p align="center"><a href="https://arxiv.org/abs/2608.30870">论文</a> · <a href="https://drive.google.com/drive/folders/1g7k9FrohbMRiE1hOBcpCj46nEJyY5hUg?usp=drive_link">数据集</a> · <a href="Install.md">安装说明</a> · <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a></p>

[![原始 VCAR 方法框架](assets/vcar_framework.png)](assets/vcar_framework.png)

## 更新

> **[2026-11-05] 交互分割扩展**：基于 VCAR 的思想，我们进一步开发了支持任意视角的交互版本。直接加载 3DGS PLY，选择视角、标注目标，即可提取对应的三维高斯。欢迎[体验交互界面](#任意视角交互分割)，并通过 [GitHub Issues](https://github.com/DDKK0526/VCAR/issues) 反馈使用情况

## 项目介绍

VCAR 利用视图完整性与轴向边界细化，对已训练的 3D Gaussian Splatting 场景进行物体分割。原始方法无需额外训练，仓库保留了训练视图分割入口与基准评测脚本，便于复现论文结果

交互扩展将多视图分割思想应用到用户自由选择的视角，无需原始训练相机或源图像，支持：

- 在浏览器中自由浏览，使用点、框或文本提示，并查看自动更新的 Query 掩码覆盖图
- 自动规划相机，结合多视图掩码筛查与连续证据投票完成分割
- 独立调整结果，查看三维阶段集合、逐帧掩码和空间规划

扩展版本加入了原论文之外的规划和聚合策略。其中，可选的 DINO 筛查会冻结骨干网络，并针对当前 Query 拟合小型线性分类头，因此开启该选项后的流程并非完全免训练，但不会重新训练 3DGS 场景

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
  --ply-path /path/to/point_cloud.ply \
  --dino-model-path ./checkpoints/dinov3-vitl16-pretrain-lvd1689m
```

DINO 本地前景检查默认开启。若尚未下载权重，请传入上面的检查点目录（或设置 `VCAR_DINOV3_MODEL_PATH`），或在界面中关闭 **DINO local foreground check**；其余流程不依赖 DINO

打开 **[http://localhost:8080](http://localhost:8080)**，选择视角、标注目标并运行分割

提供两种分割预设：

- **General (six-face)**：适用于桌面物品、雕像等一般物体，采用六面采样，默认32帧，不启用完整场景背景否决
- **Large building (rendered evidence)**：适用于建筑、体育馆等大物体，采用共25帧的双半环采样，并启用完整场景背景核查；Query 方向不适合时自动回退到六面采样

设置 **Map up axis**，使用 **WASD/QE** 和鼠标浏览，点击 **Freeze View** 后添加点或框标注（按住 **Shift** 画框），确认绿色 Query 掩码，选择预设并点击 **Segment**。也支持文本提示，但不能与点／框混用

<details>
<summary>界面参数</summary>

下表默认值对应新会话，帧数包含 Query，空间长度使用输入模型的坐标单位

| 参数 | 默认值 | 含义 |
|---|---|---|
| **Enable completion** | 开 | 启用多视图补全；General 关闭后仅执行 Query 分割 |
| **Six-face SAM frames (including query)** | 32 | 总采样帧数，Building 固定为25帧 |
| **SAM predicted-IoU threshold** | 0.5 | 补充视图掩码参与分割所需的最低 SAM 质量分数 |
| **DINO local foreground check** | 开 | 使用冻结 DINO 特征和 Query 专属分类头检查补充视图前景，撤回不通过的正证据 |
| **DINO foreground threshold** | 0.5 | DINO 保留前景证据的分数阈值 |
| **Rendered Query votes (three-state)** | General 关；Building 开 | 在三值投票中启用渲染 Query 证据；连续投票始终使用该证据 |
| **Multi-view background veto** | General 关；Building 开 | 通过额外的完整场景渲染和 SAM 掩码否决背景候选 |
| **Depth mask weight α** | 0.75 | 深度带估计中掩码与前景点邻域的贡献权重分别为 α、1−α；无有效点证据时实际 α 为1 |
| **Support R coverage (%)** | 90 | 定义支持半径 R 的距离分位数，按掩码贡献加权 |
| **Camera planning center** | T | C 为估计支持中心，T 为深度调整中心，与半径选择独立 |
| **Camera planning radius** | r | R 为支持半径，r 为投影调整半径；表示规划尺度，不是相机轨道半径 |
| **Projection scale k** | 0.75 | 计算 r 时使用的掩码投影范围系数 |
| **Center depth scale β** | 0.35 | 通过 βr 设置相对前表面的中心深度先验 |
| **Deeper-peak guard** | 开 | 利用检测到的更深密度峰限制中心深度 |
| **Voting method** | Continuous evidence | 连续贡献聚合或离散三值投票 |
| **Foreground contribution share** / **Multi-view voting threshold** | 0.7 | 保留候选所需的前景占比；Building 的三值默认阈值为1.0 |
| **Enable 3D connectivity** | 开 | 保留 Voting: Saved 中与强证据核心连通的候选，不包含 Unknown |
| **Core minimum positive views** | 4 | 核心候选所需的最少离散正票视图数 |
| **Core minimum view separation (deg)** | 45° | 核心候选至少一对正票视图所需的夹角；最少视图数为1时不要求夹角 |
| **Connectivity radius / Gaussian scale** | 1.2 | 核心高斯最大尺度的75%分位值所乘的连接距离系数 |
| **ABR minimum compression** | 0.2 | 压缩后轴尺度相对原尺度的最小保留比例 |
| **ABR overflow tolerance** | 0.2 | 执行边界压缩所需的越界视图比例阈值 |
| **Apply ABR after segmentation** | 关 | 分割完成后自动执行 ABR |
| **Save background model** | 关 | 导出 `background.ply`，界面查看 Final Background 不需要开启 |

规划、补全、SAM 或 DINO 修改通过 **Rerun segmentation with current settings** 生效。**Update voting** 复用已保存证据并撤销连通／ABR；**Update connectivity** 使用最近确认的投票结果。ABR 使用独立的 **Apply / update ABR** 和 **Remove ABR** 按钮

</details>

在 **3D model** 中查看 **Final Foreground**、**Final Background** 和中间阶段集合。**Analyze result** 提供逐帧掩码与空间规划查看，也可输入历史实验目录。结果默认保存在输入 PLY 所在目录（可用 `--output-path` 指定），`segment.ply` 为最新前景，`planning/` 保存对应空间规划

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

打开 **http://localhost:7860**，填写模型与源场景路径，选择训练视图、标注目标并运行两轮分割。可继续使用投票阈值调整、离群过滤和 ABR。结果保存在模型目录下，`segment.ply` 始终代表最新前景结果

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