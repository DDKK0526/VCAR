# VCAR installation

[English overview](README.md) · [中文介绍](README.zh-CN.md)

## Environment

The reference development environment is Linux with Python 3.12, CUDA toolkit 11.8, PyTorch 2.7.0+cu118, torchvision 0.22.0+cu118, torchaudio 2.7.0+cu118, gsplat 1.5.3, Viser 1.1.0 and Transformers 5.7.0. These versions describe the working development environment, not a newly rebuilt clean-environment test.

```bash
git clone https://github.com/DDKK0526/VCAR.git
cd VCAR
conda create -n VCAR python=3.12 -y
conda activate VCAR
python -m pip install 'setuptools<82' wheel ninja
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu118
```

Use the VCAR environment for the commands below. On the GPU host, make sure the CUDA toolkit used to compile extensions matches the PyTorch CUDA build (11.8 for the commands above). The NVIDIA driver alone does not provide the compiler.

```bash
nvcc --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

If the toolkit is installed outside the default location, set `CUDA_HOME` to its installation directory and add `$CUDA_HOME/bin` to `PATH` before building or running gsplat. On first use gsplat may compile its extension for your GPU.

## SAM3 and Gaussian Splatting

Clone the upstream repositories into the VCAR root and use the revisions below. The Python import paths assume the directory names `sam3` and `gaussiansplatting`.

```bash
git clone https://github.com/facebookresearch/sam3.git sam3
git -C sam3 checkout a51b9f498c84824a94702cc289ed75d9cc544c64
python -m pip install -e ./sam3

git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git gaussiansplatting
git -C gaussiansplatting checkout 54c035f7834b564019656c3e3fcc3646292f727d
git -C gaussiansplatting submodule update --init --recursive
python -m pip install --no-build-isolation ./gaussiansplatting/submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation ./gaussiansplatting/submodules/simple-knn

python -m pip install -r requirements.txt
```

Apply `requirements.txt` after installing SAM3. It includes the runtime imports needed by the SAM service and DINO screening, and keeps NumPy below 2, both OpenCV distributions at 4.8.0.76, and setuptools below 82. The pinned SAM3 builder still imports `pkg_resources`. Avoid subsequently upgrading these packages independently of the CUDA extensions.

### SAM3 weights

Official source: [SAM3 repository](https://github.com/facebookresearch/sam3) · [Hugging Face weights](https://huggingface.co/facebook/sam3). Request access on the Hugging Face model page, then log in and download `sam3.pt` to **`sam3/weights/sam3.pt`**:

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir ./sam3/weights
```

Alternatively, download from [ModelScope](https://modelscope.cn/models/facebook/sam3) to the same directory:

```bash
python -m pip install modelscope
modelscope download --model facebook/sam3 --local_dir ./sam3/weights
```

### DINOv3 weights

Download a Transformers-format [facebook/dinov3-vitl16-pretrain-lvd1689m checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). Access requires accepting the model provider's conditions on its model page. After access is granted:

```bash
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local-dir ./checkpoints/dinov3-vitl16-pretrain-lvd1689m
```

Alternatively, download from [ModelScope](https://www.modelscope.cn/models/facebook/dinov3-vitl16-pretrain-lvd1689m) to the same directory:

```bash
python -m pip install modelscope
modelscope download --model facebook/dinov3-vitl16-pretrain-lvd1689m \
  --local_dir ./checkpoints/dinov3-vitl16-pretrain-lvd1689m
```

The viewer looks for the checkpoint in the download directory above by default. To use another location, pass the directory with `--dino-model-path` (or set `VCAR_DINOV3_MODEL_PATH`), or turn off **DINO foreground check** in the interface.


## Verify the installation

From the repository root, run the import and CLI checks first. Then start the two services using the quick start in the README.

```bash
export PYTHONPATH="$PWD:$PWD/gaussiansplatting${PYTHONPATH:+:$PYTHONPATH}"
python -c "import torch, gsplat, simple_knn, diff_gaussian_rasterization; print(torch.cuda.get_device_name(0))"
python seg_interactive_viewer.py --help
```
