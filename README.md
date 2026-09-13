<div id="top" align="center">

# ASD-VO: Adaptive Submap Decomposition for Endoscopic Visual Odometry

[Zhenwei Zhang](https://github.com/Zhangzw-99), [Lituan Wang](https://github.com/LTWangSCU), Ao Wang, Xiangbao Gong

School of Artificial Intelligence, Sichuan University

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/) [![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
</div>

ASD-VO is a robust monocular visual odometry method for colonoscopy videos. It prevents severely degraded frames from contaminating geometric optimization and separates unreliable intervals through adaptive submap decomposition. The method keeps the pretrained [DPVO](https://github.com/princeton-vl/DPVO) network frozen and improves its inference pipeline with degradation-aware frame selection, robust bundle adjustment, motion-based pose recovery, and numerical rollback.

## 🔍 Overview

ASD-VO detects frames with insufficient visual information before they enter the optimization graph. A prolonged degraded interval triggers a new submap when reliable observations recover, preventing errors from spreading across the interval.

<p align="center">
  <img src="assets/strategy.png" width="95%" alt="Frame selection and adaptive submap decomposition">
</p>

<p align="center"><em>Frame-quality signal, frame decisions, and recovery-triggered submap decomposition.</em></p>

The released pipeline provides:

- degradation-aware frame acceptance and rejection;
- adaptive temporal submaps for long unreliable intervals;
- Huber-weighted bundle adjustment and relative inverse-depth regularization;
- FP32 retry and rollback for unstable numerical states;
- CLiMB-compatible trajectories, sparse point clouds, and runtime output.

## 📊 Example

The following example is from the difficult `Seq_001_a` sequence. Adaptive splitting confines the influence of a degraded interval and reduces ATE from **3.805 mm** to **1.358 mm**.

| Without adaptive splitting | ASD-VO |
|:---:|:---:|
| <img src="assets/trajectory_without_asd.png" width="100%" alt="Trajectory without adaptive splitting"> | <img src="assets/trajectory_with_asd.png" width="100%" alt="Trajectory with adaptive splitting"> |
| ATE: 3.805 mm | **ATE: 1.358 mm** |

## 🛠️ Setup

The released environment uses Linux, Python 3.10, PyTorch 2.7.1, and CUDA 12.8.

Install the required system tools on Ubuntu or Debian:

```bash
sudo apt update
sudo apt install -y git curl unzip build-essential
```

Install an NVIDIA driver and Conda before continuing.

```bash
git clone https://github.com/Zhangzw-99/ASD-VO.git
cd ASD-VO

conda create -n asdvo python=3.10 pip -y
conda activate asdvo

pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install torch-scatter==2.1.2 --no-index \
  --find-links https://data.pyg.org/whl/torch-2.7.0+cu128.html
pip install -r requirements.txt
pip install setuptools wheel
conda install -c nvidia cuda-toolkit=12.8 -y
```

Clone the official DPVO repository into a new directory alongside `ASD-VO`. Visualization and classic retrieval loop closure are disabled in the released configuration, so DPVO's optional submodules are not required.

```bash
git clone --revision=859bbbfdac6c6185f345003b3c473901fcd13ace \
  https://github.com/princeton-vl/DPVO.git ../DPVO
```

Copy the nine modified DPVO files and the three ASD-VO runtime files into the cloned repository:

```bash
cp -a overrides/. ../DPVO/
cp climb/frame_selection.py ../DPVO/dpvo/frame_selection.py

mkdir -p ../DPVO/scripts
cp climb/run_climb_submission.py ../DPVO/scripts/run_climb_submission.py
cp configs/asd_vo.yaml ../DPVO/config/asd_vo.yaml
```

Compile the CUDA extensions in the activated `asdvo` environment. PyTorch locates the CUDA Toolkit through `nvcc` on the environment's executable path.

```bash
cd ../DPVO
mkdir -p thirdparty
curl -fL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip \
  -o eigen.zip
unzip -q eigen.zip -d thirdparty
python setup.py build_ext --inplace
cd ../ASD-VO
```

Follow the [official DPVO instructions](https://github.com/princeton-vl/DPVO#readme) to download the pretrained model. Place `dpvo.pth` at `../DPVO/ckpt/dpvo.pth`:

```bash
mkdir -p ../DPVO/ckpt
cp /path/to/downloaded/dpvo.pth ../DPVO/ckpt/dpvo.pth
```

## 🚀 Inference

Place all input videos in one directory:

```text
input/
├── video_a.mp4
└── video_b.mp4
```

The released calibration expects 4:3 MP4 videos. Other aspect ratios are rejected before inference.

Run ASD-VO:

Run the following commands from the `ASD-VO` directory. The first argument to `run.sh` is the DPVO directory; replace `../DPVO` with its actual path if you chose a different location.

```bash
conda activate asdvo
bash scripts/run.sh ../DPVO \
  --videos-root /path/to/input \
  --output-root /path/to/output
```

The default command runs five independent seeds for every video. To test one sequence with one run:

```bash
bash scripts/run.sh ../DPVO \
  --videos-root /path/to/input \
  --output-root /path/to/debug-output \
  --sequences video_a \
  --runs 1
```

## 📁 Output

```text
output/<video>/<run_id>/
├── 3D_maps/<map_id>/points3D.txt
├── camera_trajectory/cam_traj_map_<map_id>.txt
└── runtime.txt
```

Each submap has an independent coordinate system. The trajectory and point cloud with the same map ID share that coordinate system.

Trajectory rows use the following format:

```text
timestamp,name_image,tx,ty,tz,qw,qx,qy,qz
```

## 📂 Repository Structure

```text
.
├── climb/                     # Frame selection and CLiMB inference pipeline
├── configs/asd_vo.yaml        # Released configuration
├── overrides/                 # Nine modified DPVO source files
└── scripts/run.sh
```

## 📖 Citation

If you find ASD-VO useful, please cite:

```bibtex
@misc{zhang2026asdvo,
  title  = {ASD-VO: Adaptive Submap Decomposition for Endoscopic Visual Odometry},
  author = {Zhang, Zhenwei and Wang, Lituan and Wang, Ao and Gong, Xiangbao},
  year   = {2026},
  url    = {https://github.com/Zhangzw-99/ASD-VO}
}
```

Please also cite the original DPVO and DPV-SLAM papers.

## 🙏 Acknowledgements

ASD-VO is built on [DPVO](https://github.com/princeton-vl/DPVO) and its DPV-SLAM extensions. We thank the authors for releasing their code and pretrained models.

## 📄 License

This project is released under the [MIT License](LICENSE). The modified DPVO files follow the upstream license included in [licenses/DPVO-LICENSE](licenses/DPVO-LICENSE).
