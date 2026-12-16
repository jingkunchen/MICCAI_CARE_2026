# CARE2026 MyoPS Docker

CARE 2026 Myocardium Track — MyoPS（Myocardial Pathology Segmentation）任务的 Docker 推理环境与构建说明。

本仓库用于保存和复现最终提交的 Dockerfile。镜像按照 CARE 2026 Docker 提交规范设计：以只读方式读取 `/input`，将预测结果写入 `/output`，全程非交互运行，完成后自动退出。

## Dockerfile 地址

最后提交的 Dockerfile 位于 Hugging Face 仓库：

- 仓库地址：<https://huggingface.co/ChenxWang/CARE2026-myops-docker>
- Dockerfile 地址：<https://huggingface.co/ChenxWang/CARE2026-myops-docker/blob/main/Dockerfile>

如需复现构建，可直接克隆该仓库：

```bash
git clone https://huggingface.co/ChenxWang/CARE2026-myops-docker.git
cd CARE2026-myops-docker
```

## 目录结构

典型仓库结构如下，具体文件以实际提交为准：

```text
CARE2026-myops-docker/
├── Dockerfile
├── requirements.txt
├── README.md
└── ...
```

## 构建镜像

在包含 `Dockerfile` 的目录下执行：

```bash
docker build -t care2026-myops:latest .
```

如果组织方以镜像压缩包形式分发，则使用：

```bash
docker load -i CARE2026-myops-docker.tar.gz
```

## 运行推理

### 标准运行方式

```bash
docker run --rm \
  -v /path/to/myops-test-data:/input:ro \
  -v /path/to/output_dir:/output \
  care2026-myops:latest
```

说明：

- `/input` 以只读模式挂载，容器不会修改输入数据。
- `/output` 需要可写，预测结果将写入该目录。
- 容器默认以非交互模式运行，无需用户输入。
- 如果 `Dockerfile` 中已定义 `ENTRYPOINT`，上述命令可直接运行；如果仅定义了 `CMD`，请根据实际入口脚本在命令末尾追加执行命令。

### CPU / GPU 说明

CARE 2026 Myocardium Track 默认按 CPU 兼容方式提交。上述命令不额外指定 GPU 即可运行。

如实际推理需要 GPU，可在运行命令前增加 `--gpus all`：

```bash
docker run --rm --gpus all \
  -v /path/to/myops-test-data:/input:ro \
  -v /path/to/output_dir:/output \
  care2026-myops:latest
```

## 输入格式

`/input` 目录结构遵循 CARE 2026 Myocardium Track 规范：

```text
/input/
└── myops/
    ├── Case1021_C0.nii.gz
    ├── Case1021_LGE.nii.gz
    ├── Case1021_T2.nii.gz
    └── ...
```

每个病例包含 C0、LGE、T2 三个模态的 `.nii.gz` 文件，文件名以 `CaseXXXX_<modality>.nii.gz` 命名。容器运行时会自动扫描 `/input/myops/` 下的病例并逐个执行推理。

## 输出格式

预测结果写入 `/output/myops/`，每个病例输出一个 `.nii.gz` 分割掩膜：

```text
/output/
└── myops/
    ├── Case1021_pred.nii.gz
    ├── Case1022_pred.nii.gz
    └── ...
```

输出文件名与输入病例一一对应，后缀为 `_pred.nii.gz`。标签值与训练阶段保持一致，具体标签映射以仓库内代码或 `Dockerfile` 中的定义为准。

## 本地验证

构建镜像后，可使用样例数据做冒烟测试：

```bash
docker build -t care2026-myops:local .

docker run --rm \
  -v $(pwd)/sample_input:/input:ro \
  -v $(pwd)/sample_output:/output \
  care2026-myops:local
```

确认 `/output/myops/` 下生成对应的 `*_pred.nii.gz` 文件且运行过程无报错，即表示容器可正常工作。

## 技术栈

- 基础镜像：以 `Dockerfile` 第一行定义为准
- 推理框架：PyTorch / MONAI / nnU-Net 风格流水线，以实际提交代码为准
- 预处理：重采样、归一化、模态对齐等由容器入口脚本完成
- 后处理：连通域分析、标签映射等在输出前执行

具体依赖版本见仓库内 `Dockerfile` 与 `requirements.txt`。

## 提交信息

- 挑战赛：CARE 2026
- 赛道：Myocardium Track
- 任务：MyoPS
- 提交形式：Docker
- Dockerfile 地址：<https://huggingface.co/ChenxWang/CARE2026-myops-docker>

## 许可

本仓库中的推理代码与 Docker 构建文件采用 Apache-2.0 许可。模型权重与训练数据的使用条款以原数据集和挑战赛规定为准。