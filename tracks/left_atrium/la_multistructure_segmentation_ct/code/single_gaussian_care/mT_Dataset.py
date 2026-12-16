import torch
from torch.utils.data import Dataset
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetNumpy, nnUNetDatasetBlosc2
from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed
from nnunetv2.experiment_planning.plan_and_preprocess_api import preprocess_dataset
from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p, save_json, load_json, subfiles
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
import numpy as np
import nibabel as nib
import os
import shutil
from pathlib import Path
from typing import Optional, List


# ================= 自定义 PyTorch Dataset =================
class UnlabeledPreprocessedDataset(Dataset):
    """
    包装 nnUNet 的底层读取器，使其符合 PyTorch Dataset 接口。
    内部调用 nnUNetDatasetNumpy 或 nnUNetDatasetBlosc2 读取 .npz/.b2nd 文件。
    """
    def __init__(self, preprocessed_folder: str):
        # 自动检测文件格式
        file_extensions = set(os.path.basename(f).split('.')[-1] for f in subfiles(preprocessed_folder, join=False) if not f.endswith('.pkl'))
        if 'b2nd' in file_extensions:
            self._reader = nnUNetDatasetBlosc2(preprocessed_folder)
        else:
            self._reader = nnUNetDatasetNumpy(preprocessed_folder)
        self.identifiers = self._reader.identifiers

    def __len__(self):
        return len(self.identifiers)

    def __getitem__(self, idx):
        ident = self.identifiers[idx]
        # load_case 返回 (data, seg, seg_prev, properties)
        data, seg, seg_prev, props = self._reader.load_case(ident)
        # 转为 torch.Tensor，保留 float32 类型
        data_tensor = torch.from_numpy(data).float()
        # 无标签数据只需要 data，其他字段可忽略
        return {'data': data_tensor}


# ================= 修改后的 prepare_unlabeled_dataset =================
def prepare_unlabeled_dataset(
    raw_image_dir: str,
    dataset_id: int,
    dataset_name: str,
    reference_dataset_json: str,
    plans_identifier: str = 'nnUNetPlans',
    configuration: str = '3d_fullres',
    num_processes: int = 4,
    use_symlink: bool = True,
    modality_suffixes: Optional[List[str]] = None,
    force_preprocessing: bool = False,
) -> UnlabeledPreprocessedDataset:
    """
    全自动准备无标签数据集并返回可直接用于 DataLoader 的 Dataset。

    Returns:
        UnlabeledPreprocessedDataset 实例
    """
    # 已准备好的缓存可独立于原始 NIfTI 训练；完整核验后复用，避免旧路径依赖。
    cached_parent = Path(nnUNet_preprocessed) / f"Dataset{dataset_id + 10}_{dataset_name}"
    cached = cached_parent / "nnUNetPlans_3d_fullres"
    meta = cached_parent / "dataset.json"
    if not force_preprocessing and cached.is_dir() and meta.is_file():
        case_ids_cached = [p.name[:-5] for p in cached.glob("*.b2nd")
                           if not p.name.endswith("_seg.b2nd")]
        expected = int(load_json(str(meta)).get("numTraining", 0))
        ready = expected > 0 and len(case_ids_cached) == expected
        ready = ready and all((cached / f"{case}.pkl").is_file()
                              and (cached / f"{case}_seg.b2nd").is_file()
                              for case in case_ids_cached)
        if ready:
            print(f"⏩ 已核验并复用 {expected} 个无标签预处理缓存: {cached}")
            return str(cached), UnlabeledPreprocessedDataset(str(cached))

    # 1. 创建目录结构
    plan_id = dataset_id
    dataset_id = dataset_id + 10
    raw_dataset_dir = join(nnUNet_raw, f"Dataset{dataset_id}_{dataset_name}")
    images_tr_dir = join(raw_dataset_dir, "imagesTr")
    labels_tr_dir = join(raw_dataset_dir, "labelsTr")
    maybe_mkdir_p(images_tr_dir)
    maybe_mkdir_p(labels_tr_dir)

    # 2. 链接/复制图像文件
    src_files = sorted(Path(raw_image_dir).rglob("*.nii.gz"))
    if not src_files:
        raise FileNotFoundError(f"No .nii.gz files found in {raw_image_dir}")
    for src in src_files:
        dst = join(images_tr_dir, src.name)
        if os.path.exists(dst) or os.path.islink(dst):
            continue
        if use_symlink:
            try:
                os.symlink(src.resolve(), dst)
            except FileExistsError:
                # DDP 进程可能同时创建同一链接；指向相同源文件即可安全复用。
                dst_path = Path(dst)
                if not dst_path.is_symlink() or dst_path.resolve() != src.resolve():
                    raise
        else:
            shutil.copy2(src, dst)
    print(f"✅ 已链接/复制 {len(src_files)} 个图像文件至 {images_tr_dir}")

    # 3. 自动检测模态后缀（若未提供）
    if modality_suffixes is None:
        modality_suffixes = []
        first_stem = src_files[0].name.rsplit('_', 1)[0]  # 去掉 _0000.nii.gz
        for i in range(5):
            test_name = f"{first_stem}_{i:04d}.nii.gz"
            if os.path.exists(join(images_tr_dir, test_name)):
                modality_suffixes.append(f"_{i:04d}.nii.gz")
        if not modality_suffixes:
            raise RuntimeError("无法自动检测模态后缀，请手动指定 modality_suffixes。")
    print(f"🔍 检测到模态后缀: {modality_suffixes}")

    # 4. 提取样本 ID
    case_ids = set()
    for f in Path(images_tr_dir).iterdir():
        name = f.name
        for suffix in modality_suffixes:
            if name.endswith(suffix):
                case_id = name[: -len(suffix)]
                case_ids.add(case_id)
                break
    if not case_ids:
        raise RuntimeError("未找到任何有效样本")
    print(f"📁 发现 {len(case_ids)} 个样本")

    # 5. 生成全零标签并检查形状一致性
    for case_id in sorted(case_ids):
        label_path = join(labels_tr_dir, f"{case_id}.nii.gz")
        if os.path.exists(label_path):
            continue
        shapes, affines, headers = [], [], []
        for suffix in modality_suffixes:
            mod_path = join(images_tr_dir, f"{case_id}{suffix}")
            if not os.path.exists(mod_path):
                continue
            nii = nib.load(mod_path)
            shapes.append(nii.shape)
            affines.append(nii.affine)
            headers.append(nii.header)
        if len(shapes) == 0:
            raise RuntimeError(f"样本 {case_id} 没有任何模态文件！")
        if not all(s == shapes[0] for s in shapes):
            raise ValueError(f"样本 {case_id} 模态尺寸不一致: {shapes}")
        seg_data = np.zeros(shapes[0], dtype=np.int16)
        seg_nii = nib.Nifti1Image(seg_data, affines[0], headers[0])
        nib.save(seg_nii, label_path)
    print(f"✅ 已生成 {len(case_ids)} 个全零标签")

    # 6. 生成 dataset.json
    ref_json = load_json(reference_dataset_json)
    channel_names = ref_json.get("channel_names", {str(i): f"channel_{i}" for i in range(len(modality_suffixes))})
    dataset_json = {
        "channel_names": channel_names,
        "labels": {"background": 0},
        "numTraining": len(case_ids),
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": ref_json.get("overwrite_image_reader_writer", "NibabelIOWithReorient")
    }
    save_json(dataset_json, join(raw_dataset_dir, "dataset.json"))
    print(f"📄 dataset.json 已保存")

    # 7. 执行预处理
    folder_plan = list(Path(nnUNet_preprocessed).glob(f"Dataset{plan_id}_*"))[0]
    folder_preprocess = join(nnUNet_preprocessed, f"Dataset{dataset_id}_{dataset_name}")
    Path(folder_preprocess).mkdir(exist_ok=True)
    folder_preprocessed = os.path.join(folder_preprocess, "nnUNetPlans_3d_fullres")
    if not force_preprocessing and os.path.isdir(folder_preprocessed):
        print(f"⏩ 预处理结果已存在，跳过: {folder_preprocessed}")
    else:
        preprocessed_dir = join(folder_preprocess, f"{plans_identifier}{'.json'}")
        shutil.copy(join(folder_plan, 'nnUNetPlans.json'), preprocessed_dir)
        shutil.copy(join(raw_dataset_dir, "dataset.json"), join(folder_preprocess, f"dataset.json"))
        preprocess_dataset(
            dataset_id=dataset_id,
            plans_identifier=plans_identifier,
            configurations=[configuration],
            num_processes=[num_processes],
            verbose=True
        )

    # 8. 返回自定义 Dataset
    dataset = UnlabeledPreprocessedDataset(folder_preprocessed)
    print(f"🎉 无标签数据集准备完毕，共 {len(dataset)} 个样本。")
    return folder_preprocessed, dataset

def custom_collate_fn_Teacher(batch):
    """
    batch: List of tuples (image_choose, mask_choose, affine_mask2, save_path_nii, crop_offset_mask, tp_name)
    
    按照返回值的顺序组织 batch，并确保 batch 形式正确：
    - `image_choose` 和 `mask_choose` 会被 `stack` 成 Tensor
    - `affine_mask2`, `save_path_nii`, `crop_offset_mask`, `tp_name` 保持原格式，变成 list
    """
    batch_={}
    batch_['data'] = torch.stack([item['data'] for item in batch], dim=0)
    return batch_
