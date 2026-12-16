import numpy as np
import torch
import torch.nn.functional as F
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss, DC_and_BCE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
import os
from copy import deepcopy
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from mT_Dataset import *

class G_M_B_T_trainer(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 500 #500
        #Meanteacher参数
        self.mseloss = None
        self.teacher_network = None 
        self.epoch_student = 80 #80
        self.rampup_length = 200 #200
        self.consistency_weight_max = 100
        self.ema_momentum = 0.999 #0.999
        self.train_loader_unlabeled = None
        #Boundary Loss参数
        self.initial_boundary_weight = 0.01 #0.01
        self.final_boundary_weight = 1.0
        self.boundary_weight_rampup_epochs = 200 #200
        self.deep_supervision_weights = None  # 将在 _build_loss 中赋值
    
    def initialize(self):
        """
        只修改了三点：
        1. 构建学生网络后，立即深拷贝得到教师网络并冻结 + eval
        2. 不对教师网络做 DDP 包装
        3. 不编译教师网络（可选，这里保持安全不编译）
        """
        if not self.was_initialized:
            # ---- 以下完全复制自 nnUNetTrainer.initialize，仅改动标记处 ----
            self._set_batch_size_and_oversample()

            self.num_input_channels = determine_num_input_channels(
                self.plans_manager, self.configuration_manager, self.dataset_json
            )

            self.network = self.build_network_architecture(
                self.plans_manager,
                self.configuration_manager,
                self.num_input_channels,
                self.label_manager.num_segmentation_heads,
                self.enable_deep_supervision
            ).to(self.device)

            # =================== 均值教师新增：创建并冻结教师网络 ===================
            self.teacher_network = deepcopy(self.network).to(self.device)
            for p in self.teacher_network.parameters():
                p.requires_grad = False
            self.teacher_network.eval()
            # ====================================================================

            if self._do_i_compile():
                self.print_to_log_file('Using torch.compile...')
                self.network = torch.compile(self.network)
                self.teacher_network = torch.compile(self.teacher_network)

            self.optimizer, self.lr_scheduler = self.configure_optimizers()

            if self.is_ddp:
                self.network = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.network)
                self.network = DDP(self.network, device_ids=[self.local_rank])
                # =================== 均值教师修改：教师网络不进入 DDP ===================
                # 原本这里会对 teacher_network 也做 SyncBN + DDP，现已删除

            # 损失函数（请在你的子类中实现 _build_loss）
            self.loss, self.mseloss = self._build_loss()

            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

            self.was_initialized = True
            logger_config_hparas = {
                "initial_lr": self.initial_lr,
                "weight_decay": self.weight_decay,
                "oversample_foreground_percent": self.oversample_foreground_percent,
                "probabilistic_oversampling": self.probabilistic_oversampling,
                "num_iterations_per_epoch": self.num_iterations_per_epoch,
                "num_val_iterations_per_epoch": self.num_val_iterations_per_epoch,
                "num_epochs": self.num_epochs,
                "enable_deep_supervision": self.enable_deep_supervision,
                "batch_size": self.configuration_manager.batch_size
            }
            self.logger.update_config({"hparas": logger_config_hparas})
        else:
            raise RuntimeError("早就初始化啦")

    def compute_signed_distance_map(self, mask: torch.Tensor) -> torch.Tensor:
        """
        自动处理各种输入形状：
        - 2D: (B, H, W) 或 (B, 1, H, W)
        - 3D: (B, H, W, D) 或 (B, 1, H, W, D)
        返回形状与输入空间部分一致（压缩掉多余的通道维）
        """
        # 保存原始空间维度数，用于最后恢复
        if mask.ndim == 5 and mask.shape[1] == 1:       # (B,1,H,W,D) -> 3D
            mask = mask.squeeze(1)                       # (B,H,W,D)
        elif mask.ndim == 4 and mask.shape[1] == 1:     # (B,1,H,W) -> 2D
            mask = mask.squeeze(1)                       # (B,H,W)

        if mask.ndim not in (3, 4):
            raise ValueError(f"Unsupported mask shape: {mask.shape}. Expected 3D or 4D after squeezing channels.")

        try:
            from kornia.contrib import distance_transform
            mask_float = mask.float()
            if mask.ndim == 4:                           # 3D: (B, H, W, D) -> kornia 需要 (B, 1, D, H, W)
                mask_float = mask_float.permute(0, 3, 1, 2).unsqueeze(1)  # (B, 1, D, H, W)
            else:                                        # 2D: (B, H, W) -> (B, 1, H, W)
                mask_float = mask_float.unsqueeze(1)     # (B, 1, H, W)

            dist_fg = distance_transform(mask_float)
            dist_bg = distance_transform(1 - mask_float)
            sdm = -(dist_bg - dist_fg)  #取反，kornia的distance_transform计算的是到值为1的距离

            if mask.ndim == 4:                           # 还原为 (B, H, W, D)
                sdm = sdm.squeeze(1).permute(0, 2, 3, 1)
            else:
                sdm = sdm.squeeze(1)
            
            # self._print_sdm_stats(sdm, mask, backend='kornia')
            return sdm

        except ImportError:
            from scipy.ndimage import distance_transform_edt
            cpu_masks = mask.detach().cpu().numpy()
            sdm_list = []
            for m in cpu_masks:
                dist_fg = distance_transform_edt(m)
                dist_bg = distance_transform_edt(1 - m)
                sdm_list.append(torch.from_numpy(dist_bg - dist_fg).to(mask.device))
                
            sdm_batch = torch.stack(sdm_list, dim=0)
            # self._print_sdm_stats(sdm_batch, mask, backend='scipy')
            return torch.stack(sdm_list, dim=0)
        
    def _print_sdm_stats(self, sdm: torch.Tensor, mask: torch.Tensor, backend: str):
        """
        诊断 SDM 符号：取第一个样本检查。
        若某类别在 mask 中无像素，则跳过该类别的检查。
        """
        sdm_sample = sdm[0]
        mask_sample = mask[0].bool()

        # 检查是否有前景像素
        if mask_sample.sum() == 0:
            self.print_to_log_file(f"[SDM Check] Backend: {backend} | No foreground pixels in sample 0, skip check.")
            return

        fg_mean = sdm_sample[mask_sample].mean().item()
        bg_mean = sdm_sample[~mask_sample].mean().item()
        fg_min  = sdm_sample[mask_sample].min().item()
        bg_max  = sdm_sample[~mask_sample].max().item()

        self.print_to_log_file(
            f"[SDM Check] Backend: {backend} | "
            f"fg_mean: {fg_mean:.4f} (expect <0) | bg_mean: {bg_mean:.4f} (expect >0) | "
            f"fg_min: {fg_min:.4f} | bg_max: {bg_max:.4f}"
        )

        if fg_mean > 0 or bg_mean < 0:
            self.print_to_log_file("⚠️ SDM 符号可能反转！预期 fg_mean<0, bg_mean>0")
        else:
            self.print_to_log_file("✅ SDM 符号正确（内部负，外部正）")
            
    def _build_loss(self):
        # 继承原损失（Dice + CE）
        if self.label_manager.has_regions:
            loss = DC_and_BCE_loss({},
                                   {'batch_dice': self.configuration_manager.batch_dice,
                                    'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                                   use_ignore_label=self.label_manager.ignore_label is not None,
                                   dice_class=MemoryEfficientSoftDiceLoss)
        else:
            loss = DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice,
                                   'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1, weight_dice=1,
                                  ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)

        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)

        # 深监权重（与基类一致，但额外保存供 train_step 使用）
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            self.deep_supervision_weights = weights  # 保存深监权重
            loss = DeepSupervisionWrapper(loss, weights)
        else:
            self.deep_supervision_weights = None
        
        mse_loss = nn.MSELoss()
        return loss, mse_loss

    def boundary_loss(self, pred_softmax: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred_softmax: (B, C, H, W) 或 (B, C, H, W, D)
        target: 长整型标签，形状可能为 (B, H, W), (B, H, W, D) 或带通道维 (B, 1, H, W, D)
        """
        # --- 处理可能的通道维 ---
        if target.ndim == pred_softmax.ndim and target.shape[1] == 1:
            target = target.squeeze(1)                # (B, 1, H, W[, D]) -> (B, H, W[, D])
        # --------------------------

        # 处理 ignore label
        ignore_mask = None
        if self.label_manager.ignore_label is not None:
            ignore_mask = (target != self.label_manager.ignore_label).float()
            target = target.clone()
            target[target == self.label_manager.ignore_label] = 0

        num_classes = pred_softmax.shape[1]
        loss = 0.0
        for c in range(1, num_classes):
            target_c = (target == c).float()          # 形状 (B, H, W[, D])
            sdm = self.compute_signed_distance_map(target_c.bool())
            pred_c = pred_softmax[:, c]               # (B, H, W[, D])
            per_pixel = sdm * pred_c
            if ignore_mask is not None:
                per_pixel = per_pixel * ignore_mask
                valid_pixels = ignore_mask.sum() + 1e-9
                loss += per_pixel.sum() / valid_pixels
            else:
                loss += per_pixel.mean()
        return loss / (num_classes - 1)

    def _create_unlabeled_dataloader(self):
        parts = self.output_folder.split(os.sep)
        self.dataset_name = parts[-3] if len(parts) >= 3 else 'Unknown'
        folder_dataset_output = os.path.join(os.environ['nnUNet_raw'], self.dataset_name)
        self.dataset_id = int(self.dataset_name.replace('Dataset', '').split('_')[0])
        
        unlabeled_folder, self.unlabeled_dataset = prepare_unlabeled_dataset(
        raw_image_dir=os.path.join(folder_dataset_output, 'images_unlabeled'),
        dataset_id=self.dataset_id,
        dataset_name="Unlabeled",
        reference_dataset_json=os.path.join(folder_dataset_output, 'dataset.json'),
        plans_identifier="nnUNetPlans",
        configuration="3d_fullres",
        num_processes=8
        )

        # 1. 创建底层数据集对象（nnUNetDatasetNumpy/Blosc2）
        dataset_class = infer_dataset_class(unlabeled_folder)
        unlabeled_dataset = dataset_class(unlabeled_folder)

        # 2. 获取训练增强变换（与有标签数据完全一致）
        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        rotation_for_DA, do_dummy_2d, init_patch_size, mirror_axes = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        # 3. 构建 nnUNetDataLoader（自动随机 patch 采样 + 基础增强）
        dl_unlabeled = nnUNetDataLoader(
            unlabeled_dataset,
            self.configuration_manager.batch_size,
            init_patch_size,
            patch_size,
            self.label_manager,               # 使用原始 label_manager（全零标签不影响）
            oversample_foreground_percent=0,  # 无前景，均匀采样
            sampling_probabilities=None,
            pad_sides=None,
            transforms=tr_transforms
        )

        # 4. 包装为多线程增强器（与 self.dataloader_train 结构相同）
        num_proc = get_allowed_n_proc_DA()
        if num_proc == 0:
            self.dataloader_unlabeled = SingleThreadedAugmenter(dl_unlabeled, None)
        else:
            self.dataloader_unlabeled = NonDetMultiThreadedAugmenter(
                dl_unlabeled, None,
                num_processes=num_proc,
                num_cached=max(6, num_proc // 2),
                seeds=None,
                pin_memory=self.device.type == 'cuda',
                wait_time=0.002
            )

        # 预热（避免第一个 batch 慢）
        _ = next(self.dataloader_unlabeled)
    
        # 构造 DataLoader（DDP 兼容）
        # if self.is_ddp:
        #     sampler = DistributedSampler(self.unlabeled_dataset)
        #     shuffle = False
        # else:
        #     sampler = None
        #     shuffle = True
        
        # self.dataloader_unlabeled = DataLoader(
        #     self.unlabeled_dataset,
        #     batch_size=self.configuration_manager.batch_size,
        #     sampler=sampler,
        #     shuffle=shuffle,
        #     num_workers=8,
        #     collate_fn=custom_collate_fn_Teacher,  # 您的 collate 函数
        #     pin_memory=True)

    def on_train_start(self):
        # 创建无标签数据迭代器
        self._create_unlabeled_dataloader()
        self.unlabeled_iter = iter(self.dataloader_unlabeled)
        super().on_train_start()  # 调用父类（如果有）

    def on_epoch_start(self):
        """
        在每个epoch开始时：
        - 若 current_epoch == epoch_student，将学生网络权重复制给教师。
        - 计算一致性权重 lambda_cons（保存为 self.current_lambda_cons）
        """
        # 教师权重初始化（只做一次）
        if self.current_epoch == self.epoch_student:
            if self.is_ddp:
                self.teacher_network.load_state_dict(self.network.module.state_dict())
            else:
                self.teacher_network.load_state_dict(self.network.state_dict())
            self.teacher_network.eval()  # 确保eval模式
            self.print_to_log_file(f"Teacher initialized from student at epoch {self.current_epoch}")

        # 计算 ramp-up
        if self.current_epoch < self.epoch_student:
            self.current_lambda_cons = 0.0
        else:
            rampup = self.sigmoid_rampup(self.current_epoch - self.epoch_student, self.rampup_length)
            self.current_lambda_cons = self.consistency_weight_max * rampup

        super().on_epoch_start()  # 父类可能打印日志等

    def sigmoid_rampup(self, epoch, rampup_length):
        if rampup_length == 0:
            return 1.0
        else:
            epoch = max(0, epoch)
            phase = min(1.0, epoch / rampup_length)
            return np.exp(-5 * (1.0 - phase) ** 2)   # 示例：高斯ramp-up

    def on_train_epoch_start(self):
        self.unlabeled_iter = iter(self.dataloader_unlabeled)
        super().on_train_epoch_start()

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            # 原损失（DiceCE）
            loss_ce_dice = self.loss(output, target)

            # 计算边界损失（动态权重）
            current_epoch = self.current_epoch
            if current_epoch < self.boundary_weight_rampup_epochs:
                alpha = current_epoch / self.boundary_weight_rampup_epochs
            else:
                alpha = 1.0
            boundary_weight = self.initial_boundary_weight + alpha * (
                    self.final_boundary_weight - self.initial_boundary_weight)

            # 对每个深度监督输出计算边界损失
            if not isinstance(output, list):
                output = [output]
                target = [target]
            boundary_loss_total = 0.0
            for o, t, w in zip(output, target, self.deep_supervision_weights if self.enable_deep_supervision else [1.0]):
                pred_softmax = F.softmax(o, dim=1)
                b_loss = self.boundary_loss(pred_softmax, t)
                boundary_loss_total += w * b_loss
            total_loss = loss_ce_dice + boundary_weight * boundary_loss_total
            
            # 均值教师：无标签数据 + 多尺度一致性损失
            if getattr(self, 'current_lambda_cons', 0) > 0:
                try:
                    batch_u = next(self.unlabeled_iter)
                except StopIteration:
                    self.unlabeled_iter = iter(self.dataloader_unlabeled)
                    batch_u = next(self.unlabeled_iter)

                images_u = batch_u['data'].to(self.device, non_blocking=True)

                # 不对称增强：学生额外扰动，教师保持原样
                teacher_input = images_u
                student_input = self._student_extra_perturb(images_u)  # 您定义的额外增强函数

                # 学生前向
                student_u_out = self.network(student_input)
                # 教师前向
                with torch.no_grad():
                    teacher_u_out = self.teacher_network(teacher_input)

                # 确保输出为列表（若非深监，包装为列表）
                if not isinstance(student_u_out, list):
                    student_u_out = [student_u_out]
                    teacher_u_out = [teacher_u_out]

                # 多尺度一致性损失：每个尺度计算 MSE(softmax(student), softmax(teacher))，并加权求和
                cons_loss = 0.0
                # 权重复用监督损失的深监权重（最深输出权重最大，最低分辨率权重接近0）
                weights = self.deep_supervision_weights if self.enable_deep_supervision else [1.0]
                for s_out, t_out, w in zip(student_u_out, teacher_u_out, weights):
                    # 在 softmax 后计算 MSE，更稳定
                    s_prob = F.softmax(s_out, dim=1)
                    t_prob = F.softmax(t_out, dim=1)
                    cons_loss += w * self.mseloss(s_prob, t_prob)

                # 加入总损失
                # print(f"ce_dice_loss:{loss_ce_dice}")
                # print(f"boundary loss:{boundary_weight * boundary_loss_total}")
                # print(f"均值教师损失:{self.current_lambda_cons * cons_loss}")
                total_loss = total_loss + self.current_lambda_cons * cons_loss

        if self.grad_scaler is not None:
            self.grad_scaler.scale(total_loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
            
        self._update_teacher()

        return {'loss': total_loss.detach().cpu().numpy()}
    
    def _update_teacher(self):
        """teacher = momentum * teacher + (1 - momentum) * student"""
        student_state = self.network.module.state_dict() if self.is_ddp else self.network.state_dict()
        teacher_state = self.teacher_network.state_dict()
        for key in teacher_state:
            if 'num_batches_tracked' not in key:
                teacher_state[key].data.mul_(self.ema_momentum).add_(student_state[key].data, alpha=1 - self.ema_momentum)
        # 同步 BN buffers（可选但推荐）
        for key, buf in self.teacher_network.named_buffers():
            if 'running_mean' in key or 'running_var' in key:
                student_buf = self.network.module.get_buffer(key) if self.is_ddp else self.network.get_buffer(key)
                buf.data.copy_(student_buf.data)
                
    def _student_extra_perturb(self, x: torch.Tensor) -> torch.Tensor:
        """
        在学生输入上施加额外扰动，用于 Mean Teacher 的一致性训练。
        包含：
        1. 高斯噪声（已有）
        2. Gamma 校正（改进版，可处理负值）
        假设 x 的形状为 (B, C, H, W) 或 (B, C, H, W, D)。
        """
        # 1. 高斯噪声
        if not hasattr(self, 'student_noise_std'):
            self.student_noise_std = 0.02
        noise = torch.randn_like(x) * self.student_noise_std
        x = x + noise

        # 2. Gamma 校正（适用于负值）
        if not hasattr(self, 'student_gamma_range'):
            self.student_gamma_range = (0.7, 1.3)  # Gamma 值范围

        # 对每个样本独立处理，保持与 batch 中其他样本的强度范围兼容
        batch_size = x.shape[0]
        for b in range(batch_size):
            img = x[b]  # (C, H, W[, D])
            # 计算当前样本的全局最小值，用于平移到非负
            img_min = img.min()
            img_shifted = img - img_min  # 全部 >=0
            # 避免除零
            img_max = img_shifted.max()
            if img_max < 1e-8:
                continue  # 全黑图像，跳过 Gamma 校正
            img_norm = img_shifted / img_max  # 映射到 [0, 1]

            # 随机 Gamma 值
            gamma = self.student_gamma_range[0] + \
                    (self.student_gamma_range[1] - self.student_gamma_range[0]) * torch.rand(1, device=x.device)
            # 应用 Gamma 校正
            img_gamma = img_norm ** gamma

            # 反向映射回原始数值范围
            img_corrected = img_gamma * img_max + img_min
            x[b] = img_corrected

        return x

    def on_train_end(self):
        # 关闭无标签数据的多线程增强器
        if self.dataloader_unlabeled is not None and isinstance(
            self.dataloader_unlabeled, (NonDetMultiThreadedAugmenter, MultiThreadedAugmenter)
        ):
            # 静默关闭，避免日志污染
            import sys, os
            old_stdout = sys.stdout
            with open(os.devnull, 'w') as f:
                sys.stdout = f
                self.dataloader_unlabeled._finish()
                sys.stdout = old_stdout

        # 调用父类的清理逻辑（它会处理 dataloader_train 和 dataloader_val）
        super().on_train_end()