import copy
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class CoTTAWrapper(nn.Module):
    def __init__(self, model: nn.Module, restore_p: float = 0.05, ema_m: float = 0.95):
        super().__init__()
        # student and teacher models
        self.student = model
        self.teacher = copy.deepcopy(model)
        self.restore_p = restore_p
        self.ema_m = ema_m
        self._adapt_dtype = None  # track dtype alignment
        self.ema_decay = 0.99

        self.activated = False
        
        # freeze teacher params, ensure student trainable
        for p in self.teacher.parameters():
            p.requires_grad = False
        for p in self.student.parameters():
            p.requires_grad = True

    def set_activated_mod(self, check: bool):
        self.activated = check

    @torch.no_grad()
    def ema_update(self):
        # EMA update of teacher parameters
        for t_param, s_param in zip(self.teacher.parameters(), self.student.parameters()):
            t_param.data.mul_(self.ema_m).add_(s_param.data * (1 - self.ema_m))

    def stochastic_restore(self):
        # randomly restore some student weights to original teacher init
        orig = dict(self.teacher.named_parameters())
        for name, param in self.student.named_parameters():
            if random.random() < self.restore_p:
                param.data.copy_(orig[name].data)

    @torch.no_grad()
    def update_ema(self, student_model, teacher_model, alpha=0.95):
        for s_param, t_param in zip(student_model.parameters(), teacher_model.parameters()):
            t_param.data.mul_(alpha).add_(s_param.data * (1 - alpha))


    @torch.enable_grad()
    def forward(self, x):
        return self.student(x)

    def get_unlabeled_student_transform(self):
        return Compose3D([
            AddGaussianNoise3D(std=0.05, prob=0.5),
            RandomContrast3D(gamma_range=(0.7, 1.5), prob=0.5)
        ])

    def get_unlabeled_teacher_transform(self):
        return Compose3D([
            AddGaussianNoise3D(std=0.05, prob=0.2)
        ])

    @torch.enable_grad()
    def adapt_batch(self, imgs: torch.Tensor):
        """
        One CoTTA adaptation step. Runs with grad enabled even inside no_grad contexts.
        Args:
            imgs: input batch tensor
            device: torch.device
        Returns:
            loss value
        """
        self.student.train()
        # imgs = imgs.to(device)
        device = imgs.device
        # align model dtype with input dtype once
        if self._adapt_dtype is None or imgs.dtype != self._adapt_dtype:
            self._adapt_dtype = imgs.dtype
            # cast student and teacher to input dtype
            self.student = self.student.to(device=device, dtype=self._adapt_dtype)
            # The teacher is frozen but needs to match dtype
            self.teacher = self.teacher.to(device=device, dtype=self._adapt_dtype)

        img_u_s = []
        img_u_t = []
        for i in range(imgs.shape[0]):
            # img_u_s.append(self.get_unlabeled_student_transform()({'image': imgs[i]})["image"])
            # img_u_t.append(self.get_unlabeled_teacher_transform()({'image': imgs[i]})["image"])
            transform = self.get_unlabeled_student_transform()
            img_u_s.append(transform(imgs[i]))
            transform = self.get_unlabeled_teacher_transform()
            img_u_t.append(transform(imgs[i]))
        
        img_u_s = torch.stack(img_u_s,dim=0)
        img_u_t = torch.stack(img_u_t,dim=0)
        # generate pseudo-labels with teacher in no_grad
        with torch.no_grad():
            preds = []
            for _ in range(4):
                xi = img_u_t
                # if random.random() < 0.5:
                #     xi = imgs + torch.randn_like(imgs) * 0.01
                pi = self.teacher(xi)
                preds.append(F.softmax(pi, dim=1))
            pseudo_label = torch.stack(preds).mean(0).argmax(1)

        # student update
        logits = self.student(img_u_s)
        # check requires_grad on logits
        # print(f"[CoTTA] pseudo_label.requires_grad={pseudo_label.requires_grad}")
        # print(f"[CoTTA] logits.requires_grad={logits.requires_grad}")
        # print("全局 grad 开关:", torch.is_grad_enabled())
        # print("imgs.requires_grad:", imgs.requires_grad)
        # print("student parameters require_grad:", any(p.requires_grad for p in self.student.parameters()))
        loss = F.cross_entropy(logits, pseudo_label)
        loss.backward()

        # restore and update
        self.stochastic_restore()
        self.update_ema(self.student, self.teacher, alpha=self.ema_decay)

        return loss.item()



class AddGaussianNoise3D:
    def __init__(self, std=0.05, prob=0.5):
        self.std = std
        self.prob = prob

    def __call__(self, x: torch.Tensor):
        # x is z-score normalized, so do not clamp it to [0, 1].
        if random.random() < self.prob:
            noise = torch.randn_like(x, device=x.device) * self.std
            x = x + noise
        return x

class RandomContrast3D:
    def __init__(self, gamma_range=(0.7, 1.5), prob=0.5):
        self.gamma_range = gamma_range
        self.prob = prob

    def __call__(self, x: torch.Tensor):
        if random.random() < self.prob:
            factor = random.uniform(*self.gamma_range)
            mean = x.mean()
            x = (x - mean) * factor + mean
        return x

class Compose3D:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x: torch.Tensor):
        for t in self.transforms:
            x = t(x)
        return x



class GraTaLiteWrapper(nn.Module):
    def __init__(self, model: nn.Module, min_cosine: float = 0.0):
        super().__init__()
        self.model = model
        self.min_cosine = min_cosine
        self._adapt_dtype = None
        self.activated = False

        for p in self.model.parameters():
            p.requires_grad = True

    def set_activated_mod(self, check: bool):
        self.activated = check

    @staticmethod
    def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        return -(probs * log_probs).sum(dim=1).mean()

    def _trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    @staticmethod
    def _flatten_grads(grads):
        parts = [g.detach().flatten() for g in grads if g is not None]
        if not parts:
            return None
        return torch.cat(parts)

    def _augment(self, imgs: torch.Tensor) -> torch.Tensor:
        noise_std = float(os.environ.get("CARE26_GRATA_NOISE_STD", "0.02"))
        contrast = float(os.environ.get("CARE26_GRATA_CONTRAST", "1.05"))
        x = imgs.clone()

        # Cascade fullres input has image + previous-stage segmentation channels.
        # GraTa perturbations should only alter the image channel.
        img = x[:, :1]
        if noise_std > 0:
            img = img + torch.randn_like(img) * noise_std
        spatial_dims = tuple(range(2, img.ndim))
        mean = img.mean(dim=spatial_dims, keepdim=True)
        img = (img - mean) * contrast + mean
        x[:, :1] = img
        return x

    @torch.enable_grad()
    def adapt_batch(self, imgs: torch.Tensor):
        self.model.train()
        device = imgs.device
        if self._adapt_dtype is None or imgs.dtype != self._adapt_dtype:
            self._adapt_dtype = imgs.dtype
            self.model = self.model.to(device=device, dtype=self._adapt_dtype)

        params = self._trainable_params()
        logits = self.model(imgs)
        entropy = self.entropy_loss(logits)
        main_grads = torch.autograd.grad(entropy, params, retain_graph=True, allow_unused=True)

        with torch.no_grad():
            target_probs = F.softmax(logits.detach(), dim=1)
        augmented_logits = self.model(self._augment(imgs))
        aux_loss = F.kl_div(F.log_softmax(augmented_logits, dim=1), target_probs, reduction="batchmean")
        aux_grads = torch.autograd.grad(aux_loss, params, retain_graph=False, allow_unused=True)

        main_vec = self._flatten_grads(main_grads)
        aux_vec = self._flatten_grads(aux_grads)
        if main_vec is None or aux_vec is None or main_vec.numel() != aux_vec.numel():
            cosine = torch.zeros((), device=imgs.device)
        else:
            cosine = F.cosine_similarity(main_vec, aux_vec, dim=0).clamp(min=0.0)

        if float(cosine.item()) >= self.min_cosine:
            for param, grad in zip(params, main_grads):
                param.grad = grad.detach() * cosine if grad is not None else None
        else:
            for param in params:
                param.grad = None
        return entropy.item(), float(cosine.item())

    @torch.enable_grad()
    def forward(self, x):
        return self.model(x)


class SicTTAWrapper(nn.Module):
    """
    nnU-Net compatible SicTTA-style wrapper.

    The official SicTTA code uses model-specific get_feature/get_output hooks to
    replace latent features from a single-image continual memory. nnU-Net does not
    expose those hooks, so this wrapper keeps the SicTTA deployment assumptions
    while using a non-invasive objective: source-free single-image continual
    adaptation, anchor-model confidence/entropy gating, and a compact probability
    prior memory bank to reduce drift.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.student = model
        self.anchor = copy.deepcopy(model).eval()
        self._adapt_dtype = None
        self.activated = False

        self.max_bank = int(__import__("os").environ.get("CARE26_SICTTA_MAX_BANK", "32"))
        self.conf_threshold = float(__import__("os").environ.get("CARE26_SICTTA_CONF", "0.85"))
        self.ccd_threshold = float(__import__("os").environ.get("CARE26_SICTTA_CCD_THRESHOLD", "0.90"))
        self.min_mask_frac = float(__import__("os").environ.get("CARE26_SICTTA_MIN_MASK_FRAC", "0.0005"))
        self.entropy_weight = float(__import__("os").environ.get("CARE26_SICTTA_ENTROPY_W", "0.1"))
        self.pseudo_weight = float(__import__("os").environ.get("CARE26_SICTTA_PSEUDO_W", "1.0"))
        self.consistency_weight = float(__import__("os").environ.get("CARE26_SICTTA_CONSISTENCY_W", "0.2"))
        self.prior_weight = float(__import__("os").environ.get("CARE26_SICTTA_PRIOR_W", "0.05"))
        self.sample_points = int(__import__("os").environ.get("CARE26_SICTTA_SAMPLE_POINTS", "2048"))

        self.entropy_list = []
        self.prior_bank = []
        self.stats = {"steps": 0, "updates": 0, "last_loss": 0.0, "last_reliable": 0.0, "last_mask_frac": 0.0}

        for p in self.anchor.parameters():
            p.requires_grad = False
        for p in self.student.parameters():
            p.requires_grad = True

    def set_activated_mod(self, check: bool):
        self.activated = check

    def _align_dtype(self, imgs: torch.Tensor):
        device = imgs.device
        if self._adapt_dtype is None or imgs.dtype != self._adapt_dtype:
            self._adapt_dtype = imgs.dtype
            self.student = self.student.to(device=device, dtype=self._adapt_dtype)
            self.anchor = self.anchor.to(device=device, dtype=self._adapt_dtype)

    @staticmethod
    def entropy_loss(logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        return -(probs * log_probs).sum(dim=1).mean()

    def _ccd_score(self, probs: torch.Tensor) -> torch.Tensor:
        # Confidence-consistency detection proxy from SicTTA: sample probability
        # vectors and measure entropy of their class-correlation matrix.
        flat = probs.detach().permute(0, *range(2, probs.ndim), 1).reshape(-1, probs.shape[1])
        if flat.shape[0] > self.sample_points:
            idx = torch.randperm(flat.shape[0], device=flat.device)[:self.sample_points]
            flat = flat[idx]
        flat = F.normalize(flat, dim=1)
        corr = torch.matmul(flat.t(), flat)
        corr = F.softmax(corr, dim=1)
        return -(corr * torch.log(corr + 1e-6)).sum(dim=1).mean()

    def _is_reliable(self, score: torch.Tensor, confidence: torch.Tensor) -> bool:
        value = float(score.detach().cpu())
        self.entropy_list.append(value)
        if len(self.entropy_list) > self.max_bank:
            self.entropy_list = self.entropy_list[-self.max_bank:]
        if len(self.entropy_list) < 4:
            return float(confidence.detach().mean().cpu()) >= self.conf_threshold
        sorted_scores = sorted(self.entropy_list)
        cutoff_index = int(len(sorted_scores) * (1.0 - self.ccd_threshold))
        if cutoff_index <= 0:
            cutoff = sorted_scores[0]
        else:
            cutoff = sorted_scores[cutoff_index - 1]
        return value <= cutoff or float(confidence.detach().mean().cpu()) >= self.conf_threshold

    def _bank_prior(self, device, dtype):
        if not self.prior_bank:
            return None
        return torch.stack([p.to(device=device, dtype=dtype) for p in self.prior_bank], dim=0).mean(dim=0)

    @torch.no_grad()
    def _update_prior_bank(self, probs: torch.Tensor, mask: torch.Tensor):
        if not torch.any(mask):
            return
        masked_probs = probs.detach().permute(0, *range(2, probs.ndim), 1)[mask]
        if masked_probs.numel() == 0:
            return
        prior = masked_probs.mean(dim=0).detach().cpu()
        self.prior_bank.append(prior)
        if len(self.prior_bank) > self.max_bank:
            self.prior_bank = self.prior_bank[-self.max_bank:]

    @torch.enable_grad()
    def adapt_batch(self, imgs: torch.Tensor):
        self.student.train()
        self._align_dtype(imgs)

        with torch.no_grad():
            anchor_logits = self.anchor(imgs)
            anchor_probs = F.softmax(anchor_logits.float(), dim=1)
            confidence, pseudo = anchor_probs.max(dim=1)
            ccd_score = self._ccd_score(anchor_probs)
            reliable = self._is_reliable(ccd_score, confidence)
            high_conf_mask = confidence >= self.conf_threshold
            mask_frac = float(high_conf_mask.float().mean().detach().cpu())

        logits = self.student(imgs)
        student_probs = F.softmax(logits.float(), dim=1)
        entropy = self.entropy_loss(logits.float())

        if torch.any(high_conf_mask):
            logits_vox = logits.float().permute(0, *range(2, logits.ndim), 1)[high_conf_mask]
            pseudo_vox = pseudo[high_conf_mask]
            pseudo_loss = F.cross_entropy(logits_vox, pseudo_vox)
        else:
            pseudo_loss = entropy * 0.0

        consistency_loss = F.kl_div(
            F.log_softmax(logits.float(), dim=1),
            anchor_probs,
            reduction="mean",
        )

        prior = self._bank_prior(logits.device, student_probs.dtype)
        if prior is not None:
            spatial_dims = tuple(range(2, student_probs.ndim))
            current_prior = student_probs.mean(dim=spatial_dims).mean(dim=0)
            prior_loss = F.mse_loss(current_prior, prior)
        else:
            prior_loss = entropy * 0.0

        can_update = reliable and mask_frac >= self.min_mask_frac
        if can_update:
            loss = (self.pseudo_weight * pseudo_loss +
                    self.entropy_weight * entropy +
                    self.consistency_weight * consistency_loss +
                    self.prior_weight * prior_loss)
            loss.backward()
            self._update_prior_bank(anchor_probs, high_conf_mask)
            self.stats["updates"] += 1
        else:
            loss = entropy * 0.0
            for p in self.student.parameters():
                p.grad = None

        self.stats.update({
            "steps": self.stats["steps"] + 1,
            "last_loss": float(loss.detach().cpu()),
            "last_reliable": float(can_update),
            "last_mask_frac": mask_frac,
        })
        return self.stats["last_loss"]

    @torch.enable_grad()
    def forward(self, x):
        return self.student(x)
