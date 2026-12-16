from __future__ import annotations

import argparse
import math
import os
import types
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

try:
    from predict_grata_lite import (
        AdaptStats,
        center_crop_or_pad,
        first_output,
        image_list_for_cases,
        import_nnunet_predictor_compat,
        initialize_predictor_from_trained_model_folder_compat,
        instantiate_predictor_compat,
        intensity_strong_aug,
        limit_cases_by_center,
        output_truncated_for_cases,
        selected_trainable_parameters,
        split_cases,
    )
except ImportError:  # pragma: no cover - package import path for unit tests
    from .predict_grata_lite import (
        AdaptStats,
        center_crop_or_pad,
        first_output,
        image_list_for_cases,
        import_nnunet_predictor_compat,
        initialize_predictor_from_trained_model_folder_compat,
        instantiate_predictor_compat,
        intensity_strong_aug,
        limit_cases_by_center,
        output_truncated_for_cases,
        selected_trainable_parameters,
        split_cases,
    )


@dataclass
class QualityDecision:
    score: float
    cutoff: float
    accepted: bool
    history_size: int


class SicTTAQualityGate:
    """Small reliability gate adapted from SicTTA's single-image CCD idea.

    The original SicTTA keeps a feature/mask pool and accepts only lower-entropy
    single-image states. nnU-Net 3D predictors do not expose the same feature
    interface, so this gate uses the source softmax class-correlation entropy as
    a conservative proxy. Low score means class evidence is more structured.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_history: int = 3,
        max_history: int = 40,
        quantile: float = 0.6,
        slack: float = 0.05,
    ) -> None:
        self.enabled = bool(enabled)
        self.min_history = int(min_history)
        self.quantile = float(quantile)
        self.slack = float(slack)
        self.history: deque[float] = deque(maxlen=int(max_history))

    def decide(self, score: float) -> QualityDecision:
        if not self.enabled or len(self.history) < self.min_history:
            cutoff = math.inf
            accepted = True
        else:
            hist = torch.tensor(list(self.history), dtype=torch.float32)
            cutoff = float(torch.quantile(hist, self.quantile).item()) + self.slack
            accepted = score <= cutoff
        self.history.append(float(score))
        return QualityDecision(score=float(score), cutoff=float(cutoff), accepted=bool(accepted), history_size=len(self.history))


def _flatten_prob_for_quality(
    prob: torch.Tensor,
    foreground_threshold: float,
    include_background: bool,
) -> torch.Tensor:
    if prob.ndim < 3:
        raise ValueError(f"Expected softmax probability with shape [B, C, ...], got {tuple(prob.shape)}")
    channels = prob.shape[1]
    flat = prob.detach().float().movedim(1, -1).reshape(-1, channels)
    if channels > 1 and foreground_threshold > 0:
        fg = flat[:, 1:].max(dim=1).values
        selected = flat[fg >= float(foreground_threshold)]
        if selected.shape[0] >= max(32, channels * 8):
            flat = selected
    if not include_background and channels > 1:
        flat = flat[:, 1:]
    return flat


def class_correlation_entropy(
    prob: torch.Tensor,
    sample_points: int = 4096,
    foreground_threshold: float = 0.1,
    include_background: bool = False,
) -> float:
    """Normalized class-correlation entropy used as a cheap single-image score."""

    flat = _flatten_prob_for_quality(prob, foreground_threshold=foreground_threshold, include_background=include_background)
    if flat.numel() == 0:
        return math.inf
    if sample_points > 0 and flat.shape[0] > sample_points:
        # Deterministic sampling keeps validation runs reproducible across calls.
        indices = torch.linspace(0, flat.shape[0] - 1, steps=int(sample_points), device=flat.device).long()
        flat = flat.index_select(0, indices)
    flat = F.normalize(flat, p=2, dim=1, eps=1e-8)
    corr = flat.transpose(0, 1).matmul(flat) / max(1, flat.shape[0])
    ent = -(corr.softmax(dim=1) * corr.log_softmax(dim=1)).sum(dim=1).mean()
    denom = math.log(max(2, corr.shape[0]))
    return float((ent / denom).detach().cpu())


def entropy_map_from_logits(logits: torch.Tensor) -> torch.Tensor:
    prob = torch.softmax(logits.float(), dim=1)
    return -(prob * torch.log(torch.clamp(prob, min=1e-8))).sum(dim=1)


def reliable_entropy_loss(
    logits: torch.Tensor,
    confidence_threshold: float,
    entropy_percentile: float,
) -> tuple[torch.Tensor, int]:
    prob = torch.softmax(logits.float(), dim=1)
    entropy_map = entropy_map_from_logits(logits)
    confidence = prob.max(dim=1).values
    threshold = torch.quantile(entropy_map.detach().flatten(), float(entropy_percentile) / 100.0)
    reliable = (entropy_map <= threshold) & (confidence >= float(confidence_threshold))
    if reliable.any():
        return entropy_map[reliable].mean(), int(reliable.sum().detach().cpu())
    return entropy_map.mean(), 0


@dataclass
class SicTTALiteStats(AdaptStats):
    quality_score: float = math.nan
    quality_cutoff: float = math.nan
    accepted: bool = False
    reliable_voxels: int = 0
    mean_anchor_kl: float = math.nan


class SicTTALiteAdapter:
    def __init__(self, args: argparse.Namespace):
        self.steps = int(args.steps)
        self.lr = float(args.lr)
        self.param_scope = args.param_scope
        self.adaptation_mode = args.adaptation_mode
        self.entropy_weight = float(args.entropy_weight)
        self.strong_consistency_weight = float(args.strong_consistency_weight)
        self.anchor_consistency_weight = float(args.anchor_consistency_weight)
        self.confidence_threshold = float(args.confidence_threshold)
        self.entropy_percentile = float(args.entropy_percentile)
        self.noise_std = float(args.noise_std)
        self.brightness_std = float(args.brightness_std)
        self.max_grad_norm = float(args.max_grad_norm)
        self.quality_sample_points = int(args.quality_sample_points)
        self.quality_foreground_threshold = float(args.quality_foreground_threshold)
        self.quality_include_background = bool(args.quality_include_background)
        self.gates: dict[str, SicTTAQualityGate] = {}
        self.gate_kwargs = {
            "enabled": args.quality_gate != "off",
            "min_history": args.quality_min_history,
            "max_history": args.quality_max_history,
            "quantile": args.quality_quantile,
            "slack": args.quality_slack,
        }

    def gate_for(self, stream_key: str) -> SicTTAQualityGate:
        if self.adaptation_mode == "episodic":
            stream_key = "episodic"
        if stream_key not in self.gates:
            self.gates[stream_key] = SicTTAQualityGate(**self.gate_kwargs)
        return self.gates[stream_key]

    def adapt(
        self,
        network: torch.nn.Module,
        data: torch.Tensor,
        patch_size: Sequence[int],
        device: torch.device,
        stream_key: str,
    ) -> SicTTALiteStats:
        network.to(device)
        network.eval()
        patch = center_crop_or_pad(data.float(), patch_size).unsqueeze(0).to(device)

        with torch.no_grad():
            anchor_logits = first_output(network(patch))
            anchor_prob = torch.softmax(anchor_logits.float(), dim=1).detach()
            quality_score = class_correlation_entropy(
                anchor_prob,
                sample_points=self.quality_sample_points,
                foreground_threshold=self.quality_foreground_threshold,
                include_background=self.quality_include_background,
            )
        decision = self.gate_for(stream_key).decide(quality_score)

        if self.steps <= 0 or not decision.accepted:
            return SicTTALiteStats(
                steps_attempted=self.steps,
                steps_applied=0,
                quality_score=decision.score,
                quality_cutoff=decision.cutoff,
                accepted=decision.accepted,
            )

        trainable = selected_trainable_parameters(network, self.param_scope)
        if not trainable:
            print(f"SicTTA-lite: no trainable parameters selected for scope={self.param_scope}; skipping", flush=True)
            return SicTTALiteStats(
                steps_attempted=self.steps,
                steps_applied=0,
                quality_score=decision.score,
                quality_cutoff=decision.cutoff,
                accepted=decision.accepted,
            )

        optimizer = torch.optim.AdamW(trainable, lr=self.lr, weight_decay=0.0)
        entropies: list[float] = []
        consistencies: list[float] = []
        anchor_kls: list[float] = []
        reliable_counts: list[int] = []
        applied = 0

        for _ in range(self.steps):
            strong = intensity_strong_aug(patch, self.noise_std, self.brightness_std)
            weak_logits = first_output(network(patch))
            strong_logits = first_output(network(strong))
            weak_prob = torch.softmax(weak_logits.float(), dim=1)
            strong_prob = torch.softmax(strong_logits.float(), dim=1)

            entropy_loss, reliable_voxels = reliable_entropy_loss(
                weak_logits,
                confidence_threshold=self.confidence_threshold,
                entropy_percentile=self.entropy_percentile,
            )
            strong_consistency = F.mse_loss(strong_prob, anchor_prob)
            anchor_kl = F.kl_div(
                torch.log(torch.clamp(weak_prob, min=1e-8)),
                anchor_prob,
                reduction="none",
            ).sum(dim=1).mean()
            loss = (
                self.entropy_weight * entropy_loss
                + self.strong_consistency_weight * strong_consistency
                + self.anchor_consistency_weight * anchor_kl
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable, self.max_grad_norm)
            optimizer.step()
            applied += 1
            entropies.append(float(entropy_loss.detach().cpu()))
            consistencies.append(float(strong_consistency.detach().cpu()))
            anchor_kls.append(float(anchor_kl.detach().cpu()))
            reliable_counts.append(int(reliable_voxels))

        return SicTTALiteStats(
            steps_attempted=self.steps,
            steps_applied=applied,
            mean_entropy=float(sum(entropies) / len(entropies)) if entropies else math.nan,
            mean_consistency=float(sum(consistencies) / len(consistencies)) if consistencies else math.nan,
            quality_score=decision.score,
            quality_cutoff=decision.cutoff,
            accepted=decision.accepted,
            reliable_voxels=int(sum(reliable_counts) / len(reliable_counts)) if reliable_counts else 0,
            mean_anchor_kl=float(sum(anchor_kls) / len(anchor_kls)) if anchor_kls else math.nan,
        )


def state_dict_to_cpu(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


def patch_predictor_with_sictta(predictor, adapter: SicTTALiteAdapter) -> None:
    import torch
    from nnunetv2.configuration import default_num_processes
    from nnunetv2.utilities.helpers import empty_cache

    try:
        from torch._dynamo import OptimizedModule
    except Exception:  # pragma: no cover
        OptimizedModule = tuple()  # type: ignore

    def predict_logits_from_preprocessed_data_with_sictta(self, data: torch.Tensor) -> torch.Tensor:
        n_threads = torch.get_num_threads()
        torch.set_num_threads(default_num_processes if default_num_processes < n_threads else n_threads)
        prediction = None

        for param_idx, params in enumerate(self.list_of_parameters):
            if not isinstance(self.network, OptimizedModule):
                self.network.load_state_dict(params)
                network_for_adapt = self.network
            else:
                self.network._orig_mod.load_state_dict(params)
                network_for_adapt = self.network._orig_mod

            stream_key = f"fold_param_{param_idx}"
            stats = adapter.adapt(network_for_adapt, data, self.configuration_manager.patch_size, self.device, stream_key=stream_key)
            print(
                "SicTTA-lite stats: "
                f"mode={adapter.adaptation_mode} attempted={stats.steps_attempted} applied={stats.steps_applied} "
                f"accepted={int(stats.accepted)} q={stats.quality_score:.4f} cutoff={stats.quality_cutoff:.4f} "
                f"entropy={stats.mean_entropy:.4f} strong_mse={stats.mean_consistency:.6f} "
                f"anchor_kl={stats.mean_anchor_kl:.6f} reliable_voxels={stats.reliable_voxels}",
                flush=True,
            )

            if prediction is None:
                prediction = self.predict_sliding_window_return_logits(data).to("cpu")
            else:
                prediction += self.predict_sliding_window_return_logits(data).to("cpu")

            if adapter.adaptation_mode == "continual" and stats.steps_applied > 0:
                if not isinstance(self.network, OptimizedModule):
                    self.list_of_parameters[param_idx] = state_dict_to_cpu(self.network.state_dict())
                else:
                    self.list_of_parameters[param_idx] = state_dict_to_cpu(self.network._orig_mod.state_dict())

        if len(self.list_of_parameters) > 1:
            prediction /= len(self.list_of_parameters)

        torch.set_num_threads(n_threads)
        empty_cache(self.device)
        return prediction

    predictor.predict_logits_from_preprocessed_data = types.MethodType(
        predict_logits_from_preprocessed_data_with_sictta,
        predictor,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SicTTA-inspired conservative single-image TTA wrapper for nnU-Net validation experiments."
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", required=True, help="One or more folds to load, for example 0.")
    parser.add_argument("--checkpoint", default="checkpoint_final.pth")
    parser.add_argument("--splits-json", type=Path, default=None)
    parser.add_argument("--use-split-val", action="store_true")
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-cases-per-center", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tile-step-size", type=float, default=0.5)
    parser.add_argument("--disable-mirroring", action="store_true")
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-processes-preprocessing", type=int, default=3)
    parser.add_argument("--num-processes-export", type=int, default=3)

    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--param-scope", choices=["norm-affine", "decoder-last", "norm-and-decoder-last"], default="norm-affine")
    parser.add_argument("--adaptation-mode", choices=["episodic", "continual"], default="episodic")
    parser.add_argument("--entropy-weight", type=float, default=1.0)
    parser.add_argument("--strong-consistency-weight", type=float, default=0.5)
    parser.add_argument("--anchor-consistency-weight", type=float, default=0.25)
    parser.add_argument("--confidence-threshold", type=float, default=0.55)
    parser.add_argument("--entropy-percentile", type=float, default=40.0)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--brightness-std", type=float, default=0.02)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--quality-gate", choices=["ccd", "off"], default="ccd")
    parser.add_argument("--quality-min-history", type=int, default=3)
    parser.add_argument("--quality-max-history", type=int, default=40)
    parser.add_argument("--quality-quantile", type=float, default=0.6)
    parser.add_argument("--quality-slack", type=float, default=0.05)
    parser.add_argument("--quality-sample-points", type=int, default=4096)
    parser.add_argument("--quality-foreground-threshold", type=float, default=0.1)
    parser.add_argument("--quality-include-background", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("nnUNet_compile", "0")

    nnUNetPredictor = import_nnunet_predictor_compat()

    folds = [int(fold) if str(fold) != "all" else "all" for fold in args.folds]
    if args.use_split_val:
        if args.splits_json is None:
            raise SystemExit("--use-split-val requires --splits-json")
        if len(folds) != 1 or folds[0] == "all":
            raise SystemExit("--use-split-val currently expects exactly one numeric fold")
        cases = split_cases(args.splits_json, int(folds[0]))
    elif args.cases:
        cases = list(args.cases)
    else:
        cases = []

    if cases:
        if args.max_cases_per_center is not None:
            cases = limit_cases_by_center(cases, args.max_cases_per_center)
        if args.max_cases is not None:
            cases = cases[: args.max_cases]
        inputs = image_list_for_cases(args.input_dir, cases)
        outputs = output_truncated_for_cases(args.output_dir, cases)
        print(f"SicTTA-lite cases ({len(cases)}): {', '.join(cases)}", flush=True)
    else:
        inputs = str(args.input_dir)
        outputs = str(args.output_dir)
        print("SicTTA-lite cases: all images in input directory", flush=True)

    predictor = instantiate_predictor_compat(
        nnUNetPredictor,
        tile_step_size=args.tile_step_size,
        use_gaussian=True,
        use_mirroring=not args.disable_mirroring,
        perform_everything_on_device=True,
        device=torch.device(args.device),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )
    initialize_predictor_from_trained_model_folder_compat(predictor, args.model_dir, folds, args.checkpoint)
    patch_predictor_with_sictta(predictor, SicTTALiteAdapter(args))
    predictor.predict_from_files(
        inputs,
        outputs,
        save_probabilities=args.save_probabilities,
        overwrite=args.overwrite,
        num_processes_preprocessing=args.num_processes_preprocessing,
        num_processes_segmentation_export=args.num_processes_export,
    )
    print(f"SicTTA-lite predictions written to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
