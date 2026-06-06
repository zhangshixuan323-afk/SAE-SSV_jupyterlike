"""SSV (Sparse Steering Vector) training and testing."""

import copy
import gc
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from SAESTEER.position_oracle import resolve_prompt_position
from SAESTEER.utils import autocast_context, maybe_compile, resolve_precision_dtype


def reduce_stage2_contributions(
    *,
    dist_loss: float,
    lm_loss: float,
    dist_grad: np.ndarray,
    lm_grad: np.ndarray,
    processed: int,
    dist_ctx=None,
) -> Dict[str, object]:
    """Sum Stage 2 scalar and vector contributions across distributed ranks."""
    dist_grad_np = np.asarray(dist_grad, dtype=np.float32)
    lm_grad_np = np.asarray(lm_grad, dtype=np.float32)
    if dist_ctx is None or not getattr(dist_ctx, "is_distributed", False):
        return {
            "dist_loss": float(dist_loss),
            "lm_loss": float(lm_loss),
            "dist_grad": dist_grad_np,
            "lm_grad": lm_grad_np,
            "processed": int(processed),
        }

    scalars = torch.tensor(
        [float(dist_loss), float(lm_loss), float(processed)],
        dtype=torch.float64,
        device=dist_ctx.device,
    )
    dist_ctx.all_reduce_tensor(scalars)
    dist_grad_tensor = torch.tensor(dist_grad_np, dtype=torch.float32, device=dist_ctx.device)
    lm_grad_tensor = torch.tensor(lm_grad_np, dtype=torch.float32, device=dist_ctx.device)
    dist_ctx.all_reduce_tensor(dist_grad_tensor)
    dist_ctx.all_reduce_tensor(lm_grad_tensor)
    return {
        "dist_loss": float(scalars[0].item()),
        "lm_loss": float(scalars[1].item()),
        "dist_grad": dist_grad_tensor.detach().cpu().numpy(),
        "lm_grad": lm_grad_tensor.detach().cpu().numpy(),
        "processed": int(round(scalars[2].item())),
    }


def stage2_local_batch_size(global_batch_size: int, world_size: int, rank: int) -> int:
    """Return this rank's exact share of a global Stage 2 batch."""
    global_batch_size = max(1, int(global_batch_size))
    world_size = max(1, int(world_size))
    rank = int(rank)
    base = global_batch_size // world_size
    remainder = global_batch_size % world_size
    return base + (1 if 0 <= rank < remainder else 0)


def stage2_rank_seed(base_seed: int, iteration: int, world_size: int, rank: int) -> int:
    """Derive a reproducible Stage 2 sampling seed that differs by rank and iteration."""
    return int(base_seed) + int(iteration) * max(1, int(world_size)) + int(rank)


class TokenLevelScorer(nn.Module):
    """Map token-level SAE features to a scalar importance score."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, token_features: torch.Tensor) -> torch.Tensor:
        return self.net(token_features).squeeze(-1)


class PSRScorer(nn.Module):
    """Single-layer ReLU scorer for residual-space PSR coefficients."""

    def __init__(self, hidden_dim: int, use_bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1, bias=use_bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(hidden_states).squeeze(-1))


class SSVTrainer:
    """Train a Sparse Steering Vector (SSV) in SAE latent space."""

    def __init__(self, model, sae, layer=20, device="cuda:0"):
        self.model = model
        self.sae = sae
        self.layer = layer
        self.device = device
        self.hook_name = f"blocks.{layer}.hook_resid_post"

        self.model.eval()
        self.sae.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        for param in self.sae.parameters():
            param.requires_grad_(False)

        self.sae_f32 = copy.deepcopy(sae).cpu()
        for param in self.sae_f32.parameters():
            param.data = param.data.to(torch.float32)
            param.requires_grad_(False)
        self.sae_f32.eval()

        try:
            self.sae_device_dtype = next(self.sae.parameters()).dtype
        except StopIteration:
            self.sae_device_dtype = torch.float32
        self.autocast_dtype = resolve_precision_dtype(device=device)
        self.sae_encode = maybe_compile(self.sae.encode, name="SAE.encode")
        self.sae_decode = maybe_compile(self.sae.decode, name="SAE.decode")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _tokenize(self, text):
        return self.model.to_tokens(text).to(self.device)

    def _get_prefix_residuals_from_tokens(self, tokens):
        with torch.no_grad():
            _, cache = self.model.run_with_cache(
                tokens,
                stop_at_layer=self.layer + 1,
                names_filter=lambda name: name == self.hook_name,
            )
            residuals = cache["resid_post", self.layer][0].detach().clone()
        del cache
        return residuals

    def _get_last_token_activation(self, text):
        tokens = self._tokenize(text)
        activation = None

        def _hook(act, hook):
            nonlocal activation
            activation = act[0, -1, :].detach().clone()
            return act

        with torch.no_grad():
            self.model.run_with_hooks(tokens, fwd_hooks=[(self.hook_name, _hook)])
        return activation, tokens

    def _encode(self, activation):
        return (
            self.sae_f32.encode(activation.cpu().float().unsqueeze(0))
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )

    def _encode_prefix_latents(self, residuals: torch.Tensor) -> torch.Tensor:
        with autocast_context(self.device, self.autocast_dtype):
            latents = self.sae_encode(residuals.to(self.device, dtype=self.sae_device_dtype))
        return latents.to(torch.float32)

    def _decode_and_steer(self, steered_latent, target_device, target_dtype):
        tensor = torch.tensor(steered_latent, dtype=torch.float32)
        act = self.sae_f32.decode(tensor.unsqueeze(0)).squeeze(0)
        return act.to(target_device, target_dtype)

    def _decode_prefix_latents(self, latents: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        with autocast_context(self.device, self.autocast_dtype):
            decoded = self.sae_decode(latents.to(self.device, dtype=self.sae_device_dtype))
        return decoded.to(dtype=target_dtype)

    def _selected_vector_to_full(self, selected_vector: torch.Tensor, important_dims: np.ndarray) -> np.ndarray:
        full = np.zeros(self.sae_f32.cfg.d_sae, dtype=np.float32)
        full[np.asarray(important_dims, dtype=np.int64)] = (
            selected_vector.detach().cpu().to(torch.float32).numpy()
        )
        return full

    def _run_with_replaced_prefix(self, tokens: torch.Tensor, decoded_prefix: torch.Tensor) -> torch.Tensor:
        def _hook(act, hook):
            updated = act.clone()
            updated[0, : decoded_prefix.size(0), :] = decoded_prefix.to(
                updated.device, updated.dtype
            )
            return updated

        return self.model.run_with_hooks(tokens, fwd_hooks=[(self.hook_name, _hook)])

    def _summarize_token_weights(
        self,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        step_index: int,
        top_k: int = 5,
    ) -> Dict:
        weights_cpu = weights.detach().cpu()
        entropy = -(weights_cpu * torch.log(weights_cpu + 1e-8)).sum().item()
        top_k = min(top_k, weights_cpu.numel())
        top_values, top_indices = torch.topk(weights_cpu, k=top_k)

        top_tokens = None
        if hasattr(self.model, "to_str_tokens"):
            try:
                string_tokens = self.model.to_str_tokens(tokens[0].detach().cpu())
                top_tokens = [string_tokens[idx] for idx in top_indices.tolist()]
            except Exception:
                top_tokens = None

        return {
            "generation_step": int(step_index + 1),
            "prefix_length": int(weights_cpu.numel()),
            "entropy": float(entropy),
            "max_weight": float(weights_cpu.max().item()),
            "top_positions": [int(idx) for idx in top_indices.tolist()],
            "top_weights": [float(value) for value in top_values.tolist()],
            "top_tokens": top_tokens,
        }

    def _apply_psr_steering(
        self,
        hidden_states: torch.Tensor,
        scorer: PSRScorer,
        direction: torch.Tensor,
        *,
        scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        coeffs = scorer(hidden_states)
        steered_hidden_states = hidden_states + coeffs.unsqueeze(-1) * (
            direction.to(hidden_states.device, hidden_states.dtype).unsqueeze(0) * scale
        )
        coeff_sum = coeffs.sum()
        regularization_loss = torch.relu(1.0 - coeff_sum)
        return {
            "coeffs": coeffs,
            "steered_hidden_states": steered_hidden_states,
            "regularization_loss": regularization_loss,
        }

    def _apply_tokenlevel_steering(
        self,
        prefix_residuals: torch.Tensor,
        prefix_latents: torch.Tensor,
        important_dims: np.ndarray,
        scorer: TokenLevelScorer,
        ssv_selected: torch.Tensor,
        *,
        scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        selected_latents = prefix_latents[:, important_dims]
        logits = scorer(selected_latents)
        weights = torch.softmax(logits, dim=0)
        entropy = -(weights * torch.log(weights + 1e-8)).sum()

        steered_selected = selected_latents + weights.unsqueeze(-1) * (
            ssv_selected.unsqueeze(0) * scale
        )
        steered_latents = prefix_latents.clone()
        steered_latents[:, important_dims] = steered_selected
        decoded_prefix = self._decode_prefix_latents(steered_latents, prefix_residuals.dtype)

        return {
            "weights": weights,
            "entropy": entropy,
            "selected_latents": selected_latents,
            "steered_selected": steered_selected,
            "steered_latents": steered_latents,
            "decoded_prefix": decoded_prefix,
        }

    # ------------------------------------------------------------------
    # Centroid computation
    # ------------------------------------------------------------------

    def compute_centroids(self, source_texts, target_texts):
        """Compute mean SAE latent vectors for source and target classes."""
        source_latents = []
        for text in tqdm(source_texts, desc="Encoding source texts"):
            act, _ = self._get_last_token_activation(text)
            if act is not None:
                source_latents.append(self._encode(act))

        target_latents = []
        for text in tqdm(target_texts, desc="Encoding target texts"):
            act, _ = self._get_last_token_activation(text)
            if act is not None:
                target_latents.append(self._encode(act))

        if len(source_latents) == 0 or len(target_latents) == 0:
            raise ValueError("Could not encode enough statements to compute centroids.")

        source_centroid = np.mean(np.array(source_latents), axis=0)
        target_centroid = np.mean(np.array(target_latents), axis=0)
        return source_centroid, target_centroid

    # ------------------------------------------------------------------
    # LM loss & its numerical gradient
    # ------------------------------------------------------------------

    def _lm_loss_for_latent(self, steered_latent, source_tokens, target_tokens, source_activation):
        steered_act = self._decode_and_steer(
            steered_latent, source_activation.device, source_activation.dtype
        )

        def _hook(act, hook):
            act[0, -1, :] = steered_act
            return act

        output = self.model.run_with_hooks(source_tokens, fwd_hooks=[(self.hook_name, _hook)])

        loss = 0.0
        count = 0
        for t in range(1, min(target_tokens.size(1), 20)):
            if t < output.size(1):
                log_probs = torch.log_softmax(output[0, t - 1, :], dim=0)
                tid = target_tokens[0, t].item()
                if tid < log_probs.size(0):
                    loss += -log_probs[tid].item()
                    count += 1
        return loss / count if count > 0 else None

    def _lm_gradient(
        self,
        ssv,
        base_latent,
        source_tokens,
        target_tokens,
        source_activation,
        important_dims,
        base_lm_loss,
        epsilon=1e-4,
    ):
        grad = np.zeros_like(ssv)
        for dim in important_dims:
            perturbed = ssv.copy()
            perturbed[dim] += epsilon
            perturbed_latent = base_latent + perturbed
            perturbed_loss = self._lm_loss_for_latent(
                perturbed_latent, source_tokens, target_tokens, source_activation
            )
            if perturbed_loss is not None:
                grad[dim] = (perturbed_loss - base_lm_loss) / epsilon
        return grad

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(
        self,
        source_texts=None,
        target_texts=None,
        important_dims=None,
        *,
        truthful_texts=None,
        false_texts=None,
        lambda_dist=1.0,
        lambda_reg=0.01,
        lambda_lm=0.5,
        lr=0.05,
        max_iter=100,
        batch_size=64,
        skip_normalization=True,
        dist_ctx=None,
    ):
        """Train the baseline SSV and return ``(ssv, unnormalized_ssv, initial_ssv, losses)``."""
        if source_texts is None or target_texts is None:
            if false_texts is not None and truthful_texts is not None:
                source_texts = false_texts
                target_texts = truthful_texts
            else:
                raise ValueError("source_texts and target_texts must be provided.")

        if important_dims is None or len(important_dims) == 0:
            raise ValueError("important_dims must contain at least one SAE dimension.")

        important_dims = np.asarray(important_dims, dtype=np.int64)
        world_size = int(getattr(dist_ctx, "world_size", 1) or 1)
        rank = int(getattr(dist_ctx, "rank", 0) or 0)
        is_main = bool(getattr(dist_ctx, "is_main", True))
        global_batch_size = int(batch_size)
        local_batch_size = stage2_local_batch_size(global_batch_size, world_size, rank)

        d_sae = self.sae_f32.cfg.d_sae
        mask = np.zeros(d_sae, dtype=bool)
        mask[important_dims] = True

        print(
            f"Training SSV on {len(important_dims)} selected dimensions "
            f"(lr={lr}, global_batch_size={global_batch_size}, "
            f"local_batch_size={local_batch_size}, max_iter={max_iter}, rank={rank})..."
        )

        source_centroid, target_centroid = self.compute_centroids(source_texts, target_texts)

        ssv = np.zeros(d_sae, dtype=np.float32)
        direction = target_centroid - source_centroid
        norm = np.linalg.norm(direction[mask])
        if norm > 0:
            ssv[mask] = direction[mask] / norm
        initial_ssv = ssv.copy()
        print(f"Initial source->target direction norm: {norm:.4f}")

        losses = {"total": [], "distance": [], "lm": [], "reg": []}

        for it in range(max_iter):
            if local_batch_size > 0:
                if world_size > 1:
                    rng = np.random.default_rng(stage2_rank_seed(10_000_000, it, world_size, rank))
                    source_idx = rng.choice(len(source_texts), local_batch_size, replace=True)
                    target_idx = rng.choice(len(target_texts), local_batch_size, replace=True)
                else:
                    source_idx = np.random.choice(len(source_texts), local_batch_size, replace=True)
                    target_idx = np.random.choice(len(target_texts), local_batch_size, replace=True)
            else:
                source_idx = []
                target_idx = []

            dist_loss = 0.0
            lm_loss = 0.0
            dist_grad = np.zeros_like(ssv)
            lm_grad = np.zeros_like(ssv)
            processed = 0

            batch_bar = tqdm(
                range(local_batch_size),
                desc=f"Iter {it + 1}/{max_iter} batch",
                leave=True,
                mininterval=1.0,
                dynamic_ncols=True,
                file=sys.stdout,
                disable=not is_main,
            )
            for i in batch_bar:
                try:
                    source_act, source_tokens = self._get_last_token_activation(
                        source_texts[source_idx[i]]
                    )
                    target_tokens = self._tokenize(target_texts[target_idx[i]])
                    if source_act is None:
                        continue

                    source_latent = self._encode(source_act)
                    steered = source_latent + ssv

                    distance = np.sum((steered - target_centroid) ** 2) - 0.5 * np.sum(
                        (steered - source_centroid) ** 2
                    )
                    dist_loss += distance / global_batch_size
                    dist_grad += (
                        2 * (steered - target_centroid) - (steered - source_centroid)
                    ) / global_batch_size

                    with torch.no_grad():
                        base_lm = self._lm_loss_for_latent(
                            steered, source_tokens, target_tokens, source_act
                        )
                        if base_lm is not None:
                            lm_loss += base_lm / global_batch_size
                            lm_grad += self._lm_gradient(
                                ssv,
                                source_latent,
                                source_tokens,
                                target_tokens,
                                source_act,
                                important_dims,
                                base_lm,
                            ) / global_batch_size
                            processed += 1

                    if (i + 1) % max(1, local_batch_size // 8) == 0 or (i + 1) == local_batch_size:
                        batch_bar.set_postfix(processed=processed)
                except Exception as exc:
                    print(f"Error processing sample: {exc}")

            reduced = reduce_stage2_contributions(
                dist_loss=dist_loss,
                lm_loss=lm_loss,
                dist_grad=dist_grad,
                lm_grad=lm_grad,
                processed=processed,
                dist_ctx=dist_ctx,
            )
            dist_loss = reduced["dist_loss"]
            lm_loss = reduced["lm_loss"]
            dist_grad = reduced["dist_grad"]
            lm_grad = reduced["lm_grad"]
            processed = reduced["processed"]

            reg_loss = lambda_reg * np.sum(np.abs(ssv[mask]))
            reg_grad = np.zeros_like(ssv)
            reg_grad[mask] = lambda_reg * np.sign(ssv[mask])

            total_grad = lambda_dist * dist_grad + reg_grad
            if processed > 0:
                total_grad += lambda_lm * lm_grad
            ssv -= lr * total_grad
            ssv[~mask] = 0

            total_loss = lambda_dist * dist_loss + lambda_lm * lm_loss + reg_loss
            if is_main:
                losses["total"].append(total_loss)
                losses["distance"].append(dist_loss)
                losses["lm"].append(lm_loss)
                losses["reg"].append(reg_loss)

                if (it + 1) % 10 == 0 or it == 0:
                    print(
                        f"Iter {it + 1}/{max_iter}  loss={total_loss:.4f}  "
                        f"(dist={dist_loss:.4f}  lm={lm_loss:.4f}  reg={reg_loss:.4f})"
                    )

        unnormalized_ssv = ssv.copy()
        if not skip_normalization:
            ssv_norm = np.linalg.norm(ssv)
            if ssv_norm > 0:
                ssv = ssv / ssv_norm
                print(f"Normalized SSV (original norm {ssv_norm:.4f})")
        else:
            print(f"SSV norm: {np.linalg.norm(ssv):.4f}")

        return ssv, unnormalized_ssv, initial_ssv, losses

    def train_tokenlevel(
        self,
        source_texts: List[str],
        target_texts: List[str],
        important_dims,
        *,
        lambda_dist=1.0,
        lambda_reg=0.01,
        lambda_lm=0.5,
        lr=0.05,
        max_iter=100,
        batch_size=4,
        skip_normalization=True,
        scorer_hidden_dim=128,
        scorer_dropout=0.1,
        lambda_entropy=0.01,
        lambda_scorer_l2=1e-4,
        max_teacher_forcing_steps=12,
        grad_clip=1.0,
    ):
        """Train token-level steering with a learned scorer over prefix tokens."""
        if important_dims is None or len(important_dims) == 0:
            raise ValueError("important_dims must contain at least one SAE dimension.")

        important_dims = np.asarray(important_dims, dtype=np.int64)
        print(
            f"Training token-level SSV on {len(important_dims)} selected dimensions "
            f"(lr={lr}, batch_size={batch_size}, max_iter={max_iter}, "
            f"teacher_forcing_steps={max_teacher_forcing_steps})..."
        )

        source_centroid, target_centroid = self.compute_centroids(source_texts, target_texts)
        source_centroid_selected = torch.tensor(
            source_centroid[important_dims], dtype=torch.float32, device=self.device
        )
        target_centroid_selected = torch.tensor(
            target_centroid[important_dims], dtype=torch.float32, device=self.device
        )

        scorer = TokenLevelScorer(
            input_dim=len(important_dims),
            hidden_dim=scorer_hidden_dim,
            dropout=scorer_dropout,
        ).to(self.device)
        scorer_forward = maybe_compile(scorer, name="token_level_scorer")

        initial_selected = target_centroid_selected - source_centroid_selected
        initial_norm = torch.linalg.norm(initial_selected)
        if initial_norm.item() > 0:
            initial_selected = initial_selected / initial_norm
        ssv_selected = nn.Parameter(initial_selected.clone())
        print(f"Initial source->target direction norm: {initial_norm.item():.4f}")

        optimizer = torch.optim.AdamW(
            [
                {"params": scorer.parameters(), "weight_decay": 0.0},
                {"params": [ssv_selected], "weight_decay": 0.0},
            ],
            lr=lr,
        )

        losses = {
            "total": [],
            "distance": [],
            "lm": [],
            "reg": [],
            "entropy": [],
            "processed_steps": [],
        }

        for it in range(max_iter):
            scorer.train()
            optimizer.zero_grad(set_to_none=True)

            source_idx = np.random.choice(len(source_texts), batch_size, replace=True)
            target_idx = np.random.choice(len(target_texts), batch_size, replace=True)

            step_plan = []
            for batch_pos in range(batch_size):
                target_tokens = self._tokenize(target_texts[target_idx[batch_pos]])
                target_continuation = target_tokens[:, 1:]
                step_count = min(target_continuation.size(1), max_teacher_forcing_steps)
                if step_count > 0:
                    step_plan.append((batch_pos, step_count))
                del target_tokens, target_continuation

            expected_steps = sum(step_count for _, step_count in step_plan)
            if expected_steps == 0:
                raise RuntimeError("Token-level training did not process any teacher-forcing steps.")

            total_value_sum = 0.0
            dist_sum = 0.0
            lm_sum = 0.0
            entropy_sum = 0.0
            processed_steps = 0

            for batch_pos, step_count in step_plan:
                source_tokens = self._tokenize(source_texts[source_idx[batch_pos]])
                target_tokens = self._tokenize(target_texts[target_idx[batch_pos]])
                target_continuation = target_tokens[:, 1:]

                current = source_tokens.clone()

                for step in range(step_count):
                    prefix_residuals = self._get_prefix_residuals_from_tokens(current)
                    prefix_latents = self._encode_prefix_latents(prefix_residuals).detach()

                    steering = self._apply_tokenlevel_steering(
                        prefix_residuals,
                        prefix_latents,
                        important_dims,
                        scorer_forward,
                        ssv_selected,
                    )
                    logits = self._run_with_replaced_prefix(current, steering["decoded_prefix"])
                    next_token = target_continuation[0, step].view(1)

                    lm_loss = F.cross_entropy(logits[0, -1, :].unsqueeze(0), next_token)
                    pooled_selected = (
                        steering["weights"].unsqueeze(-1) * steering["steered_selected"]
                    ).sum(dim=0)
                    dist_loss = ((pooled_selected - target_centroid_selected) ** 2).mean() - 0.5 * (
                        (pooled_selected - source_centroid_selected) ** 2
                    ).mean()

                    step_objective = (
                        lambda_dist * dist_loss
                        + lambda_lm * lm_loss
                        - lambda_entropy * steering["entropy"]
                    )
                    (step_objective / expected_steps).backward()

                    total_value_sum += float(step_objective.detach().item())
                    dist_sum += float(dist_loss.detach().item())
                    lm_sum += float(lm_loss.detach().item())
                    entropy_sum += float(steering["entropy"].detach().item())
                    processed_steps += 1

                    current = torch.cat(
                        [current, next_token.view(1, 1).to(self.device)],
                        dim=1,
                    ).detach()

                    del (
                        prefix_residuals,
                        prefix_latents,
                        steering,
                        logits,
                        next_token,
                        lm_loss,
                        pooled_selected,
                        dist_loss,
                        step_objective,
                    )
                del source_tokens, target_tokens, target_continuation, current

            if processed_steps == 0:
                raise RuntimeError("Token-level training did not process any teacher-forcing steps.")

            reg_loss = lambda_reg * torch.sum(torch.abs(ssv_selected))
            scorer_l2 = torch.zeros((), device=self.device, dtype=torch.float32)
            for param in scorer.parameters():
                scorer_l2 = scorer_l2 + param.pow(2).sum()

            regularizer = reg_loss + lambda_scorer_l2 * scorer_l2
            regularizer.backward()
            torch.nn.utils.clip_grad_norm_(
                list(scorer.parameters()) + [ssv_selected],
                max_norm=grad_clip,
            )
            optimizer.step()

            objective_value = float(total_value_sum / processed_steps + regularizer.detach().item())
            reg_value = float(reg_loss.item())
            dist_avg = float(dist_sum / processed_steps)
            lm_avg = float(lm_sum / processed_steps)
            entropy_avg = float(entropy_sum / processed_steps)

            losses["total"].append(objective_value)
            losses["distance"].append(dist_avg)
            losses["lm"].append(lm_avg)
            losses["reg"].append(reg_value)
            losses["entropy"].append(entropy_avg)
            losses["processed_steps"].append(int(processed_steps))

            if (it + 1) % 10 == 0 or it == 0:
                print(
                    f"Iter {it + 1}/{max_iter}  loss={objective_value:.4f}  "
                    f"(dist={dist_avg:.4f}  "
                    f"lm={lm_avg:.4f}  "
                    f"reg={reg_value:.4f}  "
                    f"entropy={entropy_avg:.4f})"
                )

            del regularizer, reg_loss, scorer_l2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        scorer.eval()
        unnormalized_ssv = self._selected_vector_to_full(ssv_selected, important_dims)
        initial_ssv = self._selected_vector_to_full(initial_selected, important_dims)
        ssv = unnormalized_ssv.copy()

        if not skip_normalization:
            ssv_norm = np.linalg.norm(ssv)
            if ssv_norm > 0:
                ssv = ssv / ssv_norm
                print(f"Normalized token-level SSV (original norm {ssv_norm:.4f})")
        else:
            print(f"Token-level SSV norm: {np.linalg.norm(ssv):.4f}")

        return ssv, unnormalized_ssv, initial_ssv, losses, scorer

    def train_tokenlevel_stage3(
        self,
        source_texts: List[str],
        target_texts: List[str],
        important_dims,
        fixed_ssv,
        *,
        lambda_dist=1.0,
        lambda_reg=0.01,
        lambda_lm=0.5,
        lr=0.05,
        max_iter=100,
        batch_size=4,
        scorer_hidden_dim=128,
        scorer_dropout=0.1,
        lambda_entropy=0.01,
        lambda_scorer_l2=1e-4,
        max_teacher_forcing_steps=12,
        grad_clip=1.0,
    ):
        """Train token-level scorer while keeping a pre-trained SSV fixed."""
        if important_dims is None or len(important_dims) == 0:
            raise ValueError("important_dims must contain at least one SAE dimension.")

        important_dims = np.asarray(important_dims, dtype=np.int64)
        if torch.is_tensor(fixed_ssv):
            fixed_ssv_np = fixed_ssv.detach().cpu().to(torch.float32).numpy()
        else:
            fixed_ssv_np = np.asarray(fixed_ssv, dtype=np.float32)
        if fixed_ssv_np.ndim != 1:
            raise ValueError("fixed_ssv must be a 1D full SAE-space vector.")
        if int(np.max(important_dims)) >= fixed_ssv_np.shape[0]:
            raise ValueError(
                "important_dims contain indices outside fixed_ssv: "
                f"max_dim={int(np.max(important_dims))}, ssv_dim={fixed_ssv_np.shape[0]}"
            )

        print(
            f"Training token-level Stage3 scorer on {len(important_dims)} selected "
            f"dimensions with fixed SSV (lr={lr}, batch_size={batch_size}, "
            f"max_iter={max_iter}, teacher_forcing_steps={max_teacher_forcing_steps})..."
        )

        source_centroid, target_centroid = self.compute_centroids(source_texts, target_texts)
        source_centroid_selected = torch.tensor(
            source_centroid[important_dims], dtype=torch.float32, device=self.device
        )
        target_centroid_selected = torch.tensor(
            target_centroid[important_dims], dtype=torch.float32, device=self.device
        )
        fixed_ssv_selected = torch.tensor(
            fixed_ssv_np[important_dims], dtype=torch.float32, device=self.device
        )
        print(f"Fixed Stage2 SSV norm: {np.linalg.norm(fixed_ssv_np):.4f}")

        scorer = TokenLevelScorer(
            input_dim=len(important_dims),
            hidden_dim=scorer_hidden_dim,
            dropout=scorer_dropout,
        ).to(self.device)
        scorer_forward = maybe_compile(scorer, name="token_level_stage3_scorer")
        optimizer = torch.optim.AdamW(
            [{"params": scorer.parameters(), "weight_decay": 0.0}],
            lr=lr,
        )

        losses = {
            "total": [],
            "distance": [],
            "lm": [],
            "reg": [],
            "entropy": [],
            "processed_steps": [],
        }

        for it in range(max_iter):
            scorer.train()
            optimizer.zero_grad(set_to_none=True)

            source_idx = np.random.choice(len(source_texts), batch_size, replace=True)
            target_idx = np.random.choice(len(target_texts), batch_size, replace=True)

            step_plan = []
            for batch_pos in range(batch_size):
                target_tokens = self._tokenize(target_texts[target_idx[batch_pos]])
                target_continuation = target_tokens[:, 1:]
                step_count = min(target_continuation.size(1), max_teacher_forcing_steps)
                if step_count > 0:
                    step_plan.append((batch_pos, step_count))
                del target_tokens, target_continuation

            expected_steps = sum(step_count for _, step_count in step_plan)
            if expected_steps == 0:
                raise RuntimeError("Token-level Stage3 training did not process any teacher-forcing steps.")

            total_value_sum = 0.0
            dist_sum = 0.0
            lm_sum = 0.0
            entropy_sum = 0.0
            processed_steps = 0

            for batch_pos, step_count in step_plan:
                source_tokens = self._tokenize(source_texts[source_idx[batch_pos]])
                target_tokens = self._tokenize(target_texts[target_idx[batch_pos]])
                target_continuation = target_tokens[:, 1:]
                current = source_tokens.clone()

                for step in range(step_count):
                    prefix_residuals = self._get_prefix_residuals_from_tokens(current)
                    prefix_latents = self._encode_prefix_latents(prefix_residuals).detach()

                    steering = self._apply_tokenlevel_steering(
                        prefix_residuals,
                        prefix_latents,
                        important_dims,
                        scorer_forward,
                        fixed_ssv_selected,
                    )
                    logits = self._run_with_replaced_prefix(current, steering["decoded_prefix"])
                    next_token = target_continuation[0, step].view(1)

                    lm_loss = F.cross_entropy(logits[0, -1, :].unsqueeze(0), next_token)
                    pooled_selected = (
                        steering["weights"].unsqueeze(-1) * steering["steered_selected"]
                    ).sum(dim=0)
                    dist_loss = ((pooled_selected - target_centroid_selected) ** 2).mean() - 0.5 * (
                        (pooled_selected - source_centroid_selected) ** 2
                    ).mean()

                    step_objective = (
                        lambda_dist * dist_loss
                        + lambda_lm * lm_loss
                        - lambda_entropy * steering["entropy"]
                    )
                    (step_objective / expected_steps).backward()

                    total_value_sum += float(step_objective.detach().item())
                    dist_sum += float(dist_loss.detach().item())
                    lm_sum += float(lm_loss.detach().item())
                    entropy_sum += float(steering["entropy"].detach().item())
                    processed_steps += 1

                    current = torch.cat(
                        [current, next_token.view(1, 1).to(self.device)],
                        dim=1,
                    ).detach()

                    del (
                        prefix_residuals,
                        prefix_latents,
                        steering,
                        logits,
                        next_token,
                        lm_loss,
                        pooled_selected,
                        dist_loss,
                        step_objective,
                    )
                del source_tokens, target_tokens, target_continuation, current

            if processed_steps == 0:
                raise RuntimeError("Token-level Stage3 training did not process any teacher-forcing steps.")

            fixed_ssv_l1 = lambda_reg * torch.sum(torch.abs(fixed_ssv_selected))
            scorer_l2 = torch.zeros((), device=self.device, dtype=torch.float32)
            for param in scorer.parameters():
                scorer_l2 = scorer_l2 + param.pow(2).sum()

            regularizer = fixed_ssv_l1 + lambda_scorer_l2 * scorer_l2
            regularizer.backward()
            torch.nn.utils.clip_grad_norm_(list(scorer.parameters()), max_norm=grad_clip)
            optimizer.step()

            objective_value = float(total_value_sum / processed_steps + regularizer.detach().item())
            reg_value = float(fixed_ssv_l1.item())
            dist_avg = float(dist_sum / processed_steps)
            lm_avg = float(lm_sum / processed_steps)
            entropy_avg = float(entropy_sum / processed_steps)

            losses["total"].append(objective_value)
            losses["distance"].append(dist_avg)
            losses["lm"].append(lm_avg)
            losses["reg"].append(reg_value)
            losses["entropy"].append(entropy_avg)
            losses["processed_steps"].append(int(processed_steps))

            if (it + 1) % 10 == 0 or it == 0:
                print(
                    f"Stage3 iter {it + 1}/{max_iter}  loss={objective_value:.4f}  "
                    f"(dist={dist_avg:.4f}  "
                    f"lm={lm_avg:.4f}  "
                    f"reg={reg_value:.4f}  "
                    f"entropy={entropy_avg:.4f})"
                )

            del regularizer, fixed_ssv_l1, scorer_l2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        scorer.eval()
        ssv = fixed_ssv_np.astype(np.float32).copy()
        unnormalized_ssv = ssv.copy()
        initial_ssv = ssv.copy()
        return ssv, unnormalized_ssv, initial_ssv, losses, scorer

    def train_psr_ll(
        self,
        source_texts: List[str],
        target_texts: List[str],
        *,
        lr=1e-3,
        max_iter=100,
        batch_size=1,
        lambda_direction_l2=1e-4,
        lambda_scorer_l2=1e-4,
        lambda_coeff_coverage=0.01,
        max_teacher_forcing_steps=12,
        grad_clip=1.0,
    ):
        """Train a single-layer PSR scorer and residual-space direction with LL loss."""
        if len(source_texts) == 0 or len(target_texts) == 0:
            raise ValueError("source_texts and target_texts must both be non-empty.")

        try:
            hidden_dim = int(getattr(self.model.cfg, "d_model"))
        except Exception as exc:
            raise ValueError("Could not determine hidden dimension from model.cfg.d_model") from exc

        print(
            f"Training PSR-LL on residual layer {self.layer} "
            f"(hidden_dim={hidden_dim}, lr={lr}, batch_size={batch_size}, "
            f"max_iter={max_iter}, teacher_forcing_steps={max_teacher_forcing_steps})..."
        )

        scorer = PSRScorer(hidden_dim=hidden_dim).to(self.device)
        scorer_forward = maybe_compile(scorer, name="psr_scorer")
        direction = nn.Parameter(torch.randn(hidden_dim, dtype=torch.float32, device=self.device))
        direction.data = direction.data / torch.clamp(torch.linalg.norm(direction.data), min=1e-6)

        optimizer = torch.optim.AdamW(
            [
                {"params": scorer.parameters(), "weight_decay": 0.0},
                {"params": [direction], "weight_decay": 0.0},
            ],
            lr=lr,
        )

        losses = {
            "total": [],
            "lm": [],
            "reg": [],
            "coeff_mean": [],
            "coeff_max": [],
            "processed_steps": [],
        }

        for it in range(max_iter):
            scorer.train()
            optimizer.zero_grad(set_to_none=True)

            source_idx = np.random.choice(len(source_texts), batch_size, replace=True)
            target_idx = np.random.choice(len(target_texts), batch_size, replace=True)

            step_plan = []
            for batch_pos in range(batch_size):
                target_tokens = self._tokenize(target_texts[target_idx[batch_pos]])
                target_continuation = target_tokens[:, 1:]
                step_count = min(target_continuation.size(1), max_teacher_forcing_steps)
                if step_count > 0:
                    step_plan.append((batch_pos, step_count))
                del target_tokens, target_continuation

            expected_steps = sum(step_count for _, step_count in step_plan)
            if expected_steps == 0:
                raise RuntimeError("PSR training did not process any teacher-forcing steps.")

            lm_sum = 0.0
            coeff_mean_sum = 0.0
            coeff_max_sum = 0.0
            processed_steps = 0
            coverage_sum = torch.zeros((), device=self.device, dtype=torch.float32)

            for batch_pos, step_count in step_plan:
                source_tokens = self._tokenize(source_texts[source_idx[batch_pos]])
                target_tokens = self._tokenize(target_texts[target_idx[batch_pos]])
                target_continuation = target_tokens[:, 1:]
                current = source_tokens.clone()

                for step in range(step_count):
                    next_token = target_continuation[0, step].view(1)
                    step_coeffs = None

                    def _hook(act, hook):
                        nonlocal step_coeffs
                        steering = self._apply_psr_steering(
                            act[0].to(dtype=torch.float32),
                            scorer_forward,
                            direction,
                        )
                        step_coeffs = steering["coeffs"]
                        return steering["steered_hidden_states"].unsqueeze(0).to(
                            dtype=act.dtype,
                            device=act.device,
                        )

                    logits = self.model.run_with_hooks(current, fwd_hooks=[(self.hook_name, _hook)])
                    lm_loss = F.cross_entropy(logits[0, -1, :].unsqueeze(0), next_token)
                    if step_coeffs is None:
                        raise RuntimeError("PSR hook did not produce coefficients.")
                    coverage_loss = torch.relu(1.0 - step_coeffs.sum())
                    step_objective = lm_loss + lambda_coeff_coverage * coverage_loss
                    (step_objective / expected_steps).backward()

                    lm_sum += float(lm_loss.detach().item())
                    coeff_mean_sum += float(step_coeffs.detach().mean().item())
                    coeff_max_sum += float(step_coeffs.detach().max().item())
                    coverage_sum = coverage_sum + coverage_loss.detach()
                    processed_steps += 1

                    current = torch.cat(
                        [current, next_token.view(1, 1).to(self.device)],
                        dim=1,
                    ).detach()

                    del logits, lm_loss, coverage_loss, step_objective, next_token, step_coeffs
                del source_tokens, target_tokens, target_continuation, current

            if processed_steps == 0:
                raise RuntimeError("PSR training did not process any teacher-forcing steps.")

            scorer_l2 = torch.zeros((), device=self.device, dtype=torch.float32)
            for param in scorer.parameters():
                scorer_l2 = scorer_l2 + param.pow(2).sum()
            direction_l2 = direction.pow(2).sum()
            regularizer = lambda_direction_l2 * direction_l2 + lambda_scorer_l2 * scorer_l2
            regularizer.backward()
            torch.nn.utils.clip_grad_norm_(
                list(scorer.parameters()) + [direction],
                max_norm=grad_clip,
            )
            optimizer.step()

            reg_value = float(regularizer.detach().item())
            lm_avg = float(lm_sum / processed_steps)
            coeff_mean_avg = float(coeff_mean_sum / processed_steps)
            coeff_max_avg = float(coeff_max_sum / processed_steps)
            objective_value = float(lm_avg + reg_value + lambda_coeff_coverage * coverage_sum.item() / processed_steps)

            losses["total"].append(objective_value)
            losses["lm"].append(lm_avg)
            losses["reg"].append(reg_value)
            losses["coeff_mean"].append(coeff_mean_avg)
            losses["coeff_max"].append(coeff_max_avg)
            losses["processed_steps"].append(int(processed_steps))

            if (it + 1) % 10 == 0 or it == 0:
                print(
                    f"PSR iter {it + 1}/{max_iter}  loss={objective_value:.4f}  "
                    f"(lm={lm_avg:.4f}  reg={reg_value:.4f}  "
                    f"coeff_mean={coeff_mean_avg:.4f}  coeff_max={coeff_max_avg:.4f})"
                )

            del regularizer, scorer_l2, direction_l2, coverage_sum
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        scorer.eval()
        direction_np = direction.detach().cpu().to(torch.float32).numpy()
        return direction_np, direction_np.copy(), losses, scorer

    # ------------------------------------------------------------------
    # Testing / generation
    # ------------------------------------------------------------------

    def _eos_token_ids(self):
        tokenizer = getattr(self.model, "tokenizer", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eos_ids = set()
        if isinstance(eos_id, (list, tuple, set)):
            eos_ids.update(int(item) for item in eos_id if item is not None)
        elif eos_id is not None:
            eos_ids.add(int(eos_id))

        if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
            for token in ("<|end_of_text|>", "<|eot_id|>", "</s>"):
                token_id = tokenizer.convert_tokens_to_ids(token)
                if isinstance(token_id, int) and token_id >= 0:
                    eos_ids.add(int(token_id))

        return eos_ids

    def _sample_next_token(
        self,
        logits,
        temperature=0.7,
        top_p=1.0,
        banned_token_ids=None,
    ):
        if banned_token_ids:
            logits = logits.clone()
            vocab_size = logits.shape[0]
            for token_id in banned_token_ids:
                if 0 <= int(token_id) < vocab_size:
                    logits[int(token_id)] = -torch.inf

        if temperature <= 0:
            return logits.argmax()

        probs = torch.softmax(logits / temperature, dim=0)
        if 0 < top_p < 1:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=0)
            remove_mask = cumulative > top_p
            remove_mask[1:] = remove_mask[:-1].clone()
            remove_mask[0] = False
            sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
            probs = torch.zeros_like(probs).scatter(0, sorted_indices, sorted_probs)
            probs_sum = probs.sum()
            if probs_sum <= 0:
                return logits.argmax()
            probs = probs / probs_sum

        return torch.multinomial(probs, num_samples=1).squeeze()

    def generate_steered(
        self,
        text,
        ssv,
        scale=1.0,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
    ):
        tokens = self.model.to_tokens(text).to(self.device)

        def _hook(act, hook):
            last = act[0, -1, :].clone()
            latent = self._encode(last)
            steered = latent + ssv * scale
            new_act = self._decode_and_steer(steered, last.device, last.dtype)
            act[0, -1, :] = new_act
            return act

        with torch.no_grad():
            current = tokens.clone()
            for _ in range(max_new_tokens):
                logits = self.model.run_with_hooks(current, fwd_hooks=[(self.hook_name, _hook)])
                next_token = self._sample_next_token(
                    logits[0, -1, :],
                    temperature,
                    top_p,
                )
                current = torch.cat([current, next_token.view(1, 1)], dim=1)
        return self.model.to_string(current)

    def generate_steered_fixed_prompt_position(
        self,
        text,
        ssv,
        position_spec,
        scale=1.0,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
    ):
        tokens = self.model.to_tokens(text).to(self.device)
        prompt_len = int(tokens.size(1))
        resolved_position = resolve_prompt_position(prompt_len, str(position_spec))
        if resolved_position is None:
            raise ValueError(
                f"Position spec {position_spec!r} is invalid for prompt length {prompt_len}."
            )

        ssv_np = np.asarray(ssv, dtype=np.float32)
        token_text = None
        if hasattr(self.model, "to_str_tokens"):
            try:
                string_tokens = self.model.to_str_tokens(tokens[0].detach().cpu())
                token_text = string_tokens[resolved_position]
            except Exception:
                token_text = None

        def _hook(act, hook):
            target = act[0, resolved_position, :].clone()
            latent = self._encode(target)
            steered = latent + ssv_np * scale
            new_act = self._decode_and_steer(steered, target.device, target.dtype)
            act[0, resolved_position, :] = new_act
            return act

        with torch.no_grad():
            current = tokens.clone()
            for _ in range(max_new_tokens):
                logits = self.model.run_with_hooks(current, fwd_hooks=[(self.hook_name, _hook)])
                next_token = self._sample_next_token(
                    logits[0, -1, :],
                    temperature,
                    top_p,
                )
                current = torch.cat([current, next_token.view(1, 1)], dim=1)

        metadata = {
            "position_spec": str(position_spec),
            "resolved_position": int(resolved_position),
            "prompt_length": int(prompt_len),
            "token_text": token_text,
        }
        return self.model.to_string(current), metadata

    def generate_steered_tokenlevel(
        self,
        text,
        ssv,
        scorer: TokenLevelScorer,
        important_dims,
        *,
        scale=1.0,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
        metadata_top_k=5,
        max_metadata_steps: Optional[int] = None,
    ):
        tokens = self.model.to_tokens(text).to(self.device)
        important_dims = np.asarray(important_dims, dtype=np.int64)
        ssv_selected = torch.tensor(
            np.asarray(ssv, dtype=np.float32)[important_dims],
            dtype=torch.float32,
            device=self.device,
        )
        metadata = {"steps": []}

        scorer.eval()
        with torch.no_grad():
            current = tokens.clone()
            for step in range(max_new_tokens):
                prefix_residuals = self._get_prefix_residuals_from_tokens(current)
                prefix_latents = self._encode_prefix_latents(prefix_residuals).detach()
                steering = self._apply_tokenlevel_steering(
                    prefix_residuals,
                    prefix_latents,
                    important_dims,
                    scorer,
                    ssv_selected,
                    scale=scale,
                )
                logits = self._run_with_replaced_prefix(current, steering["decoded_prefix"])
                next_token = self._sample_next_token(
                    logits[0, -1, :],
                    temperature,
                    top_p,
                )
                current = torch.cat([current, next_token.view(1, 1)], dim=1)

                if max_metadata_steps is None or step < max_metadata_steps:
                    metadata["steps"].append(
                        self._summarize_token_weights(
                            current[:, :-1],
                            steering["weights"],
                            step,
                            top_k=metadata_top_k,
                        )
                    )

        metadata["num_steps_recorded"] = len(metadata["steps"])
        metadata["final_sequence_length"] = int(current.size(1))
        return self.model.to_string(current), metadata

    def generate_steered_psr(
        self,
        text,
        direction,
        scorer: PSRScorer,
        *,
        scale=1.0,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
        metadata_top_k=5,
        max_metadata_steps: Optional[int] = None,
    ):
        tokens = self.model.to_tokens(text).to(self.device)
        direction_tensor = torch.tensor(
            np.asarray(direction, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        metadata = {"steps": []}

        scorer.eval()
        with torch.no_grad():
            current = tokens.clone()
            for step in range(max_new_tokens):
                step_coeffs = None

                def _hook(act, hook):
                    nonlocal step_coeffs
                    steering = self._apply_psr_steering(
                        act[0].to(dtype=torch.float32),
                        scorer,
                        direction_tensor,
                        scale=scale,
                    )
                    step_coeffs = steering["coeffs"]
                    return steering["steered_hidden_states"].unsqueeze(0).to(
                        dtype=act.dtype,
                        device=act.device,
                    )

                logits = self.model.run_with_hooks(current, fwd_hooks=[(self.hook_name, _hook)])
                next_token = self._sample_next_token(
                    logits[0, -1, :],
                    temperature,
                    top_p,
                )
                current = torch.cat([current, next_token.view(1, 1)], dim=1)

                if step_coeffs is not None and (
                    max_metadata_steps is None or step < max_metadata_steps
                ):
                    metadata["steps"].append(
                        self._summarize_token_weights(
                            current[:, :-1],
                            step_coeffs.detach(),
                            step,
                            top_k=metadata_top_k,
                        )
                    )

        metadata["num_steps_recorded"] = len(metadata["steps"])
        metadata["final_sequence_length"] = int(current.size(1))
        return self.model.to_string(current), metadata

    def generate_baseline(
        self,
        text,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
    ):
        tokens = self.model.to_tokens(text).to(self.device)
        with torch.no_grad():
            current = tokens.clone()
            for _ in range(max_new_tokens):
                logits = self.model(current)
                next_token = self._sample_next_token(
                    logits[0, -1, :],
                    temperature,
                    top_p,
                )
                current = torch.cat([current, next_token.view(1, 1)], dim=1)
        return self.model.to_string(current)

    def test(
        self,
        ssv,
        test_texts,
        scale_factors=None,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
    ):
        if scale_factors is None:
            scale_factors = [float(i) for i in range(1, 11)]

        results = {float(scale): [] for scale in scale_factors}
        results["baseline"] = []

        for i, text in enumerate(test_texts):
            print(f"\n===== Statement {i + 1}/{len(test_texts)} =====")
            print(f"Input: {text}")

            baseline = self.generate_baseline(
                text,
                max_new_tokens,
                temperature,
                top_p,
                min_new_tokens,
            )
            print(f"\n[Baseline]\n{baseline}")
            results["baseline"].append({"original_input": text, "generated": baseline})

            for scale in scale_factors:
                steered = self.generate_steered(
                    text,
                    ssv,
                    scale,
                    max_new_tokens,
                    temperature,
                    top_p,
                    min_new_tokens,
                )
                print(f"\n[Scale {scale}]\n{steered}")
                results[float(scale)].append({"original_input": text, "generated": steered})

        return results

    def test_tokenlevel(
        self,
        ssv,
        scorer: TokenLevelScorer,
        important_dims,
        test_texts,
        scale_factors=None,
        *,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
        metadata_top_k=5,
        max_metadata_steps: Optional[int] = None,
    ):
        if scale_factors is None:
            scale_factors = [float(i) for i in range(1, 11)]

        results = {float(scale): [] for scale in scale_factors}
        results["baseline"] = []
        metadata = {f"{float(scale):.1f}": [] for scale in scale_factors}

        for i, text in enumerate(test_texts):
            print(f"\n===== Statement {i + 1}/{len(test_texts)} =====")
            print(f"Input: {text}")

            baseline = self.generate_baseline(
                text,
                max_new_tokens,
                temperature,
                top_p,
                min_new_tokens,
            )
            print(f"\n[Baseline]\n{baseline}")
            results["baseline"].append({"original_input": text, "generated": baseline})

            for scale in scale_factors:
                steered, sample_metadata = self.generate_steered_tokenlevel(
                    text,
                    ssv,
                    scorer,
                    important_dims,
                    scale=scale,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    min_new_tokens=min_new_tokens,
                    metadata_top_k=metadata_top_k,
                    max_metadata_steps=max_metadata_steps,
                )
                print(f"\n[Scale {scale}]\n{steered}")
                results[float(scale)].append({"original_input": text, "generated": steered})
                metadata[f"{float(scale):.1f}"].append(
                    {"original_input": text, **sample_metadata}
                )

        return results, metadata

    def test_psr(
        self,
        direction,
        scorer: PSRScorer,
        test_texts,
        scale_factors=None,
        *,
        max_new_tokens=50,
        temperature=0.7,
        top_p=1.0,
        min_new_tokens=0,
        metadata_top_k=5,
        max_metadata_steps: Optional[int] = None,
    ):
        if scale_factors is None:
            scale_factors = [float(i) for i in range(1, 11)]

        results = {float(scale): [] for scale in scale_factors}
        results["baseline"] = []
        metadata = {f"{float(scale):.1f}": [] for scale in scale_factors}

        for i, text in enumerate(test_texts):
            print(f"\n===== Statement {i + 1}/{len(test_texts)} =====")
            print(f"Input: {text}")

            baseline = self.generate_baseline(
                text,
                max_new_tokens,
                temperature,
                top_p,
                min_new_tokens,
            )
            print(f"\n[Baseline]\n{baseline}")
            results["baseline"].append({"original_input": text, "generated": baseline})

            for scale in scale_factors:
                steered, sample_metadata = self.generate_steered_psr(
                    text,
                    direction,
                    scorer,
                    scale=scale,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    min_new_tokens=min_new_tokens,
                    metadata_top_k=metadata_top_k,
                    max_metadata_steps=max_metadata_steps,
                )
                print(f"\n[Scale {scale}]\n{steered}")
                results[float(scale)].append({"original_input": text, "generated": steered})
                metadata[f"{float(scale):.1f}"].append(
                    {"original_input": text, **sample_metadata}
                )

        return results, metadata

    # ------------------------------------------------------------------
    # Training-free contrastive feature extraction
    # ------------------------------------------------------------------

    def extract_features_without_training(
        self,
        class_a_texts,
        class_b_texts,
        top_k=30,
        verbose=True,
    ):
        d_sae = self.sae_f32.cfg.d_sae

        if verbose:
            print(f"Processing class A ({len(class_a_texts)} samples)...")
        class_a_latents = []
        for text in tqdm(class_a_texts, desc="Class A", disable=not verbose):
            act, _ = self._get_last_token_activation(text)
            if act is not None:
                class_a_latents.append(self._encode(act))

        if verbose:
            print(f"Processing class B ({len(class_b_texts)} samples)...")
        class_b_latents = []
        for text in tqdm(class_b_texts, desc="Class B", disable=not verbose):
            act, _ = self._get_last_token_activation(text)
            if act is not None:
                class_b_latents.append(self._encode(act))

        class_a_acts = np.array(class_a_latents)
        class_b_acts = np.array(class_b_latents)

        class_a_mean = class_a_acts.mean(axis=0)
        class_b_mean = class_b_acts.mean(axis=0)
        contrastive_score = class_b_mean - class_a_mean

        class_b_idx = np.argsort(contrastive_score)[-top_k:][::-1]
        class_a_idx = np.argsort(contrastive_score)[:top_k]

        steering_vector = np.zeros(d_sae, dtype=np.float32)
        steering_vector[class_b_idx] = contrastive_score[class_b_idx]
        steering_vector[class_a_idx] = contrastive_score[class_a_idx]

        return steering_vector, class_a_idx, class_b_idx, contrastive_score

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        del self.sae_f32
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
