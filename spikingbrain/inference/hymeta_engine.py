import inspect
import time
import torch
import torch.nn as nn
from typing import Generator, Dict, Any, Optional, Union, Sequence, Set
from spikingbrain.core.cache import SpikingStateCache
from spikingbrain.inference.sparsity_hooks import SparsityTelemetry


def _normalize_eos_ids(eos_token_id: Optional[Union[int, Sequence[int]]]) -> Set[int]:
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    return {int(tok) for tok in eos_token_id}


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int = 50,
) -> torch.LongTensor:
    """Samples next token ID from [B, V] logits with optional temperature and top-k filtering."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = top_vals[..., -1, None]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class HyMetaInferenceEngine:
    """
    Event-driven high-throughput inference engine for SpikingBrain.
    Supports both standalone SpikingBrain7BForCausalLM and HuggingFace
    AutoModelForCausalLM checkpoints (e.g. GLAswaForCausalLM / W8ASpike).
    Streams output tokens while concurrently measuring micro-level sparsity telemetry.
    """
    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()
        forward_params = inspect.signature(self.model.forward).parameters
        self._accepts_past_kv = "past_key_values" in forward_params
        self._accepts_use_cache = "use_cache" in forward_params
        self._accepts_attention_mask = "attention_mask" in forward_params
        self._accepts_state_cache = "state_cache" in forward_params

    def _forward_step(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        cache: Any,
    ):
        kwargs: Dict[str, Any] = {}
        if self._accepts_attention_mask and attention_mask is not None:
            kwargs["attention_mask"] = attention_mask

        if self._accepts_past_kv:
            kwargs["past_key_values"] = cache
            if self._accepts_use_cache:
                kwargs["use_cache"] = True
        elif self._accepts_state_cache:
            kwargs["state_cache"] = cache

        outputs = self.model(input_ids, **kwargs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        next_cache = getattr(outputs, "past_key_values", cache)
        return logits[:, -1, :], next_cache

    @torch.inference_mode()
    def generate_stream(
        self,
        prompt_ids: torch.LongTensor,
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        top_k: int = 50,
        attention_mask: Optional[torch.Tensor] = None,
        eos_token_id: Optional[Union[int, Sequence[int]]] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Autoregressive generation stream yielding generated token IDs and telemetry per step.
        """
        if max_new_tokens <= 0:
            return

        device = next(self.model.parameters()).device
        curr_input_ids = prompt_ids.to(device)
        curr_mask = attention_mask.to(device) if attention_mask is not None else None
        eos_ids = _normalize_eos_ids(eos_token_id)

        cache: Any = None if self._accepts_past_kv else SpikingStateCache()

        # Phase 1: Prefill prompt
        prefill_start = time.perf_counter()
        with SparsityTelemetry(self.model) as prefill_telemetry:
            next_token_logits, cache = self._forward_step(curr_input_ids, curr_mask, cache)

        prefill_time = time.perf_counter() - prefill_start
        prefill_stats = prefill_telemetry.get_summary()
        next_token = _sample_next_token(next_token_logits, temperature=temperature, top_k=top_k)
        first_token_id = int(next_token.item())
        is_eos = first_token_id in eos_ids

        yield {
            "phase": "prefill",
            "token_id": first_token_id,
            "step": 0,
            "is_eos": is_eos,
            "latency_ms": prefill_time * 1000.0,
            "prefill_sparsity": prefill_stats["global_sparsity_percent"],
            "prefill_spike_rate": prefill_stats["global_spike_rate"],
            "step_spike_rate": prefill_stats["global_spike_rate"],
            "step_sparsity_percent": prefill_stats["global_sparsity_percent"],
            "step_sops": prefill_stats["energy_metrics"]["sops"],
            "step_energy_efficiency": prefill_stats["energy_metrics"]["energy_efficiency_ratio"],
            "layer_spike_rates": prefill_stats["layer_spike_rates"],
            "telemetry_source": prefill_stats["telemetry_source"],
        }

        if is_eos:
            return

        # Phase 2: Autoregressive decoding (T=1 steps with cache)
        for step in range(1, max_new_tokens):
            decode_input = next_token
            if curr_mask is not None:
                ones = torch.ones((curr_mask.shape[0], 1), dtype=curr_mask.dtype, device=device)
                curr_mask = torch.cat([curr_mask, ones], dim=-1)

            step_start = time.perf_counter()
            with SparsityTelemetry(self.model) as step_telemetry:
                next_token_logits, cache = self._forward_step(decode_input, curr_mask, cache)

            step_time = time.perf_counter() - step_start
            step_stats = step_telemetry.get_summary()

            next_token = _sample_next_token(next_token_logits, temperature=temperature, top_k=top_k)
            token_id = int(next_token.item())
            if token_id in eos_ids:
                break

            yield {
                "phase": "decode",
                "token_id": token_id,
                "step": step,
                "latency_ms": step_time * 1000.0,
                "step_spike_rate": step_stats["global_spike_rate"],
                "step_sparsity_percent": step_stats["global_sparsity_percent"],
                "step_sops": step_stats["energy_metrics"]["sops"],
                "step_energy_efficiency": step_stats["energy_metrics"]["energy_efficiency_ratio"],
                "layer_spike_rates": step_stats["layer_spike_rates"],
                "telemetry_source": step_stats["telemetry_source"],
            }
