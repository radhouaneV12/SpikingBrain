import os
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from spikingbrain.config import SpikingBrainConfig
from spikingbrain.core.modeling_spikingbrain import SpikingBrain7BForCausalLM
from spikingbrain.inference.hymeta_engine import HyMetaInferenceEngine


def resolve_device(device: Union[str, torch.device] = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if not device or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_dtype(dtype: Union[str, torch.dtype] = "auto", device: Optional[torch.device] = None) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    normalized = (dtype or "auto").lower()
    if normalized == "auto":
        if device is not None and device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype}'. Expected one of: auto, float32, float16, bfloat16.")
    return mapping[normalized]


class PrototypeTokenizer:
    """
    Lightweight deterministic fallback tokenizer used when running the
    standalone prototype SpikingBrain7BForCausalLM without external weights.
    """
    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = max(int(vocab_size), 128)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2

    def encode_text(self, text: str, max_length: int = 64) -> List[int]:
        span = max(self.vocab_size - 16, 64)
        token_ids = [((ord(ch) % span) + 8) for ch in text[:max_length]]
        return token_ids or [10]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        chars = []
        for tok in token_ids:
            if skip_special_tokens and tok in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
                continue
            chars.append(chr((int(tok) % 70) + 32))
        return "".join(chars)


def _normalize_messages(messages: Sequence[Any]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, dict):
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
        else:
            role = str(getattr(msg, "role", "user"))
            content = str(getattr(msg, "content", ""))
        normalized.append({"role": role, "content": content})
    return normalized


class SpikingBrainRuntime:
    """
    Unified runtime managing model/tokenizer resolution, prompt formatting,
    streaming generation, and neuromorphic sparsity telemetry.

    Supports both:
    - Real HuggingFace / BICLab SpikingBrain-7B checkpoints (`model_path`)
    - Standalone prototype SpikingBrain7BForCausalLM (zero-download offline fallback)
    """
    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        device: torch.device,
        model_id: str,
        backend: str,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model_id = model_id
        self.backend = backend
        self.is_prototype = isinstance(tokenizer, PrototypeTokenizer)
        self.engine = HyMetaInferenceEngine(self.model)

    @classmethod
    def from_pretrained_or_default(
        cls,
        model: Optional[nn.Module] = None,
        config: Optional[SpikingBrainConfig] = None,
        model_path: Optional[str] = None,
        tokenizer: Any = None,
        dtype: Union[str, torch.dtype] = "auto",
        device: Union[str, torch.device] = "auto",
        trust_remote_code: bool = True,
    ) -> "SpikingBrainRuntime":
        resolved_device = resolve_device(device)
        resolved_path = model_path or os.environ.get("SPIKINGBRAIN_MODEL_PATH")

        if model is None and resolved_path:
            resolved_dtype = resolve_dtype(dtype, resolved_device)
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(
                    resolved_path,
                    padding_side="left",
                    truncation_side="left",
                    trust_remote_code=trust_remote_code,
                )
                if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                    tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                resolved_path,
                trust_remote_code=trust_remote_code,
                torch_dtype=resolved_dtype,
            )
            if not hasattr(model, "hf_device_map"):
                model = model.to(resolved_device)
            model.eval()
            model_id = os.path.basename(os.path.normpath(resolved_path)) or resolved_path
            return cls(
                model=model,
                tokenizer=tokenizer,
                device=resolved_device,
                model_id=model_id,
                backend="huggingface",
            )

        if model is None:
            cfg = config or SpikingBrainConfig(
                vocab_size=1000,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=8,
                v_threshold=0.8,
                leak_factor=0.9,
            )
            model = SpikingBrain7BForCausalLM(cfg).to(resolved_device)
            backend = "standalone_prototype"
            model_id = "spikingbrain-7b"
        else:
            if not hasattr(model, "hf_device_map"):
                model = model.to(resolved_device)
            backend = "custom_model"
            model_id = getattr(getattr(model, "config", None), "_name_or_path", "") or "spikingbrain-7b"

        model.eval()
        if tokenizer is None:
            if resolved_path:
                tokenizer = AutoTokenizer.from_pretrained(
                    resolved_path,
                    padding_side="left",
                    truncation_side="left",
                    trust_remote_code=trust_remote_code,
                )
                if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
                    tokenizer.pad_token = tokenizer.eos_token
            else:
                vocab_size = getattr(getattr(model, "config", None), "vocab_size", 1000)
                tokenizer = PrototypeTokenizer(vocab_size=vocab_size)

        return cls(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            model_id=model_id,
            backend=backend,
        )

    def encode_messages(self, messages: Sequence[Any]) -> Tuple[torch.LongTensor, Optional[torch.Tensor]]:
        normalized = _normalize_messages(messages)
        if self.is_prototype:
            text = " ".join(m["content"] for m in normalized)
            ids = self.tokenizer.encode_text(text)
            return torch.tensor([ids], dtype=torch.long, device=self.device), None

        if getattr(self.tokenizer, "chat_template", None):
            try:
                text = self.tokenizer.apply_chat_template(
                    normalized,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text = "\n".join(f"{m['role']}: {m['content']}" for m in normalized)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in normalized)

        max_pos = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        tokenize_kwargs: Dict[str, Any] = {"return_tensors": "pt"}
        if isinstance(max_pos, int) and max_pos > 128:
            tokenize_kwargs["truncation"] = True
            tokenize_kwargs["max_length"] = max_pos - 64

        encoded = self.tokenizer([text], **tokenize_kwargs)
        input_ids = encoded["input_ids"].to(self.device)
        attn_mask = encoded.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(self.device)
        return input_ids, attn_mask

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=True)

    def apply_neuromorphic_params(
        self,
        v_threshold: Optional[float] = None,
        leak_factor: Optional[float] = None,
    ) -> None:
        cfg = getattr(self.model, "config", None)
        if v_threshold is not None and cfg is not None and hasattr(cfg, "v_threshold"):
            cfg.v_threshold = float(v_threshold)
        if leak_factor is not None and cfg is not None and hasattr(cfg, "leak_factor"):
            cfg.leak_factor = float(leak_factor)

        for module in self.model.modules():
            if v_threshold is not None and hasattr(module, "v_threshold"):
                module.v_threshold = float(v_threshold)
            if leak_factor is not None and hasattr(module, "leak_factor"):
                module.leak_factor = float(leak_factor)

    def stream_chat(
        self,
        messages: Sequence[Any],
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        top_k: int = 50,
        v_threshold: Optional[float] = None,
        leak_factor: Optional[float] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        self.apply_neuromorphic_params(v_threshold=v_threshold, leak_factor=leak_factor)
        input_ids, attention_mask = self.encode_messages(messages)
        eos_id = None if self.is_prototype else getattr(self.tokenizer, "eos_token_id", None)

        generated_ids: List[int] = []
        prev_text = ""

        for step_data in self.engine.generate_stream(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            attention_mask=attention_mask,
            eos_token_id=eos_id,
        ):
            if step_data.get("is_eos"):
                return

            generated_ids.append(step_data["token_id"])
            full_text = self.decode_tokens(generated_ids)
            if full_text.startswith(prev_text):
                delta_text = full_text[len(prev_text):]
            else:
                delta_text = self.decode_tokens([step_data["token_id"]])
            prev_text = full_text

            yield {
                **step_data,
                "prompt_tokens": int(input_ids.shape[1]),
                "completion_tokens": len(generated_ids),
                "delta_text": delta_text,
                "full_text": full_text,
            }
