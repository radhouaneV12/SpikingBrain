from types import SimpleNamespace
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from transformers.modeling_outputs import CausalLMOutputWithPast

import spikingbrain.runtime as runtime_mod
from spikingbrain.inference.hymeta_engine import HyMetaInferenceEngine
from spikingbrain.inference.sparsity_hooks import SparsityTelemetry
from spikingbrain.runtime import SpikingBrainRuntime
from spikingbrain.server.app import create_app
from spikingbrain.webui.dashboard import build_webui


class DummyQuantLinear(nn.Linear):
    """Mimics BICLab W8ASpike QuantLinear attribute interface."""
    def __init__(self, in_features: int, out_features: int, k: float = 3.0):
        super().__init__(in_features, out_features, bias=False)
        self.k = k
        self.weight_quantizer = nn.Identity()


class DummyGLAswaModel(nn.Module):
    """
    Mimics BICLab hf_7B_model GLAswaForCausalLM:
    - forward accepts (input_ids, attention_mask, past_key_values, use_cache)
    - does NOT accept state_cache
    - uses continuous SiLU MLP activation
    """
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, eos_token_id: int = 2):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            max_position_embeddings=512,
            eos_token_id=eos_token_id,
            _name_or_path="BICLab/V1-7B-sft-s3-reasoning",
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.act = nn.SiLU()
        self.mlp_down = nn.Linear(hidden_size, hidden_size, bias=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.seen_use_cache = []
        self.seen_past_kv_types = []
        self.step_counter = 0

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor = None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        self.seen_use_cache.append(use_cache)
        self.seen_past_kv_types.append(type(past_key_values).__name__ if past_key_values is not None else None)
        x = self.embed(input_ids)
        h = self.mlp_down(self.act(x))
        logits = self.lm_head(h)

        # Force deterministic EOS on the 3rd forward call to test stopping
        self.step_counter += 1
        if self.step_counter >= 3:
            logits = torch.full_like(logits, -10.0)
            logits[..., self.config.eos_token_id] = 10.0

        next_cache = (past_key_values or 0) + input_ids.shape[1] if use_cache else None
        return CausalLMOutputWithPast(logits=logits, past_key_values=next_cache)


class DummyHFTokenizer:
    def __init__(self, eos_token_id: int = 2):
        self.eos_token_id = eos_token_id
        self.eos_token = "</s>"
        self.pad_token = None
        self.pad_token_id = None
        self.chat_template = "dummy-template"
        self.vocab = {0: "<pad>", 1: "<s>", 2: "</s>", 5: "Hello", 6: " world", 7: "!"}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        joined = " | ".join(f"{m['role']}:{m['content']}" for m in messages)
        return joined + (" | assistant:" if add_generation_prompt else "")

    def __call__(self, texts, return_tensors="pt", truncation=False, max_length=None):
        ids = [[1, 5, 6]]
        mask = [[1, 1, 1]]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def decode(self, token_ids, skip_special_tokens=True):
        parts = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 1, self.eos_token_id):
                continue
            parts.append(self.vocab.get(int(tid), f"[{tid}]"))
        return "".join(parts)


def test_hymeta_engine_supports_hf_past_key_values_and_eos():
    model = DummyGLAswaModel(eos_token_id=2)
    engine = HyMetaInferenceEngine(model)

    prompt = torch.tensor([[1, 5, 6]], dtype=torch.long)
    mask = torch.ones_like(prompt)

    steps = list(
        engine.generate_stream(
            prompt,
            max_new_tokens=10,
            temperature=0.0,
            attention_mask=mask,
            eos_token_id=2,
        )
    )
    # Prefill (step 0) + Decode (step 1); step 2 hits EOS=2 and stops
    assert len(steps) == 2
    assert steps[0]["phase"] == "prefill"
    assert steps[1]["phase"] == "decode"
    assert model.seen_use_cache == [True, True, True]
    assert model.seen_past_kv_types[0] is None
    assert model.seen_past_kv_types[1] == "int"


def test_sparsity_telemetry_w8aspike_and_activation_fallback():
    # 1. W8ASpike QuantLinear detection
    quant_layer = DummyQuantLinear(8, 4, k=3.0)
    x = torch.tensor([[0.0, 0.0, 5.0, -5.0, 0.0, 0.0, 0.0, 0.0]])
    with SparsityTelemetry(quant_layer) as telemetry:
        _ = quant_layer(x)
    summary = telemetry.get_summary()
    assert summary["telemetry_source"] == "w8aspike_quant_linear"
    assert summary["total_synaptic_elements"] == 8
    assert summary["total_spikes"] == 2
    assert summary["global_sparsity_percent"] == 75.0

    # 2. Continuous activation fallback on DummyGLAswaModel
    hf_model = DummyGLAswaModel()
    with SparsityTelemetry(hf_model) as telemetry_hf:
        _ = hf_model(torch.tensor([[1, 5, 6]], dtype=torch.long))
    summary_hf = telemetry_hf.get_summary()
    assert summary_hf["telemetry_source"] == "activation_probe"
    assert summary_hf["total_synaptic_elements"] > 0


def test_runtime_server_and_webui_load_hf_checkpoint(monkeypatch):
    hf_model = DummyGLAswaModel(vocab_size=16, hidden_size=16, eos_token_id=2)
    hf_tokenizer = DummyHFTokenizer(eos_token_id=2)

    load_calls = {}

    def fake_tok_from_pretrained(path, **kwargs):
        load_calls["tokenizer_path"] = path
        load_calls["tokenizer_kwargs"] = kwargs
        return hf_tokenizer

    def fake_model_from_pretrained(path, **kwargs):
        load_calls["model_path"] = path
        load_calls["model_kwargs"] = kwargs
        return hf_model

    monkeypatch.setattr(runtime_mod.AutoTokenizer, "from_pretrained", fake_tok_from_pretrained)
    monkeypatch.setattr(runtime_mod.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)

    # Server integration with --model-path equivalent
    app = create_app(
        model_path="BICLab/V1-7B-sft-s3-reasoning",
        dtype="float32",
        device="cpu",
    )
    assert load_calls["model_path"] == "BICLab/V1-7B-sft-s3-reasoning"
    assert load_calls["tokenizer_kwargs"]["trust_remote_code"] is True
    assert load_calls["model_kwargs"]["trust_remote_code"] is True
    assert hf_tokenizer.pad_token == "</s>"

    client = TestClient(app)
    health = client.get("/health").json()
    assert health["backend"] == "huggingface"
    assert health["model"] == "V1-7B-sft-s3-reasoning"

    models_resp = client.get("/v1/models").json()
    assert models_resp["data"][0]["id"] == "V1-7B-sft-s3-reasoning"

    # Reset dummy step counter for chat completion tests
    hf_model.step_counter = 0
    sync_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "V1-7B-sft-s3-reasoning",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 6,
            "temperature": 0.0,
            "stream": False,
        },
    )
    assert sync_resp.status_code == 200
    assert sync_resp.headers["X-Neuromorphic-Telemetry-Source"] == "activation_probe"

    # Reset dummy step counter for WebUI test
    hf_model.step_counter = 0
    demo = build_webui(
        model_path="BICLab/V1-7B-sft-s3-reasoning",
        dtype="float32",
        device="cpu",
    )
    assert demo is not None
    rt = SpikingBrainRuntime.from_pretrained_or_default(
        model_path="BICLab/V1-7B-sft-s3-reasoning",
        dtype="float32",
        device="cpu",
    )
    streamed = list(rt.stream_chat([{"role": "user", "content": "Hi"}], max_new_tokens=4, temperature=0.0))
    assert len(streamed) >= 1
    assert streamed[-1]["full_text"] != ""
