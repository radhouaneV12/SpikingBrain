import json
from typing import Any, Generator, Optional, Union

import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from spikingbrain.config import SpikingBrainConfig
from spikingbrain.inference.sparsity_hooks import SparsityTelemetry
from spikingbrain.runtime import SpikingBrainRuntime
from spikingbrain.server.protocol import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChunkChoice,
    DeltaMessage,
    ModelCard,
    ModelList,
    NeuromorphicMetrics,
    UsageInfo,
)


def create_app(
    model: Optional[nn.Module] = None,
    config: Optional[SpikingBrainConfig] = None,
    model_path: Optional[str] = None,
    tokenizer: Any = None,
    dtype: Union[str, torch.dtype] = "auto",
    device: Union[str, torch.device] = "auto",
    trust_remote_code: bool = True,
) -> FastAPI:
    app = FastAPI(
        title="SpikingBrain-7B OpenAI-Compatible API",
        description="High-throughput event-driven inference server for SpikingBrain hybrid SNN foundation model",
        version="0.2.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    runtime = SpikingBrainRuntime.from_pretrained_or_default(
        model=model,
        config=config,
        model_path=model_path,
        tokenizer=tokenizer,
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
    )

    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "model": runtime.model_id,
            "backend": runtime.backend,
            "device": str(runtime.device),
            "cuda_available": torch.cuda.is_available(),
        }

    @app.get("/v1/models", response_model=ModelList)
    async def list_models():
        return ModelList(data=[ModelCard(id=runtime.model_id)])

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        max_tokens = request.max_tokens or 32
        temperature = 0.7 if request.temperature is None else float(request.temperature)

        if request.stream:
            def event_stream() -> Generator[str, None, None]:
                init_chunk = ChatCompletionChunk(
                    model=runtime.model_id,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(role="assistant", content=""))],
                )
                yield f"data: {json.dumps(init_chunk.model_dump())}\n\n"

                for step_data in runtime.stream_chat(
                    request.messages,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                ):
                    chunk = ChatCompletionChunk(
                        model=runtime.model_id,
                        choices=[ChunkChoice(index=0, delta=DeltaMessage(content=step_data["delta_text"]))],
                        neuromorphic_step_telemetry={
                            "phase": step_data["phase"],
                            "step": step_data["step"],
                            "sparsity_percent": step_data["step_sparsity_percent"],
                            "sops": step_data["step_sops"],
                            "energy_savings_ratio": step_data["step_energy_efficiency"],
                            "latency_ms": step_data["latency_ms"],
                            "telemetry_source": step_data["telemetry_source"],
                        },
                    )
                    yield f"data: {json.dumps(chunk.model_dump())}\n\n"

                end_chunk = ChatCompletionChunk(
                    model=runtime.model_id,
                    choices=[ChunkChoice(index=0, delta=DeltaMessage(), finish_reason="stop")],
                )
                yield f"data: {json.dumps(end_chunk.model_dump())}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Neuromorphic-Model": runtime.model_id,
                },
            )

        # Non-streaming synchronous path
        response_text = ""
        prompt_tokens = 0
        completion_tokens = 0

        with SparsityTelemetry(runtime.model) as telemetry:
            for step_data in runtime.stream_chat(
                request.messages,
                max_new_tokens=max_tokens,
                temperature=temperature,
            ):
                response_text = step_data["full_text"]
                prompt_tokens = step_data["prompt_tokens"]
                completion_tokens = step_data["completion_tokens"]

        summary = telemetry.get_summary()
        em = summary["energy_metrics"]

        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            neuromorphic_telemetry=NeuromorphicMetrics(
                global_spike_rate=summary["global_spike_rate"],
                global_sparsity_percent=summary["global_sparsity_percent"],
                dense_baseline_flops=em["dense_flops"],
                synaptic_operations_sops=em["sops"],
                dense_energy_joules=em["dense_energy_joules"],
                snn_energy_joules=em["snn_energy_joules"],
                energy_savings_ratio=em["energy_efficiency_ratio"],
            ),
        )

        resp = ChatCompletionResponse(
            model=runtime.model_id,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=response_text),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )

        headers = {
            "X-Neuromorphic-Sparsity": f"{summary['global_sparsity_percent']:.2f}%",
            "X-Synaptic-Operations-SOPs": str(em["sops"]),
            "X-Energy-Savings-Ratio": f"{em['energy_efficiency_ratio']:.2f}x",
            "X-Neuromorphic-Telemetry-Source": summary["telemetry_source"],
        }
        return JSONResponse(content=resp.model_dump(), headers=headers)

    return app
