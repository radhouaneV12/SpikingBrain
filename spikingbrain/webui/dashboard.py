from typing import Any, Optional, Union

import gradio as gr
import pandas as pd
import torch
import torch.nn as nn

from spikingbrain.config import SpikingBrainConfig
from spikingbrain.runtime import SpikingBrainRuntime


def _build_layer_dataframe(step_data: dict, sparsity_str: str) -> pd.DataFrame:
    layer_rates = step_data.get("layer_spike_rates") or {}
    if layer_rates:
        rows = [
            {
                "Layer / Module": name,
                "Active Density": f"{rate:.4f}",
                "Sparsity": f"{(1.0 - rate) * 100.0:.2f}%",
            }
            for name, rate in sorted(layer_rates.items())
        ]
        return pd.DataFrame(rows)

    return pd.DataFrame([
        {
            "Layer / Module": f"global ({step_data.get('telemetry_source', 'none')})",
            "Active Density": f"{step_data.get('step_spike_rate', 0.0):.4f}",
            "Sparsity": sparsity_str,
        }
    ])


def build_webui(
    model: Optional[nn.Module] = None,
    config: Optional[SpikingBrainConfig] = None,
    model_path: Optional[str] = None,
    tokenizer: Any = None,
    dtype: Union[str, torch.dtype] = "auto",
    device: Union[str, torch.device] = "auto",
    trust_remote_code: bool = True,
) -> gr.Blocks:
    runtime = SpikingBrainRuntime.from_pretrained_or_default(
        model=model,
        config=config,
        model_path=model_path,
        tokenizer=tokenizer,
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
    )

    def chat_stream(
        messages,
        v_threshold: float,
        leak_factor: float,
        temperature: float,
        max_tokens: int,
    ):
        total_lat_ms = 0.0
        token_count = 0

        for step_data in runtime.stream_chat(
            messages,
            max_new_tokens=int(max_tokens),
            temperature=float(temperature),
            v_threshold=float(v_threshold),
            leak_factor=float(leak_factor),
        ):
            token_count += 1
            total_lat_ms += float(step_data.get("latency_ms", 0.0))

            sparsity_str = f"{step_data['step_sparsity_percent']:.2f}%"
            sops_str = f"{step_data['step_sops']:,}"
            eer_str = f"{step_data['step_energy_efficiency']:.2f}x"
            tok_per_sec = (
                f"{(token_count / (total_lat_ms / 1000.0)):.2f} tok/s"
                if total_lat_ms > 0
                else "0 tok/s"
            )
            layer_df = _build_layer_dataframe(step_data, sparsity_str)

            yield (
                step_data["full_text"],
                sparsity_str,
                sops_str,
                eer_str,
                tok_per_sec,
                layer_df,
            )

    with gr.Blocks(title="SpikingBrain-7B Playground") as demo:
        gr.Markdown(
            f"""
            # ⚡ SpikingBrain-7B Neuromorphic Playground
            ### High-Throughput Event-Driven LLM Inference & Live Sparsity Dashboard
            **Model:** `{runtime.model_id}` | **Backend:** `{runtime.backend}` | **Device:** `{runtime.device}`
            """
        )

        with gr.Row():
            # Left: Chat and controls
            with gr.Column(scale=5):
                chatbot = gr.Chatbot(label="Conversation", height=420)
                msg_input = gr.Textbox(placeholder="Ask SpikingBrain something...", label="Input Prompt")
                with gr.Row():
                    send_btn = gr.Button("Generate ⚡", variant="primary")
                    clear_btn = gr.Button("Clear")

                with gr.Accordion("⚙️ Neuromorphic & Sampling Hyperparameters", open=False):
                    v_th_slider = gr.Slider(0.1, 2.0, value=0.8, step=0.05, label="Membrane Threshold (V_th)")
                    leak_slider = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Membrane Leak Factor (β)")
                    temp_slider = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature")
                    max_tok_slider = gr.Slider(8, 256, value=32, step=8, label="Max Generated Tokens")

            # Right: Live Diagnostics
            with gr.Column(scale=5):
                gr.Markdown("### 📊 Live Neuromorphic Telemetry")
                with gr.Row():
                    sparsity_card = gr.Textbox(label="Global Sparsity", value="-- %")
                    sops_card = gr.Textbox(label="Synaptic Operations", value="-- SOPs")
                with gr.Row():
                    eer_card = gr.Textbox(label="Energy Savings Factor", value="-- x")
                    speed_card = gr.Textbox(label="Throughput", value="-- tok/s")

                layer_table = gr.Dataframe(
                    headers=["Layer / Module", "Active Density", "Sparsity"],
                    label="Layer-wise Event Density Breakdown",
                )

        def user_submit(user_msg, chat_hist):
            chat_hist = chat_hist or []
            return "", chat_hist + [{"role": "user", "content": user_msg}]

        def bot_stream(chat_hist, v_th, leak, temp, max_tok):
            conversation = [
                {"role": m["role"], "content": m["content"]}
                for m in chat_hist
                if isinstance(m, dict) and m.get("content") is not None
            ]
            chat_hist.append({"role": "assistant", "content": ""})
            for part_text, sp, sops, eer, spd, l_df in chat_stream(
                conversation, v_th, leak, temp, max_tok
            ):
                chat_hist[-1]["content"] = part_text
                yield chat_hist, sp, sops, eer, spd, l_df

        msg_input.submit(
            user_submit, [msg_input, chatbot], [msg_input, chatbot], queue=False
        ).then(
            bot_stream, [chatbot, v_th_slider, leak_slider, temp_slider, max_tok_slider],
            [chatbot, sparsity_card, sops_card, eer_card, speed_card, layer_table]
        )

        send_btn.click(
            user_submit, [msg_input, chatbot], [msg_input, chatbot], queue=False
        ).then(
            bot_stream, [chatbot, v_th_slider, leak_slider, temp_slider, max_tok_slider],
            [chatbot, sparsity_card, sops_card, eer_card, speed_card, layer_table]
        )

        clear_btn.click(lambda: [], None, chatbot, queue=False)

    return demo
