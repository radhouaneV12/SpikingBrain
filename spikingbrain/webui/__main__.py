import argparse
from spikingbrain.webui.dashboard import build_webui


def main():
    parser = argparse.ArgumentParser(description="SpikingBrain-7B Gradio WebUI Dashboard")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind (default 7860)")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional HuggingFace repo ID or local SpikingBrain checkpoint path (or set SPIKINGBRAIN_MODEL_PATH)",
    )
    parser.add_argument("--dtype", type=str, default="auto", help="Model dtype: auto, float32, float16, bfloat16")
    parser.add_argument("--device", type=str, default="auto", help="Execution device: auto, cuda, cpu")
    parser.add_argument(
        "--no-trust-remote-code",
        action="store_true",
        help="Disable trust_remote_code=True when loading HuggingFace checkpoints",
    )
    args = parser.parse_args()

    app = build_webui(
        model_path=args.model_path,
        dtype=args.dtype,
        device=args.device,
        trust_remote_code=not args.no_trust_remote_code,
    )
    print(f"[*] Launching SpikingBrain WebUI on http://{args.host}:{args.port}")
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
