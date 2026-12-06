#!/usr/bin/env python3
"""Interactive CLI chat for MicroAgentLM with live symbolic thought/tool traces and perf stats."""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microagent.config import ModelConfig
from microagent.model import MicroAgentLM
from microagent.quantize import load_int8_checkpoint
from microagent.runtime import AgentRuntime
from microagent.tokenizer import ByteBPETokenizer
from microagent.tools import build_default_tools


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive MicroAgent CLI")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/micro_agent_int8.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--workspace", type=str, default="workspace_sample")
    parser.add_argument("--memory-file", type=str, default=None)
    parser.add_argument("--unconstrained", action="store_true", help="Disable FSM constrained decoding")
    parser.add_argument("--stateful-kv", action="store_true", help="Keep KV-cache across turns (for multi-turn fine-tuned checkpoints)")
    parser.add_argument("--temp", type=float, default=0.0)
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint) or not os.path.isfile(args.tokenizer):
        print("Checkpoint or tokenizer missing. Run train_tokenizer.py and train_all.py first.")
        sys.exit(1)

    tok = ByteBPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("format") == "int8_packed":
        model, _ = load_int8_checkpoint(MicroAgentLM, args.checkpoint)
        fmt = "INT8-Packed"
    else:
        cfg = ModelConfig.from_dict(ckpt["config"])
        model = MicroAgentLM(cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        fmt = "FP32"

    mb = os.path.getsize(args.checkpoint) / (1024 * 1024)
    tools = build_default_tools(args.workspace, memory_path=args.memory_file)
    rt = AgentRuntime(model, tok, tools, max_tool_calls=4, constrained=not args.unconstrained)
    session = rt.new_session() if args.stateful_kv else None

    print(f"=== MicroAgent CLI ({fmt}, {mb:.2f} MB, 10 effective layers) ===")
    print(f"Workspace: {os.path.abspath(args.workspace)} | Tools: {', '.join(tools.tool_names)}")
    print("Type 'quit' or 'reset' to clear session.\n")

    def on_event(kind: str, text: str) -> None:
        labels = {"think": "  [think]", "call": "  [call] ", "obs": "  [obs]  ", "ans": "Agent>  "}
        print(f"{labels.get(kind, kind)} {text}", flush=True)

    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit"):
            break
        if prompt.lower() == "reset":
            if args.stateful_kv:
                session = rt.new_session()
            tools.tools["memory"].data.clear()
            print("Session and memory cleared.\n")
            continue

        if session is not None:
            res = session.ask(prompt, temperature=args.temp, on_event=on_event)
        else:
            res = rt.run(prompt, temperature=args.temp, on_event=on_event)
        print(
            f"  [stats] {res.tokens_generated} tok ({res.forced_tokens} fast-fwd) | "
            f"{res.elapsed_ms:.1f} ms | {res.tokens_per_sec:.1f} tok/s | tools={res.tool_calls_made}\n"
        )


if __name__ == "__main__":
    main()
