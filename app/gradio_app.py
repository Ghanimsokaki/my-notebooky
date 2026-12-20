#!/usr/bin/env python
"""Optional chat UI for the agent (Gradio).

    pip install gradio
    python app/gradio_app.py            # local
    python app/gradio_app.py --share    # public link (Colab / ModelScope)

The agent runs the same numerical tools as the notebook: engine design, launch
vehicle + STL, C-MAPSS RUL report, warp energy budget.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from notebooky.agent import Agent, LLMClient  # noqa: E402

INTRO = (
    "### notebooky agent\n"
    "Ask for an **engine** (*design a 250 kN methalox engine*), a **vehicle** "
    "(*design a launch vehicle*), a **warp bill** (*warp at 0.5c, 100 m radius*), "
    "**propellant comparison**, or **help**.\n\n"
    "Numbers come from the physics modules, not from a language model."
)


def build_app(agent: Agent):
    import gradio as gr

    def respond(message: str, history: list[tuple[str, str]]):
        if not message.strip():
            return "", history, []
        out = agent.chat(message)
        history = history + [(message, out["reply"])]
        files = [f for f in out.get("artifacts", []) if Path(f).exists()]
        return "", history, files

    with gr.Blocks(title="notebooky agent") as demo:
        gr.Markdown(INTRO)
        chatbot = gr.Chatbot(height=520, label="conversation")
        with gr.Row():
            msg = gr.Textbox(placeholder="design a 250 kN methalox engine",
                             label="message", scale=4)
            send = gr.Button("Send", variant="primary", scale=1)
        files = gr.Files(label="generated files (STL / OBJ / PNG)")
        clear = gr.Button("Clear")

        send.click(respond, [msg, chatbot], [msg, chatbot, files])
        msg.submit(respond, [msg, chatbot], [msg, chatbot, files])
        clear.click(lambda: ([], []), None, [chatbot, files])
    return demo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    try:
        import gradio  # noqa: F401
    except ImportError:
        print("gradio is not installed — `pip install gradio`.")
        return 1

    agent = Agent(llm=LLMClient.from_env(), quick=not args.full)
    print("router:", f"LLM {agent.llm.model}" if agent.llm else "offline parser")
    build_app(agent).launch(server_name="0.0.0.0", server_port=args.port,
                            share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
