"""Print live fragments and timings from local Gemma 4 12B."""

import argparse
import sys
from contextlib import closing
from time import perf_counter

from grub.llm import OllamaClient, OllamaError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prompt", nargs="?",
        default="Объясни простыми словами, почему на небе появляется радуга. Дай три коротких предложения.",
    )
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()

    first_text = None
    fragments = 0
    started = perf_counter()
    try:
        with closing(OllamaClient(model="gemma4:12b", base_url=args.url)) as client:
            with closing(client.chat_messages_stream([{"role": "user", "content": args.prompt}])) as stream:
                for packet in stream:
                    received = perf_counter()
                    message = packet.get("message")
                    content = message.get("content") if isinstance(message, dict) else None
                    if isinstance(content, str) and content:
                        if first_text is None:
                            first_text = received - started
                        fragments += 1
                        print(content, end="", flush=True)
                    if packet.get("done") is True:
                        elapsed = received - started
    except (OllamaError, ValueError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    print(flush=True)
    if first_text is None:
        print(f"[TIMING] No text received. Total: {elapsed:.3f} s", flush=True)
        return 1
    print(f"[TIMING] First text: {first_text:.3f} s | Total: {elapsed:.3f} s | Fragments: {fragments}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
