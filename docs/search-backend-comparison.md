# DDGS backend comparison

One local run through Grub's public `web_search()` handler, using the existing proxy and DDGS 9.16.1. Five different queries; one measurement per backend per query. Order alternated between Yahoo-first and auto-first. Measurements include a fresh DDGS subprocess, result filtering and ranking. Service cooldowns were shared across this run, as in normal Grub use; blocked services were not retried. These ten measurements are a small sample, not a long-term reliability estimate.

| Query | Yahoo, seconds | Auto, seconds | Outcome / relevance |
|---|---:|---:|---|
| что такое силксонг | 2.140 | 6.826 | Yahoo: relevant Silksong Wikipedia, video, and Steam results. Auto: block/CAPTCHA error. |
| что такое мьюдженикс | 12.016 | 12.015 | Both hit the overall deadline; relevance could not be assessed. |
| Python asyncio documentation | 1.551 | 5.788 | Yahoo: relevant Python asyncio documentation and HOWTO. Auto: error. |
| ONNX Runtime CPUExecutionProvider documentation | 1.802 | 4.251 | Yahoo: execution-provider documentation, but top three results are not specifically the CPU provider reference. Auto: block/CAPTCHA error. |
| столица Новой Зеландии | 2.433 | 4.701 | Yahoo: error. Auto: two top-three snippets name Wellington; the third discusses a historical capital. |

Yahoo returned usable results in **3/5** calls, auto in **1/5**. Median duration of successful calls: Yahoo **1.802 seconds**, auto **4.701 seconds** (only one success). Yahoo meets the 1–3 second target on successful calls here, but **did not demonstrate stable availability**. Yahoo is now the default because it was faster on successful calls. The limited availability observed in this run still applies; select `GRUB_SEARCH_BACKEND=auto` to compare alternatives. Selecting Yahoo does not silently fall back to another engine.

Relevance above is a manual assessment of the first three returned titles, URLs and snippets, not a factual audit of the full destination pages. Relevant examples: [Silksong](https://ru.wikipedia.org/wiki/Hollow_Knight:_Silksong), [Python asyncio](https://docs.python.org/3/library/asyncio.html), [ONNX provider extension documentation](https://onnxruntime.ai/docs/execution-providers/add-execution-provider.html). Yahoo sometimes combines multiple result headings/snippets into one entry in this DDGS version; exact-word ranking cannot repair that upstream extraction issue.

Both timed-out subprocesses were terminated at approximately 12.02 seconds including cleanup. Unit tests additionally use a deliberately sleeping subprocess to verify that the process is killed, not left searching in the background. Raw local observations for this run are in `/tmp/grub_search_comparison.jsonl` (temporary; may disappear on reboot).

Implementation: `grub/tools/web_search.py` owns configuration, deadline, cooldowns, URL checks and ranking. `grub/search_worker.py` runs DDGS and reports block events plus results over JSON lines. No model, audio, or agent-loop code changed. No new dependency was needed beyond the existing pinned DDGS package. The adapter follows the installed library's engine interface; see [DDGS API documentation](https://github.com/deedy5/ddgs#1-text).
