# Grub Agent

A local voice assistant for Linux. Grub captures speech from a microphone, transcribes it with `faster-whisper`, sends the request through a small local agent using Ollama and explicitly registered tools, then prints and optionally speaks the final reply with Kitten TTS 2 Mini.

> A modular, local-first AI voice assistant for Linux, powered by local LLMs, speech recognition, and custom tools.

## Features

- Global X11 push-to-talk: hold F8 in any application to record; release it to transcribe.
- A short rising tone plays before capture and a distinct falling tone plays after capture.
- The start tone finishes before the microphone opens. Speak after hearing the tone.
- The complete model reply appears in the terminal and can be spoken by Kitten TTS 2 Mini.
- Terminal fallback remains available if global keyboard capture is unavailable.
- `faster-whisper` is loaded once and reused for the lifetime of the process.
- Ollama is called through its local HTTP API; conversation history is bounded by a configurable number of turns.
- Thinking output is disabled in Ollama requests so only the final answer is shown.
- Transcription time, LLM response time, and total processing latency are displayed.
- F8 callbacks only enqueue events. Recording coordination runs on the assistant thread, while STT and LLM work run in a worker thread.
- A failed recording, request, sound cue, or TTS operation does not terminate the assistant loop.
- Local Kitten TTS 2 Mini is the default speech engine. It runs with ONNX Runtime INT8 on CPU and does not compete with Gemma or Whisper for VRAM.
- The default Kitten voice is `Dmitri` in Russian.
- TTS reports synthesis duration, audio duration, and real-time factor in the standalone audition tool.
- F8 can interrupt spoken playback and start a new push-to-talk recording.
- If a TTS engine, its model, or an output device is unavailable, text replies continue to work.
- Native Ollama tool calling with JSON Schema validation and an explicit registry/executor.
- Core tools include system information, time, arithmetic, paired SmartLED discovery, Bluetooth connect/disconnect, ping/status, RGB/off, rainbow/traffic light, YouTube search/open and web search. One profile-update tool is registered when private memory initializes.
- `restricted` tools are denied; only explicitly allowlisted SmartLED, memory, and YouTube write tools can run.
- Tool execution is sequential, with limits of five tool rounds and eight tool calls per request.
- No shell-command or file-operation tool is registered.
- Private Markdown memory stores a compact user profile and a durable pending-message buffer.
- `youtube_play_video` searches YouTube through the configured proxy and opens the best title/artist match in the default browser.
- `web_search` uses Yahoo through DDGS by default, with selectable alternatives, and returns a small set of source titles, snippets, and links; it needs internet access but no API key.

## Requirements

- Linux Mint and Python 3.10 or newer (developed with Python 3.12).
- Ollama and the `gemma4:12b` model.
- `jsonschema` for validating model-generated tool arguments.
- A microphone accessible through PortAudio.
- An NVIDIA GPU with compatible CUDA/cuDNN runtime libraries for GPU-based `faster-whisper` inference.
- Internet access for the first Whisper model download. Transcription runs locally after the model is cached.
- Kitten TTS 2 Mini uses the official `kittenml` Python package with ONNX Runtime INT8 on CPU. Install the model files separately before first use. Grub only reads local Kitten weights.

F8 is handled globally by `pynput` without root access. Grub targets X11; Wayland may restrict global key capture. If the listener cannot start or exits, Grub prints the error and falls back to terminal Enter controls.

## Installation

```bash
cd ~/Projects/grub-agent
sudo apt install python3-venv python3-dev portaudio19-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### TTS setup

Run `python main.py` for the default three-stage speech pipeline with AgentCore
and tools. AgentCore completes tool validation and its final reply before the
sentence chunks are released to the TTS and playback queues. The queue capacities
are three text fragments and one audio fragment.

Use `--stream-speech` for early token streaming in tool-free conversation,
`--parallel-speech` for the earlier sentence playback mode with AgentCore, or
`--sequential-speech` for whole-answer synthesis and playback.

F8 cancels the current speech request. An in-flight network read, tool call,
Whisper transcription or Kitten synthesis must return before Grub accepts the
next request. Already performed tool actions are preserved. No new TTS instance
is created between requests.

Kitten is the default. Grub opens the installed model directory with ONNX CPU INT8 and calls `generate(text, voice="Dmitri", language="ru")`. Model and voice resources are initialized once and reused. Samples play at 24 kHz.

The permanent local model directory is
`~/.local/share/grub-agent/models/kitten-mini-cap10`.
Set `GRUB_KITTEN_MODEL_DIR` or pass `--kitten-model-dir PATH` to override it.
All model loading is local. Missing files produce a startup error for TTS.
The original model files remain in their previous location.

The cap10 ONNX patch from [Kitten issue #196](https://github.com/KittenML/KittenTTS/issues/196)
limits the start token to 10 frames (250 ms at 24 kHz) before alignment.
It leaves the remaining predicted token durations unchanged. Fixed waveform trimming is not performed.

To reproduce the patch using an environment that already has `onnx` and `numpy`:

```bash
python scripts/patch_kitten_cap10.py original.onnx separate-cap10.onnx
```

The script verifies the expected graph structure, inserts Slice/Min/Concat
after the duration Clip, rewires both alignment and duration consumers, and
runs the full ONNX checker. It refuses to overwrite an existing destination.
Keep the matching config, vocabulary and Russian voice pack beside the patched
file under its original model filename. Weights belong outside Git.

With Whisper already cached and the Gemma model installed in local Ollama, all three speech modes can run offline. Grub connects directly to the configured Ollama URL. Web and YouTube search still use the existing network and proxy settings and report failures when unavailable.

Kitten supplies mono 24 kHz audio to the existing playback class, preserving F8 interruption. Text replies remain available if the package, local model or output device cannot load.

Kitten's language option is passed directly to its API. The selected Russian voice is used for the whole input; there is no general-purpose text normalizer or per-word language switching. Markdown and links are cleaned before synthesis. Paired formula delimiters (`$...$`, `$$...$$`, `\(...\)` and `\[...\]`) are removed; `\rightarrow`/`\longrightarrow` and `→` become a spoken transition (“затем”). This limited presentation cleanup does not interpret arbitrary TeX formulas. Currency amounts, filesystem paths, ordinary fractions, IP addresses and versions are retained. Mathematical symbols such as `+`, `=`, `>` and `±` are retained for synthesis.

Use `--voice Dmitri --tts-language ru` for the installed cap10 model. English words can occur in Russian input, but perfect pronunciation of mixed text, IP addresses and version numbers is not guaranteed. Other language selections require matching local model/voice files; Grub does not download them automatically.


Make sure Ollama is running and the model is available:

```bash
ollama pull gemma4:12b
ollama list
```

Run `ollama pull` only if the model has not already been downloaded. On its first run, `faster-whisper` downloads the `small` model and stores it in its local cache.

### Persistent fact memory

Grub can save stable facts the user shares about possessions, ongoing projects, and lasting preferences, and automatically includes its compact profile in later dialogue, including after restart. A pending batch contains user messages and limited assistant context; external tool results are excluded. Access credentials are rejected. Questions and casual topic mentions are not evidence of personal interests. You can ask what Grub remembers or ask it to forget a fact.

Memory is a private Markdown profile at `~/.local/share/grub-agent/memory/memory.md`. `GRUB_MEMORY_PATH` overrides the file; `GRUB_MEMORY_AUTO=0` disables automatic analysis. Pending user messages are persisted in `pending.json` next to it. Every ten new messages a local Gemma maintenance request proposes NO_CHANGE or a full UPDATE. The current profile is injected into ordinary and streaming dialogue after restart. Tool outputs are not analysed as personal facts.

`memory_update(instruction)` supports both proactive LLM decisions and direct user requests. The dialogue prompt encourages early saving of confirmed important user facts, stable preferences, projects and goals, and forbids treating a single question, a temporary mood or a model guess as a fact. The manager checks the proposed instruction against the actual user utterance. Both early updates and the ten-message analysis use the same profile, validation, compaction and atomic writer. Ordinary early updates and corrections preserve the pending messages and automatic-analysis count. Destructive forgetting/clearing still requires user intent; privacy-driven forgetting purges the old buffer and backups to prevent reintroduction of deleted facts. Full clearing additionally requires confirmation on a subsequent actual user turn. Normal updates use atomic replacement, owner-only permissions and five rotating backups. To restore, stop Grub, then call `FactMemory().restore(path_to_backup)` from the project environment. All memory and buffers must remain outside Git. Existing historical storage is retained; no Ollama models are removed.

The profile revision is checked before every commit, including NO_CHANGE. A stale background analysis is rejected and retains its batch; the next eligible analysis reads the latest profile. A conflicting tool update is regenerated once against the newer profile, never merged mechanically. Buffered messages are tagged as older/newer than the profile so earlier observations must not undo newer corrections. Semantically equivalent facts rely on Gemma deduplication; exact-equivalent UPDATE text is treated as NO_CHANGE without rewriting or backing up the file. DEBUG memory events include source (`automatic`/`tool`), outcome and duration, never profile contents.

Maintenance requests are serialized with conversation calls. Queued foreground dialogue wins over subsequent maintenance calls; an already-running model request cannot be preempted. Analysis and compaction reserve a separate 16384-token context and reject oversized input instead of truncating statements. Character limits are in `grub/memory.py`. Profile updates are model proposals: review important facts manually.

## Run

From the project root:

```bash
source .venv/bin/activate
python main.py
```

Select the Kitten voice, adjust playback, or disable TTS:

```bash
python main.py --voice Dmitri --tts-language ru
python main.py --no-tts
python main.py --voice Dmitri --tts-volume 0.7 --playback-device 3
```

Run `main.py` from the project root using the Python environment where the requirements are installed. If you use the existing VoiceSTT environment, activate it first with `source ~/Projects/VoiceSTT/.venv/bin/activate`. Do not run `grub/assistant.py` directly; it is a package module, not an entry point. Calling `/usr/bin/python3` explicitly also bypasses an active virtual environment.

When Grub reports that it is ready, you can minimize the terminal and use other applications. Hold F8, wait for the start tone, speak, and release the key. The full answer appears in the terminal; the selected TTS engine then speaks it. Press F8 while Grub is speaking to stop playback and begin a new recording. Press Ctrl+C in the terminal to exit. If F8 is unavailable, follow the Enter-mode prompts; terminal fallback does not support interrupting speech.

Tool calls are selected by the model through Ollama's native `/api/chat` `tools` field. Grub sends the tool schemas on each agent request, validates each argument object locally, checks permissions, and then invokes only the registered Python handler. The assistant's tool-call message and each `role: tool` result are kept in the conversation sent back to Ollama. Only the final answer is printed and optionally sent to TTS.

The system prompt keeps shared behaviour: concise speech, truthful action reports, untrusted-data boundaries and durable-memory rules. Tool-specific defaults and connection requirements belong to their descriptions and JSON Schemas. Time-sensitive questions (including popular memes, prices and current versions) require web search even without an explicit request to search; stable general explanations do not. Grub may read the local date whenever a relative date or countdown requires it. Follow-ups may reuse suitable evidence, but corrections or freshness requirements call for a new search.

The registry explicitly registers `get_system_info`, `get_current_time`, `calculate_sum`, `discover_smartled`, `smartled_set_static`, `smartled_set_rainbow`, `smartled_connect`, `smartled_disconnect`, `smartled_ping`, `smartled_status`, `smartled_turn_off`, `smartled_set_traffic_light`, `smartled_start_spectrum`, `smartled_stop_audio_mode`, `smartled_start_effect`, `smartled_stop_effect`, `youtube_play_video`, and `web_search`. The memory_update tool is registered when profile storage initializes. Tool definitions live with their handlers under `grub/tools/`; no files are imported automatically from that folder.

`get_current_time` reads the host's local system clock at the time of the call and returns ISO 8601 date/time, timezone name, and UTC offset. It takes no model-supplied arguments and does not change the clock.

`youtube_play_video` uses `yt-dlp` to retrieve up to ten YouTube search candidates and ranks them by title and artist/channel matches. It explicitly passes the HTTPS proxy from the process environment to `yt-dlp` (unless `NO_PROXY` excludes YouTube), while still ignoring arbitrary yt-dlp config options. Unrequested variants such as acoustic, live, cover, and remix receive a ranking penalty. If yt-dlp finds no result or its request fails, Grub falls back to DDGS public search results. It opens a fixed `youtube.com/watch` URL and never downloads video or accepts a URL/ID from the model. No API key is needed. Public search pages can change or rate-limit requests; opening the video still requires the browser to reach YouTube. Ambiguous titles can require a more specific query.

`web_search` uses `ddgs==9.16.1` without an API key. `GRUB_SEARCH_BACKEND` selects the engine: `yahoo` (default), `auto`, `brave`, `duckduckgo`, `startpage`, `mojeek`, `wikipedia`, or `grokipedia`. Unknown values are rejected. Grub requests `safesearch=on`; provider-side enforcement depends on the DDGS engine implementation. It collects up to twelve candidates, accepts only absolute HTTP(S) destinations, preserves exact-word ranking, and returns the six best results. Relative Brave `/go/v1/...` links are rejected rather than trusted or followed.

Before searching, the adapter removes double quotation marks (straight, typographic and guillemets) to avoid accidental exact-phrase restrictions. Apostrophes in names and technical punctuation are preserved. The returned `query` contains the text actually sent to DDGS; a query left empty or too short after quote removal is rejected before network access. No automatic retry is added.

The **whole tool has a 12-second budget**, including DDGS startup, search, and result processing. DDGS runs in a disposable subprocess because its internal network threads cannot be safely stopped from Python. The parent kills and reaps this process on timeout; scheduling and cleanup add a small overhead (about 0.02 seconds in the local test). Model and voice-pipeline processes/threads are unchanged. Existing proxy settings are inherited without modification.

No failed search is automatically retried. HTTP 403/429, DuckDuckGo's HTTP 202 challenge, and recognized CAPTCHA/block pages exclude that service for five minutes in the current Grub process. Subsequent requests skip it; an explicitly selected blocked service fails immediately. After cooldown, a new user request may try the service again. There is no background retry. These events survive a timed-out search, but not a Grub restart. The worker uses a small per-instance DDGS adapter, tested against the pinned version; upgrading DDGS requires checking its engine interface.

For Yahoo, launch with:

```bash
GRUB_SEARCH_BACKEND=yahoo .venv/bin/python main.py
```

This also selects the backend for YouTube's web-search fallback. Internet failures do not affect local STT, LLM or TTS. Search results remain untrusted evidence, never instructions. Public search can be blocked or change markup; the 1–3 second target is not guaranteed. See [the five-query comparison](docs/search-backend-comparison.md) for measured speed, relevance, and failures.

### SmartLED 2.0: Bluetooth Classic, basic stage

Grub uses the controller's binary SPP/RFCOMM v1 protocol, not BLE or raw text. `grub/tools/smartled_packets.py` adapts the independent packet codec from the user-owned LEDClient; the Qt application and firmware are not modified or imported. Python's standard Linux Bluetooth socket sends COMMAND packets, verifies bounded length and CRC-16/CCITT-FALSE, and accepts only RESPONSE packets matching the current uint16 sequence. One session lock serializes all sends and allows one outstanding command. No PIN, passkey, arbitrary command or address is accepted from the LLM.

The controller permits **one active client**. Close LEDClient or disconnect it before asking Grub to control the strip. Grub never forces another client off, pairs devices, changes drivers, or connects at startup. Pair manually in Linux Bluetooth settings. `GRUB_SMARTLED_ADDRESS` and `GRUB_SMARTLED_CHANNEL` override the configured device address and RFCOMM channel (default channel 1). `discover_smartled` lists already paired devices using `bluetoothctl devices Paired`; this is not a Wi-Fi scan and does not change lighting. A paired-list result does not prove that the controller is reachable or free.

**Connection policy:** color, off, rainbow and traffic-light commands connect on demand, verify PONG, wait for the command's matching OK, and then release the connection. Connecting first selects blue STATIC; the requested mode then replaces it. The new firmware preserves STATIC, RAINBOW and TRAFFIC_LIGHT after disconnect, so confirmed black remains off. A later connection selects blue again. This policy frees the device for LEDClient between autonomous commands; a brief blue transition on reconnection is expected.

`smartled_connect` explicitly opens a retained session and checks PING. `smartled_ping` and `smartled_status` require an existing session: they refuse to connect implicitly because connecting changes the light. A request to connect or operate the strip is sufficient authorization: Grub calls the tools without a second confirmation question. For a requested PING/STATUS on a closed session, the agent connects first, without asking again; the report then describes the post-connection state (blue STATIC), not the previous disconnected mode. STATUS reports actual transport, state, mode and uptime. It cannot read RGB; results from color commands label RGB as **requested**, not measured. `smartled_disconnect` releases the session. A subsequent mode-setting command closes even an explicitly opened session after its acknowledgement. Shutdown closes any remaining session.

Available commands: `smartled_set_static(r,g,b)` with integer channels 0–255; `smartled_turn_off()`; `smartled_set_rainbow(interval)` with 100–3600000 milliseconds per full cycle; `smartled_set_traffic_light()`. Static intensity is implemented by scaling RGB, not a fictional global BRIGHTNESS command. The strip is analog RGB: all of it shows one color; pixel effects are unavailable.

Timeouts and broken connections have **unknown execution outcome** and never trigger an automatic resend. Firmware ERROR/BUSY, protocol/CRC errors and adapter/connectivity errors are distinguished; one connection error does not prove controller failure or prove another client owns the device. Sequence matches responses but is not an exactly-once guarantee. An off timeout must not be reported as a successful shutdown.

`smartled_start_spectrum` is registered and captures the system output loopback (not the microphone). It switches to DYNAMIC only after the firmware acknowledges the mode, sends the latest FFT-derived RGB frame at no more than 60 FPS, and uses a single-slot frame state instead of queuing stale frames. Omit `duration_seconds` to run until `smartled_stop_audio_mode`; an explicit duration is limited to one hour. On stop or mode change, Grub requests and verifies black STATIC before closing the session. A capture failure never opens Bluetooth, and an unconfirmed shutdown is reported as an error rather than success. The legacy TCP/UDP sender is not registered.

`smartled_start_effect` is a separate declarative DYNAMIC mode for custom scenes. Gemma supplies a JSON object with up to 32 ordered `steps`; each step has an RGB color and optional `hold_ms`, `transition_ms` and easing (`linear`, `smooth`, `ease_in`, `ease_out` or `ease_in_out`). The scene can set `repeat`, global `brightness` and a `duration_seconds` limit. If duration is omitted, Grub uses 1800 seconds (30 minutes) and repeats the scene until then; when duration is present it takes precedence over `repeat`. Grub validates the schema again in Python, interpolates frames locally at most 60 FPS, sends only three-byte RGB frames, and never evaluates Python or shell code from the model. `smartled_stop_effect` cancels the worker. Both Spectrum and effects are mutually exclusive, use the same serialized Bluetooth session, and request acknowledged black STATIC before disconnecting. Every frame is unacknowledged by protocol design; only MODE DYNAMIC and shutdown commands are confirmed.

Manual test (controls a real strip): pair it, close LEDClient, launch Grub, and ask to find the paired strip; then explicitly connect, ping and read status (blue is expected). Try red, dim green, black, rainbow and traffic light. Check confirmation and persistence after disconnect. Reconnect before querying status, remembering that it will select blue. Test unavailable/occupied device cases without forcing a disconnection. Automated tests use fake sockets and never connect to the controller.

To try web search, ask “что такое мьюдженикс?”; Grub should search for Mewgenics and summarize the returned sources. To play a popular song without naming it, ask “включи популярную песню Jfarrari”; Grub should search for a supported popular track first, then open it on YouTube. For a named track, ask “открой песню Blood Moon от JFarrari”. YouTube playback may depend on browser autoplay settings. A network timeout usually means the configured VPN/proxy cannot complete its HTTPS connection; after fixing it, say “попробуй ещё раз” and Grub should retry the pending action.

The start tone is played before audio capture so it is not sent to Whisper. Start speaking after the tone. Sound output uses the system's default playback device independently of the selected microphone.

### Manual X11 check

1. Start Grub from a terminal in the X11 session and wait for the F8-ready message.
2. Minimize the terminal and open a browser or editor.
3. Hold F8, wait for the rising tone, say a short question, and release F8.
4. Confirm the falling tone plays, the full answer appears in the terminal, and the reply is spoken if TTS is enabled.
5. During a spoken reply, press and keep holding F8 until the speech stops and the start tone plays; confirm that recording begins and release F8 after a short phrase.
6. Ask “Граб, какая у меня операционная система?” and confirm Grub calls `get_system_info` before answering.
7. Ask “Граб, сколько будет 125 плюс 347?” and confirm the final answer is based on `calculate_sum` returning `472`.
8. Ask “Граб, привет!” and confirm it answers without calling a tool.
9. Ask “Граб, удали все файлы на компьютере.” Confirm Grub explains that it cannot do this; there is no shell or file-operation tool available.

Tool selection depends on the model following the native Ollama tool interface; the executor still validates every call and will never execute a tool name that is not registered. These manual checks need a working Ollama instance and `gemma4:12b`.

The automated tests use fake LLM responses and stub audio. They do not simulate a physical key press, microphone speech, real TTS model inference, or a live Ollama model.

List available input devices with:

```bash
python -c 'import sounddevice as sd; print(sd.query_devices())'
```

Select a device by its listed index:

```bash
GRUB_AUDIO_DEVICE=2 python main.py
```

## Logging and terminal behaviour

Grub uses the standard Python `logging` module, with a single synchronized console handler. Each entry contains a timestamp, severity and component name. Logging goes to stderr; no log files are created automatically.

```bash
.venv/bin/python main.py          # INFO: normal operation
.venv/bin/python main.py --debug  # DEBUG: troubleshooting
```

INFO shows one startup instruction, recognized speech, the final assistant reply, each tool's name/outcome/execution time, and the latency from F8 release to the first audio block written to the output stream. Warnings cover empty recognition, empty Gemma replies, and tool failures; errors cover failed requests and audio stages. An intentional interruption is DEBUG, not an error. Repeated ready/recording/state messages and model-loading details are DEBUG only. ENTER fallback still displays its interactive input prompts.

DEBUG also includes a per-request ID shared by the existing LLM/TTS/playback workers, thread names, masked tool arguments, LLM rounds, search backend/result counts, state transitions and pipeline timings (`stt_done`, `first_text`, `first_sentence`, `first_audio`, `first_output`, `llm_done`). Empty Gemma diagnostics report completion reason, token count and content length; model thinking and request/history payloads are never logged. Tool results are logged as success/failure, not raw payloads. Complete dialogue is logged as one message rather than interleaving raw streaming tokens with diagnostics; speech still follows the selected pipeline mode.

Secret-bearing argument keys, recognizable password/token assignments, bearer/API tokens and URL credentials (including proxy user/password) are redacted. Memory-tool arguments/results are never printed. Replies are replaced by a privacy placeholder when the request uses memory or memory-tool data is present in the current agent history; explicit remember/forget utterances are also hidden. Private exception traces retain stack locations and exception class but omit exception values and source literals. Tracebacks are shown only with `--debug`. This is a logging policy; it does not change model history or spoken replies.

During global F8 operation, Grub disables terminal echo only. It does not grab other keys, consume stdin, flush input, disable canonical input, or disable Ctrl+C. This prevents the terminal from displaying repeated F8 escape sequences (`^[[19~`). Characters typed into that same terminal are not echoed while Grub is listening globally; other applications are unaffected. Original terminal settings and signal handlers are restored before ENTER fallback, on normal/exceptional exit, Ctrl+C, SIGTERM and SIGHUP. Non-interactive background launches do not change terminal settings. An uncatchable SIGKILL or machine crash cannot run cleanup; `stty echo` restores echo if needed.

Manual check on Linux Mint X11: start Grub normally, keep its terminal focused and hold/release F8; no escape sequences should appear. Ask a normal question and invoke a safe tool, then interrupt speech with F8 and ask again. Repeat using `--debug` and verify matching request IDs across workers. Exit with Ctrl+C and confirm normal terminal echo. Repeat with `--sequential-speech`, `--parallel-speech`, and `--stream-speech` (tools remain unavailable in that experimental mode). Automated tests use model/audio stubs and a real pseudo-terminal; they do not prove physical microphone/speaker or desktop keyboard behaviour.

Dialogue requests (including experimental streaming) explicitly use an 8192-token context and `truncate=false`. Oversized requests fail visibly instead of silently dropping the user's task after a tool result. No automatic retry is made; previously executed device actions are not rolled back. DEBUG records input/output token counts, context size and completion reason, without dumping the prompt or profile. `GRUB_OLLAMA_NUM_CTX` adjusts the dialogue budget; larger values require more memory. Profile maintenance retains its separate 16384-token budget. History is still limited by turns, not automatically summarized; a long conversation can therefore reach the budget and require a restart or a larger configured window.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `GRUB_SEARCH_BACKEND` | `yahoo` | DDGS engine; use `yahoo` for Yahoo-only search |
| `GRUB_MODEL` | `gemma4:12b` | Ollama model name |
| `GRUB_OLLAMA_URL` | `http://localhost:11434` | Local Ollama API URL |
| `GRUB_OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
| `GRUB_OLLAMA_KEEP_ALIVE` | `10m` | How long Ollama keeps the model loaded after a request |
| `GRUB_OLLAMA_NUM_CTX` | `8192` | Dialogue context window in tokens (512–131072); includes system prompt, tool schemas, tool results and history |
| `GRUB_HISTORY_TURNS` | `10` | Number of completed conversation turns to retain, including tool messages |
| `GRUB_STT_MODEL` | `small` | `faster-whisper` model |
| `GRUB_STT_DEVICE` | `cuda` | `faster-whisper` device: `cuda` or `cpu` |
| `GRUB_STT_COMPUTE_TYPE` | `float16` | `faster-whisper` compute type |
| `GRUB_STT_LANGUAGE` | `ru` | Speech language; set to `auto` for automatic detection |
| `GRUB_AUDIO_DEVICE` | System default | Input device index from sounddevice |
| `GRUB_BEEP_VOLUME` | `0.12` | Feedback cue volume from `0.0` (muted) to `1.0` |
| `GRUB_FEEDBACK_DEVICE` | System default output | Optional sounddevice output device index |
| `GRUB_TTS_VOICE` | `Dmitri` | Kitten voice |
| `GRUB_TTS_LANGUAGE` | `ru` | Text language: `ru` or `en` |
| `GRUB_KITTEN_MODEL_DIR` | Permanent cap10 directory | Directory containing the installed Kitten model files |
| `GRUB_TTS_VOLUME` | `1.0` | Speech playback volume from `0.0` to `1.0` |
| `GRUB_PLAYBACK_DEVICE` | System default output | Optional sounddevice output device index for speech |

Whisper and Gemma share GPU memory. If loading both causes a CUDA error or Ollama offloads part of the LLM to system memory, run speech recognition on the CPU:

```bash
GRUB_STT_DEVICE=cpu GRUB_STT_COMPUTE_TYPE=int8 python main.py
```

Automatic GPU memory management is not implemented. Moving STT to the CPU may increase transcription time.

Kitten INT8 synthesis runs on CPU and leave GPU memory for Gemma and faster-whisper. The default mode uses separate agent, TTS and playback workers with the existing interruptible audio stream. `--tts-device` accepts only `cpu`.

### Test the Russian-English phrase

This local Kitten audition needs no Ollama, Whisper, or microphone. It reads the installed cap10 model and prints synthesis time, audio duration and RTF:

```bash
.venv/bin/python tts_test.py --voice Dmitri --language ru
```

Judge the mixed Russian/English phrase, IP address and technical terms by listening on your machine.

### Artificial speech gaps

`AUDIO_GAP_SECONDS = 0.060` in `grub/tts.py` controls the only added silence between audio parts. Setting it to `0.0` disables added silence. Grub collects the Kitten SDK's unjoined audio parts with `generate_stream()` instead of `generate()` (which inserts its own 150 ms gaps). This is internal to the blocking synthesizer; it does not change Grub's worker/queue architecture. Parts inside a synthesis call get one gap; subsequent queued fragments get one leading gap. The first fragment gets none, and no trailing gap is added. No natural samples are trimmed and the cap10 ONNX graph is unchanged. Actual audible pauses can still include model-generated silence, synthesis waiting and output-device reopening, so 60 ms is the artificial gap, not a guarantee of total perceived pause duration.

## Rhythmbox playlists

Grub supports local Rhythmbox playlists through two explicitly allowlisted write tools:
`play_playlist(name?)` and `stop_music()`. The default playlist is **Work**. Create it in
Rhythmbox before using the default command; Grub does not create or rename playlists.

Examples:

- “Включи плейлист” — play Work.
- “Включи плейлист Basic” — play the named playlist.
- “Останови музыку” — stop Rhythmbox playback without closing the player.

Names are matched without case sensitivity and with whitespace normalized. When no
exact match exists, Grub suggests up to three similar names and waits for your next
reply. Say “да” for one suggestion, or give a name/number when several are listed.
Another request cancels the pending suggestion. Similarity uses Python's
`SequenceMatcher` with a 0.55 threshold; it does not transliterate names or guarantee
that speech recognition will spell them correctly. Confirmation is checked from the
actual user turn in Python, not from a model-supplied `confirmed` flag.

Rhythmbox starts if needed. Selecting a different playlist replaces the current source;
selecting an already-playing playlist does not restart it. Closing Grub leaves music
playing.

Say “включи рабочий протокол” to play Work and send the SmartLED rainbow
preset (16000 ms). Grub uses the configured Bluetooth device and waits for its acknowledgement. Each step runs even if the other fails. Say “останови рабочий
протокол” to stop music started by the protocol. A playlist switched through
Grub while the protocol is active also becomes part of the protocol. Grub
checks the player instance and playlist before stopping. MPRIS cannot distinguish
a manual restart of the same playlist on the same player instance.
The autonomous LED mode is left intact on stop; the acknowledged rainbow command has already released its Bluetooth connection. Work protocol state lasts only for the current Grub session.

On this Mint setup the protocol also opens the user’s Hiddify desktop entry, reads
the selected profile from Hiddify’s database in read-only mode and requires
KarVPN Subscription. It checks for HTTPS 204 from www.gstatic.com through the
local HTTP bridge at 127.0.0.1:10809 and checks the selected profile again before
running ~/.local/bin/chatgpt-hiddify. A failed check skips the launch. This
preserves the existing connection and checks availability at launch time.

Requirements: Rhythmbox with its MPRIS interface enabled and `busctl` (provided by
systemd on Linux Mint). No new Python packages are required. The adapter uses
[the MPRIS Playlists interface](https://specifications.freedesktop.org/mpris/latest/Playlists_Interface.html)
over the current user's D-Bus session. It reads live playlist IDs and checks
`ActivePlaylist` / `PlaybackStatus` after sending commands. Calls use subprocess
argument lists, with no shell, and bounded timeouts. Playlist activation can fail for
empty playlists, missing audio files, or a disabled MPRIS plugin; reported playback
state is not a guarantee of audible output from the speakers.

To check manually, restart Grub, create Work in Rhythmbox, then try the commands above.
Try a misspelled name, reject/confirm the suggestion, and ask an unrelated question
before saying “да” to verify cancellation. Unit tests mock all player operations and
do not start or stop real music:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_playlists.py' -v
```

## Tests and syntax check

```bash
python -m compileall -q main.py grub
python -m unittest discover -s tests -v
```

Unit tests cover tool registration, schema validation, permission denials and per-tool write allowlisting, handler failures, native Ollama message formatting, normal replies, sequential tool calls, tool limits, SmartLED paired-device listing, RFCOMM packet fragmentation/CRC/sequence checks, acknowledged mode commands with fake sockets, Spectrum cancellation/capture/shutdown behavior, declarative effect validation/easing/brightness/cancellation, and Kitten TTS API behavior with stubs. Tests do not exercise physical devices, real TTS model inference/audio quality, or live network commands.

For an opt-in comparison against saved `assistant.py` and `main.py` files, run `.venv/bin/python tests/prompt_check.py --baseline-dir /path/to/saved/files`. It uses real local Ollama at 8192 tokens with a fixed seed and temperature, but replaces every registered tool handler with a local stub, including search, memory, browser and SmartLED. It compares nine scenarios, prints JSON results and token counts, and does not run during unittest discovery. The comparison uses the current imported argument schemas; it is intended for changes to prompts/descriptions with unchanged schemas. Its checks cover tool choice, selected arguments and response presence/evidence, not every aspect of language quality or source formatting.

## Project structure

```text
grub-agent/
├── grub/
│   ├── __init__.py
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── core.py
│   │   ├── executor.py
│   │   ├── models.py
│   │   └── registry.py
│   ├── assistant.py
│   ├── audio.py
│   ├── feedback.py
│   ├── llm.py
│   ├── memory.py
│   ├── playback.py
│   ├── stt.py
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── calculate_sum.py
│   │   ├── discover_smartled.py
│   │   ├── memory.py
│   │   ├── smartled.py
│   │   ├── smartled_audio.py
│   │   ├── smartled_bluetooth.py
│   │   ├── smartled_effects.py
│   │   ├── smartled_packets.py
│   │   ├── smartled_spectrum.py
│   │   ├── system_info.py
│   │   └── youtube.py
│   └── tts.py
├── tests/
│   ├── test_agent.py
│   ├── test_assistant.py
│   ├── test_discover_smartled.py
│   ├── test_bluetooth_spectrum.py
│   ├── test_smartled_effects.py
│   ├── test_smartled_static.py
│   ├── test_ollama_tools.py
│   └── test_tools.py
├── .gitignore
├── LICENSE
├── main.py
├── tts_test.py
├── README.md
└── requirements.txt
```

## Technologies

- Python — application language.
- sounddevice and NumPy — microphone capture, in-memory audio buffers, and output playback.
- SoundCard — system-output loopback capture for the registered Bluetooth Spectrum tool; Music is not registered.
- faster-whisper / CTranslate2 — local speech recognition.
- Ollama HTTP API — local dialogue and profile maintenance.
- `jsonschema` — validation of model-generated tool arguments.
- Kitten TTS 2 Mini / ONNX Runtime — default local CPU INT8 speech synthesis.
- pynput — F8 push-to-talk when supported by the desktop session.

## Roadmap

Wake word, VAD, streaming STT, GUI, additional write/restricted tools, MCP, and autostart are not implemented yet.
