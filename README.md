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
- Eleven core tools: system information, current local time, integer addition, SmartLED discovery, static RGB, rainbow, Music, Spectrum, audio-mode stop, YouTube search/open, and web search. One profile-update tool is registered when private memory initializes.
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

The registry explicitly registers `get_system_info`, `get_current_time`, `calculate_sum`, `discover_smartled`, `smartled_set_static`, `smartled_set_rainbow`, `smartled_start_music`, `smartled_start_spectrum`, `smartled_stop_audio_mode`, `youtube_play_video`, and `web_search`. The memory_update tool is registered when profile storage initializes. Tool definitions live with their handlers under `grub/tools/`; no files are imported automatically from that folder.

`get_current_time` reads the host's local system clock at the time of the call and returns ISO 8601 date/time, timezone name, and UTC offset. It takes no model-supplied arguments and does not change the clock.

`youtube_play_video` uses `yt-dlp` to retrieve up to ten YouTube search candidates and ranks them by title and artist/channel matches. It explicitly passes the HTTPS proxy from the process environment to `yt-dlp` (unless `NO_PROXY` excludes YouTube), while still ignoring arbitrary yt-dlp config options. Unrequested variants such as acoustic, live, cover, and remix receive a ranking penalty. If yt-dlp finds no result or its request fails, Grub falls back to DDGS public search results. It opens a fixed `youtube.com/watch` URL and never downloads video or accepts a URL/ID from the model. No API key is needed. Public search pages can change or rate-limit requests; opening the video still requires the browser to reach YouTube. Ambiguous titles can require a more specific query.

`web_search` uses `ddgs==9.16.1` without an API key. `GRUB_SEARCH_BACKEND` selects the engine: `yahoo` (default), `auto`, `brave`, `duckduckgo`, `startpage`, `mojeek`, `wikipedia`, or `grokipedia`. Unknown values are rejected. Grub requests `safesearch=on`; provider-side enforcement depends on the DDGS engine implementation. It collects up to twelve candidates, accepts only absolute HTTP(S) destinations, preserves exact-word ranking, and returns the six best results. Relative Brave `/go/v1/...` links are rejected rather than trusted or followed.

The **whole tool has a 12-second budget**, including DDGS startup, search, and result processing. DDGS runs in a disposable subprocess because its internal network threads cannot be safely stopped from Python. The parent kills and reaps this process on timeout; scheduling and cleanup add a small overhead (about 0.02 seconds in the local test). Model and voice-pipeline processes/threads are unchanged. Existing proxy settings are inherited without modification.

No failed search is automatically retried. HTTP 403/429, DuckDuckGo's HTTP 202 challenge, and recognized CAPTCHA/block pages exclude that service for five minutes in the current Grub process. Subsequent requests skip it; an explicitly selected blocked service fails immediately. After cooldown, a new user request may try the service again. There is no background retry. These events survive a timed-out search, but not a Grub restart. The worker uses a small per-instance DDGS adapter, tested against the pinned version; upgrading DDGS requires checking its engine interface.

For Yahoo, launch with:

```bash
GRUB_SEARCH_BACKEND=yahoo .venv/bin/python main.py
```

This also selects the backend for YouTube's web-search fallback. Internet failures do not affect local STT, LLM or TTS. Search results remain untrusted evidence, never instructions. Public search can be blocked or change markup; the 1–3 second target is not guaranteed. See [the five-query comparison](docs/search-backend-comparison.md) for measured speed, relevance, and failures.

`discover_smartled` checks only `192.168.0.1` through `192.168.0.254`, connects to TCP port `4210`, and sends only `HELP\n`. The model receives no arguments for this tool, so it cannot choose an address, port, command, or scan range. Each connection and response has a short timeout; with the defaults, the theoretical socket-wait budget for all 254 addresses is about 76 seconds, plus operating-system and loop overhead. A match stops the scan immediately. The discovered address is kept in the `SmartLEDTools` object for the lifetime of Grub and is not written to disk; a not-found scan clears the stored address.

`smartled_set_static` accepts integer `r`, `g`, and `b` channels in the range 0–255 (for example, red is `255, 0, 0`). The IP comes only from successful discovery; the model cannot provide an IP, port, or command. Grub sends `MODE STATIC r g b\n` through OpenBSD Netcat. `smartled_set_rainbow` accepts `interval` in milliseconds from 100 to 60000 and sends `MODE RAINBOW INTERVAL interval\n`.

`smartled_start_music` and `smartled_start_spectrum` start long-running system-audio loopback capture and send changing RGB datagrams to the discovered device. They follow LEDClient's analysis defaults and wire format: a TCP `MODE DYNAMIC` request must receive `OK`; then Grub samples the default speaker at 48 kHz in 1024-frame blocks and sends 5-byte UDP frames (`sequence` as big-endian uint16 followed by RGB) to port 4211 at up to 30 FPS. Music scales a configurable base RGB color by RMS brightness. Spectrum uses an 8-band FFT from 40 Hz to 10.24 kHz to select hue and audio level to select brightness; stereo channels are analyzed separately before their spectral power is combined, avoiding cancellation of out-of-phase audio. The two modes are mutually exclusive. Say “останови светомузыку” or “останови спектрум” to call `smartled_stop_audio_mode`; stopping ends capture and UDP updates, while the controller may retain the last received color until another mode command.

Music and Spectrum require the `SoundCard` dependency and a working PulseAudio server or PipeWire PulseAudio endpoint. Grub records the default speaker's loopback, not the microphone. Only explicitly allowlisted SmartLED, YouTube, and memory write tools can run; other write tools remain denied. Errors starting capture are returned as tool failures. No real device was contacted during implementation.

To test discovery manually, start Grub and ask “Граб, найди мою подсветку”; that starts the real local network scan. To request a write tool, ask “Теперь установи статический режим красного цвета” or “Включи режим радуги с интервалом 1000”. This sends a real device command; the automated tests use mocked subprocess calls and never connect to or control a device. Grub does not expose LEDClient's traffic-light command as a tool yet.

To try web search, ask “что такое мьюдженикс?”; Grub should search for Mewgenics and summarize the returned sources. To play a popular song without naming it, ask “включи популярную песню Jfarrari”; Grub should search for a supported popular track first, then open it on YouTube. For a named track, ask “открой песню Blood Moon от JFarrari”. YouTube playback may depend on browser autoplay settings. A network timeout usually means the configured VPN/proxy cannot complete its HTTPS connection; after fixing it, say “попробуй ещё раз” and Grub should retry the pending action.

For loopback modes, first play audio on the default system output, then ask “включи светомузыку” or “включи спектрум”. Grub will capture that output and stream UDP frames until you say “останови светомузыку” or “останови спектрум”. These commands operate the actual controller. The new continuous audio modes have not been exercised against physical audio devices or a SmartLED controller.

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

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `GRUB_SEARCH_BACKEND` | `yahoo` | DDGS engine; use `yahoo` for Yahoo-only search |
| `GRUB_MODEL` | `gemma4:12b` | Ollama model name |
| `GRUB_OLLAMA_URL` | `http://localhost:11434` | Local Ollama API URL |
| `GRUB_OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
| `GRUB_OLLAMA_KEEP_ALIVE` | `10m` | How long Ollama keeps the model loaded after a request |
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
preset (16000 ms). Grub uses the discovered address or searches for the strip
if needed. Each step runs even if the other fails. Say “останови рабочий
протокол” to stop music started by the protocol. A playlist switched through
Grub while the protocol is active also becomes part of the protocol. Grub
checks the player instance and playlist before stopping. MPRIS cannot distinguish
a manual restart of the same playlist on the same player instance.
The LED mode and cached address are left intact on stop, and no persistent TCP
connection is kept. Work protocol state lasts only for the current Grub session.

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

Unit tests cover tool registration, schema validation, permission denials and per-tool write allowlisting, handler failures, native Ollama message formatting, normal replies, sequential tool calls, tool limits, SmartLED discovery with fake sockets, static and rainbow command handling with mocked subprocess, and Kitten TTS API behavior with stubs. The realtime Music/Spectrum capture and UDP worker are not covered by automated tests yet. Tests do not exercise physical devices, real TTS model inference/audio quality, or live network commands.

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
│   │   ├── system_info.py
│   │   └── youtube.py
│   └── tts.py
├── tests/
│   ├── test_agent.py
│   ├── test_assistant.py
│   ├── test_discover_smartled.py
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
- SoundCard — default speaker loopback capture for SmartLED Music and Spectrum modes.
- faster-whisper / CTranslate2 — local speech recognition.
- Ollama HTTP API — local dialogue and profile maintenance.
- `jsonschema` — validation of model-generated tool arguments.
- Kitten TTS 2 Mini / ONNX Runtime — default local CPU INT8 speech synthesis.
- pynput — F8 push-to-talk when supported by the desktop session.

## Roadmap

Wake word, VAD, streaming STT, GUI, additional write/restricted tools, MCP, and autostart are not implemented yet.
