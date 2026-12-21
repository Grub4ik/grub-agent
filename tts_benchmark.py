#!/usr/bin/env python3
"""Compare local TTS engines in separate CPU-only processes on Linux.

Use a dedicated venv with kittenml 0.9.9, supertonic 1.3.1 and CPU
onnxruntime. Pass --kitten-model-dir to benchmark a cached checkpoint.
results.json retains each measured run and per-phrase medians. The WAV for
each phrase comes from its first measured run at the engine's native rate.
"""

import argparse
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time
import wave
from importlib.metadata import version
from pathlib import Path

PHRASES = {
    "russian": "Сегодня на улице тихо. Я открыл окно, поставил чайник и сел читать книгу.",
    "numbers": "Встреча в 17:45. Температура минус 12,5 градуса. Заказ номер 4210 стоит 1 250 рублей.",
    "technical": "Проверь IP-адрес 192.168.0.42, порт 4210, CUDA, RTX 3060 и версию Python 3.12.",
    "mixed": "Я нашёл SmartLED в Local Network. IP-адрес 192.168.0.42, порт 4210. Используется Python 3.12.",
}
CONFIGS = {
    "supertonic-na-8": ("na", 8),
    "supertonic-ru-8": ("ru", 8),
    "supertonic-na-4": ("na", 4),
    "supertonic-ru-4": ("ru", 4),
    "kitten-mini-int8": None,
}
KITTEN_ID = "KittenML/kitten-tts-2-mini"


def rss_mib():
    with open("/proc/self/status", encoding="utf-8") as status:
        return next(int(line.split()[1]) / 1024 for line in status if line.startswith("VmRSS:"))


def load_engine(config, model_dir, kitten_dir):
    if CONFIGS[config] is None:
        from kittenml import KittenTTS

        started = time.perf_counter()
        engine = KittenTTS(str(kitten_dir) if kitten_dir else KITTEN_ID,
                           backend="onnx", weights="int8", device="cpu")
        # Mini loads its session, phonemizer and voice lazily. Count those
        # initializations as load time; keep the actual warm-up separate.
        session = engine._session("ru")
        _, voice_key = engine.resolve_voice("Vincent", "ru")
        engine._pack("ru", voice_key)
        engine.phonemize(PHRASES["mixed"], language="ru")
        if session.get_providers() != ["CPUExecutionProvider"] or engine.weights != "int8":
            raise RuntimeError("Expected Kitten INT8 on CPU.")
        elapsed = time.perf_counter() - started
        return (
            lambda text: engine.generate(text, voice="Vincent", language="ru"),
            int(getattr(engine, "sample_rate", 24000)), elapsed, version("kittenml"),
        )

    from supertonic import TTS

    language, steps = CONFIGS[config]
    started = time.perf_counter()
    engine = TTS(model="supertonic-3", model_dir=model_dir, auto_download=False)
    voice = engine.get_voice_style(voice_name="M1")
    elapsed = time.perf_counter() - started
    return (
        lambda text: engine.synthesize(text=text, voice_style=voice, lang=language, total_steps=steps)[0],
        engine.sample_rate, elapsed, version("supertonic"),
    )


def run_worker(config, output, repeats, warmups, model_dir, kitten_dir):
    import numpy as np
    import onnxruntime as ort

    if set(ort.get_available_providers()) - {"CPUExecutionProvider", "AzureExecutionProvider"}:
        raise RuntimeError("Use the CPU-only onnxruntime package for the benchmark.")
    np.random.seed(42)
    random.seed(42)
    rss_before = rss_mib()
    synthesize, rate, load, package_version = load_engine(config, model_dir, kitten_dir)
    rss_loaded = rss_mib()
    for _ in range(warmups):
        for phrase in PHRASES.values():
            synthesize(phrase)

    data = {}
    for key, phrase in PHRASES.items():
        measurements = []
        for index in range(repeats):
            started = time.perf_counter()
            samples = np.asarray(synthesize(phrase), dtype=np.float32).reshape(-1)
            seconds = time.perf_counter() - started
            if not samples.size or not np.isfinite(samples).all():
                raise RuntimeError(f"{config}: invalid audio for {key}")
            duration = samples.size / rate
            measurements.append((seconds, duration, seconds / duration))
            if index == 0:
                # Preserve duration and native rate. Quantize only for PCM WAV storage.
                pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
                with wave.open(str(output / config / f"{key}.wav"), "wb") as wav:
                    wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm.tobytes())
        data[key] = {
            "text": phrase, "runs": measurements,
            "median_seconds": statistics.median(row[0] for row in measurements),
            "median_duration": statistics.median(row[1] for row in measurements),
            "median_rtf": statistics.median(row[2] for row in measurements),
            "wav": str(output / config / f"{key}.wav"),
        }
    return {
        "load_seconds": load, "rss_before_engine_mib": rss_before,
        "rss_loaded_mib": rss_loaded,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "sample_rate": rate, "package_version": package_version,
        "onnxruntime_version": ort.__version__, "phrases": data,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--supertonic-model-dir", type=Path, default=Path.home() / ".cache/supertonic3")
    parser.add_argument("--supertonic-python", default=sys.executable, help="Optional separate interpreter")
    parser.add_argument("--kitten-model-dir", type=Path, help="Local Kitten checkpoint, avoids network in the load timer")
    parser.add_argument("--worker", choices=CONFIGS, help=argparse.SUPPRESS)
    parser.add_argument("--load-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 5 or args.warmups < 1:
        parser.error("At least five measured runs and one warm-up are required.")
    output = args.output.resolve()
    if args.worker:
        if args.load_only:
            _, _, elapsed, _ = load_engine(args.worker, args.supertonic_model_dir, args.kitten_model_dir)
            print(elapsed)
            return 0
        result = run_worker(args.worker, output, args.repeats, args.warmups, args.supertonic_model_dir, args.kitten_model_dir)
        (output / args.worker / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    output.mkdir(parents=True, exist_ok=True)
    summary = output / "results.json"
    results = json.loads(summary.read_text()) if summary.exists() else {}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
           "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "HF_HOME": str(output.parent / "hf-cache")}
    for config in args.configs:
        print(f"Benchmarking {config}...", flush=True)
        (output / config).mkdir(exist_ok=True)
        python = sys.executable if CONFIGS[config] is None else args.supertonic_python
        command = [
            python, str(Path(__file__).resolve()), "--worker", config, "--output", str(output),
            "--repeats", str(args.repeats), "--warmups", str(args.warmups),
            "--supertonic-model-dir", str(args.supertonic_model_dir),
            *(["--kitten-model-dir", str(args.kitten_model_dir.resolve())] if args.kitten_model_dir else []),
        ]
        proc = subprocess.run(command, env=env, check=False)
        if proc.returncode:
            results[config] = {"error": f"Worker exited with code {proc.returncode}"}
        else:
            result_path = output / config / "result.json"
            result = json.loads(result_path.read_text())
            loads = [result["load_seconds"]]
            try:
                for _ in range(args.repeats - 1):
                    sample = subprocess.check_output([*command, "--load-only"], env=env, text=True)
                    loads.append(float(sample.strip().splitlines()[-1]))
            except (subprocess.CalledProcessError, ValueError, IndexError) as exc:
                result["error"] = f"Load measurement failed: {exc}"
            result["load_runs_seconds"] = loads
            if len(loads) == args.repeats:
                result["median_load_seconds"] = statistics.median(loads)
            result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            results[config] = result
        summary.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    return int(any("error" in results[config] for config in args.configs))


if __name__ == "__main__":
    sys.exit(main())
