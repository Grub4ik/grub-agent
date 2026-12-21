from kittenml import KittenTTS
import soundfile as sf
from pathlib import Path

model = KittenTTS(
    model_name="/home/grub/.local/share/grub-tts-benchmark/kitten-mini",
    device="cpu",
    weights="int8"
)

tests = {
    "01_russian": (
        "Добрый вечер! Все системы работают исправно. "
        "Я готов помочь тебе с инженерными проектами."
    ),

    "02_english": (
        "Hello! All systems are operational. "
        "How can I help you today?"
    ),

    "03_mixed": (
        "Я подключился к SmartLED через Local Network. "
        "Запусти Visual Studio Code и открой Python."
    ),

    "04_technical": (
        "Микроконтроллер ESP32 передаёт данные по UDP. "
        "Видеокарта NVIDIA RTX 3060 поддерживает CUDA. "
        "Используется GPIO 15 и протокол MQTT."
    ),

    "05_numbers": (
        "Температура составляет минус 12,7 градуса. "
        "Сейчас 19:45. Стоимость устройства 12 490 рублей. "
        "IP-адрес 192.168.0.13, порт 4210."
    ),

    "06_symbols": (
        "Заряд аккумулятора 85%. "
        "Напряжение 3,3 В, сопротивление 220 Ом. "
        "2 + 2 = 4. x^2 > 16. "
        "Частота 56 кГц ± 0,5 кГц."
    )
}

output = Path("dmitri_tests")
output.mkdir(exist_ok=True)

for name, text in tests.items():
    print(f"Синтез: {name}", flush=True)

    audio = model.generate(
        text,
        voice="Dmitri",
        language="ru"
    )

    sf.write(output / f"{name}.wav", audio, 24000)

print("Готово!")