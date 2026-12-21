import threading
import time
import queue

textQueue = queue.Queue()
audioQueue = queue.Queue()

sentence = "Привет. Я пользователь Граба. Приятно познакомится. Я скачал тебя недавно. Как дела."

def worker(sentence):
    lastLet = 0
    for i, letter in enumerate(sentence):
        if letter == ".":
            textQueue.put(sentence[lastLet:i + 1])
            time.sleep(0.5)
            lastLet = i +1 
    textQueue.put(None)

def tts():
    counter = 0
    while True:
        i = textQueue.get()
        if i is None:
            break
        counter+=1
        time.sleep(1)
        audioQueue.put(f"Звук предложения {counter} ")
    audioQueue.put(None)

def playback():
    while True:
        i = audioQueue.get()
        if i is None:
            break
        print(i, end="|", flush=True)
        time.sleep(4)

thread = threading.Thread(target=worker, args=(sentence,))
thread.start()

audioThread = threading.Thread(target=tts)
audioThread.start()

playThread = threading.Thread(target=playback)
playThread.start()

thread.join()
audioThread.join()
playThread.join()
