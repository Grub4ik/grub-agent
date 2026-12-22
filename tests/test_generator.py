import time 

def generate():
    for i in range(5):
        time.sleep(1)
        yield i

for number in generate():
    print(number, flush=True)