import code
import queue
import sys
import threading

from homeloop.sim.app import app, stream

from homeloop import console

stream()
lines = queue.Queue()


def read():
    for line in sys.stdin:
        lines.put(line)
    lines.put(None)


def serve():
    interpreter = code.InteractiveInterpreter(vars(console))
    while True:
        while not lines.empty():
            line = lines.get()
            if line is None:
                return
            interpreter.runsource(line)
        console.tick()


threading.Thread(target=read, daemon=True).start()
serve()
app.close()
