class Activity:
    awake = True

    def __init__(self):
        self.seconds = 0.0

    def step(self, person, home, dt):
        self.act(person, home)
        self.seconds += dt

    def act(self, person, home):
        raise NotImplementedError

    def stop(self):
        pass


class Program:
    awake = True

    def __init__(self):
        self.running = None
        self.finished = False

    def program(self, person, home):
        raise NotImplementedError

    def step(self, person, home, dt):
        if self.finished:
            return
        try:
            if self.running is None:
                self.running = self.program(person, home)
                next(self.running)
            else:
                self.running.send(dt)
        except StopIteration:
            self.finished = True

    def stop(self):
        if self.running is not None:
            self.running.close()
        self.finished = True
