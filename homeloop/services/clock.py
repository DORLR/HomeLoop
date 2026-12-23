class Clock:
    def __init__(self, home, event_queue):
        self.home = home
        self.event_queue = event_queue

    def wait(self, seconds: float) -> dict:
        """Let time pass. Returns early when an event arrives."""
        self.home.advance(seconds, until=lambda: self.event_queue.events)
        return {}
