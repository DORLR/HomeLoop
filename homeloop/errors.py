class SkillFailed(Exception):
    """A skill could not do what was asked. Its message goes to the agent."""


class Inapplicable(Exception):
    """The home cannot stage the task, or the body cannot do it."""


class EpisodeOver(Exception):
    """The episode's budget is spent or its horizon is reached."""


class ProviderError(Exception):
    def __init__(self, error_type, status_code=None, code=None, message=None, request_id=None):
        self.error_type, self.status_code, self.code = error_type, status_code, code
        self.request_id = request_id
        super().__init__(message or f"{error_type} (status={status_code}, code={code})")
