"""What the user is told if something does not work."""


class RequestError(ValueError):
    """The request does not make sense right now. ``key`` names the text for the user."""

    def __init__(self, key: str, **params: object) -> None:
        super().__init__(key)
        self.key = key
        self.params = params
