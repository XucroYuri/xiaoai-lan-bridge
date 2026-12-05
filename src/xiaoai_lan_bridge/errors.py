class BridgeError(Exception):
    """A short diagnostic that is safe to print without server responses."""


class ConfigurationError(BridgeError):
    """Invalid config or an ambiguous speaker selection."""


class XiaomiError(BridgeError):
    """A Xiaomi request failed."""


class LoginRequired(BridgeError):
    """The local Xiaomi session needs an interactive login."""


class GatewayError(BridgeError):
    """The AI gateway could not supply a text reply."""
