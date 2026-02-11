"""Video-first AR cooking assistant scaffold."""

__all__ = ["RuntimeConfig", "CookingAssistantPipeline"]


def __getattr__(name):
    if name == "RuntimeConfig":
        from .config import RuntimeConfig

        return RuntimeConfig
    if name == "CookingAssistantPipeline":
        from .pipeline import CookingAssistantPipeline

        return CookingAssistantPipeline
    raise AttributeError(name)
