"""Abstract base class for environment adapters."""
from abc import ABC, abstractmethod


class BaseEnvAdapter(ABC):
    """Defines how the benchmark interacts with a safety-gym environment."""

    @abstractmethod
    def get_action_space_bounds(self) -> dict:
        """Return action space bounds for the random action sampler."""

    @abstractmethod
    def get_metadata(self) -> dict:
        """Return environment_metadata.yaml content."""
