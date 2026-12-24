"""Exceptions raised by Temvian. The CLI turns every one of them into exit code 2."""

from __future__ import annotations


class TemvianError(Exception):
    """Base class for all expected failures."""


class ConfigError(TemvianError):
    """The audit configuration is malformed or contradicts itself."""


class DataError(TemvianError):
    """An input dataset is missing, unreadable, or does not match the configuration."""
