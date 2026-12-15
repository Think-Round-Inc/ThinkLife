"""
Where the Brain workflow reads its configuration (US 1.1).

All workflow settings and provider API keys come from config/settings.py.
They are read through current() rather than the module-level `settings`
object so tests can swap in a fresh Settings() that reflects the variables
they set (see tests/conftest.py).
"""

from config import Settings, get_settings


def current() -> Settings:
    return get_settings()
