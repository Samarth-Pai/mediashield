"""Server package for MediaShield OpenEnv environment.

This module exposes the FastAPI application for the MediaShield triage environment.
The app is defined in app.py and follows the OpenEnv specification.
"""

from .app import app
from .mediashield_environment import MediaShieldEnvironment

__all__ = ["app", "MediaShieldEnvironment"]
