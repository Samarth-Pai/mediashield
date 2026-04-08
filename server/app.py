"""FastAPI application for the MediaShield OpenEnv environment."""

from __future__ import annotations

from openenv.core.env_server.http_server import create_app

try:
    from ..models import MediaShieldAction, MediaShieldObservation
    from .mediashield_environment import MediaShieldEnvironment
except ImportError:
    from models import MediaShieldAction, MediaShieldObservation
    from server.mediashield_environment import MediaShieldEnvironment


app = create_app(
    MediaShieldEnvironment,
    MediaShieldAction,
    MediaShieldObservation,
    env_name="mediashield",
    max_concurrent_envs=8,
)


def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
