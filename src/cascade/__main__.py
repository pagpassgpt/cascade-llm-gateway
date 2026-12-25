"""CLI entrypoint: python -m cascade"""

from __future__ import annotations

import uvicorn

from cascade.settings import Settings


def main() -> None:
    settings = Settings()
    uvicorn.run(
        "cascade.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
