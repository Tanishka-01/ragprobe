import pytest


# pytest-asyncio >= 0.21 picks up asyncio_mode = "auto" from pyproject.toml,
# so no additional fixtures are needed here.  This file exists as a hook point
# for future fixtures (e.g. a shared mock LLM).
