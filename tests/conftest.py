"""Keep external model overrides local to tests that explicitly enable them."""

import os
from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def clear_model_env() -> Iterator[None]:
    # Run before module-scoped registries. Individual tests can still opt in.
    with pytest.MonkeyPatch.context() as env:
        for name in list(os.environ):
            if name.startswith("DOUDIZHU_") and name != "DOUDIZHU_ENDGAME_LIB":
                env.delenv(name)
        yield
