"""Keep the opt-in root policy local to tests that explicitly enable it."""

from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def clear_root_student_env() -> Iterator[None]:
    # Run before module-scoped registries. Individual tests can still opt in.
    with pytest.MonkeyPatch.context() as env:
        env.delenv("DOUDIZHU_ROOT_STUDENT_DIR", raising=False)
        yield
