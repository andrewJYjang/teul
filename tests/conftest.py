import pytest
import teul


@pytest.fixture(autouse=True)
def _clean_registries():
    teul.clear_registries()
    yield
    teul.clear_registries()
