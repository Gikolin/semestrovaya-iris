from importlib.metadata import version


def test_package_is_installed() -> None:
    assert version("iris-classifier") == "1.0.0"
