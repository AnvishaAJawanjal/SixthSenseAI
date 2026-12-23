import sys
import importlib


def test_python_version():
    assert sys.version_info >= (3, 12)


def test_project_package():
    import sixth_sense


def test_required_dependencies():
    modules = [
        "numpy",
        "pandas",
        "sklearn",
        "scipy",
        "joblib",
        "pytest"
    ]

    for module in modules:
        assert importlib.import_module(module) is not None