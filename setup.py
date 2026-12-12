from setuptools import find_namespace_packages, setup


setup(
    packages=(
        find_namespace_packages(where="src")
        + find_namespace_packages(where=".", include=["otk_api", "otk_api.*"])
    ),
    package_dir={"": "src", "otk_api": "otk_api"},
    package_data={
        "otk_preprocess.annotation": ["*.csv"],
        "otk_preprocess.readers": ["reference_data/*.csv"],
        "otk.data": ["*.csv", "*.csv.gz", "*.json"],
        "otk_api": [
            "README.md",
            "config.yml",
            "LICENSE",
            "sample_data/*.csv",
            "static/*.png",
            "static/*.md",
            "models/*/*.pkl",
            "models/*/*.yml",
            "models/*/*.csv",
        ],
    },
    exclude_package_data={
        "otk_api": ["models/tabpfn/best_model.pkl", "*.pdf", "models/*.png", "models/*.md"]
    },
)
