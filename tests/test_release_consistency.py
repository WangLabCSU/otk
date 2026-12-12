import re
from pathlib import Path

import otk
import otk_api


ROOT = Path(__file__).resolve().parents[1]


def test_package_api_and_release_documentation_versions_match():
    project = (ROOT / "pyproject.toml").read_text()
    package_version = re.search(r'^version = "([^"]+)"$', project, re.MULTILINE).group(1)
    api_readme = (ROOT / "otk_api" / "README.md").read_text()

    assert package_version == otk.__version__ == otk_api.__version__
    assert f'"version": "{package_version}"' in api_readme
    assert f"**Version**: {package_version}" in api_readme


def test_packaged_api_license_matches_project_license():
    packaged_license = Path(otk_api.__file__).parent / "LICENSE"

    assert packaged_license.read_bytes() == (ROOT / "LICENSE").read_bytes()
