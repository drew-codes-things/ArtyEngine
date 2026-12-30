import hashlib
import re

from test_no_runtime_names import REPOSITORY, read_text_or_empty, tracked_files

OLD_LICENCE = re.compile("poly" + r"[-_ ]?form|required" + r" notice:|non-?" + "commercial", re.IGNORECASE)
APACHE_TEXT_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"


def test_no_file_names_the_old_licence():
    found = [f"{path.relative_to(REPOSITORY)}: {match.group()}" for path in tracked_files()
             for match in OLD_LICENCE.finditer(f"{path.name}\n{read_text_or_empty(path)}")]
    assert found == []


def test_the_scan_would_catch_each_spelling():
    spellings = ["Poly" + "Form Strict 1.0.0", "poly" + "form-strict", "Required" + " Notice: Copyright", "Non-" + "commercial"]
    assert all(OLD_LICENCE.search(spelling) for spelling in spellings)


def test_the_licence_file_holds_the_unchanged_apache_text():
    assert hashlib.sha256((REPOSITORY / "LICENSE").read_bytes()).hexdigest() == APACHE_TEXT_SHA256


def test_the_notice_names_the_owner():
    assert (REPOSITORY / "NOTICE").read_text().startswith("ArtyEngine\nCopyright 2026 The Arty author\n")


def test_the_notice_says_where_the_model_runtime_comes_from():
    assert "\nThe model runtime ArtyEngine starts (MIT License, " in (REPOSITORY / "NOTICE").read_text()


def test_the_package_and_the_readme_name_the_same_licence():
    package, readme = (REPOSITORY / "pyproject.toml").read_text(), (REPOSITORY / "README.md").read_text()
    assert 'license = "Apache-2.0"\nlicense-files = ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES"]\n' in package
    assert "badge/license-Apache%202.0-" in readme and "[Apache License 2.0](LICENSE)" in readme.split("## License\n")[1]
