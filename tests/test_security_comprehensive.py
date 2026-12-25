"""SecurityValidator: input patterns, structures, paths, literals, log redaction."""

from pathlib import Path

import pytest

from apgi_framework.security.security_validator import (
    SecurityError,
    SecurityValidator,
    safe_eval_literal,
    sanitize_for_logging,
    validate_file_path,
    validate_input,
)


@pytest.fixture
def strict():
    return SecurityValidator(strict_mode=True)


@pytest.fixture
def lenient():
    return SecurityValidator(strict_mode=False)


@pytest.mark.parametrize("text", ["hello world", "user_123", "data.csv", "Mixed_Case text", ""])
def test_safe_strings(strict, text):
    assert strict.validate_string_input(text, "test") is True


@pytest.mark.parametrize(
    "text, pattern",
    [
        ("__import__('os')", "__import__"),
        ("eval('x')", "eval("),
        ("EXEC(", "exec("),
        ("Eval(", "eval("),
        ("import subprocess", "subprocess"),
        ("os.system", "os.system"),
        ("pickle.loads(b'')", "pickle.loads"),
    ],
)
def test_dangerous_strings(strict, lenient, text, pattern):
    with pytest.raises(SecurityError) as raised:
        strict.validate_string_input(text, "test")
    assert f"'{pattern}'" in str(raised.value)
    assert lenient.validate_string_input(text, "test") is False


def test_string_check_refuses_other_types(strict):
    for value in (123, None, ["list"], Path("x")):
        with pytest.raises(TypeError):
            strict.validate_string_input(value, "test")


@pytest.mark.parametrize(
    "data",
    [1, 4.5, True, None, b"x", bytearray(b"x"), ["a", 1], ("a",), {"k": {"n": "v"}}, {1, 2}],
)
def test_safe_structures(strict, data):
    assert strict.validate_data_structure(data) is True


def test_unsafe_structures(strict, lenient):
    for data in ({"a": ["ok", "eval('x')"]}, {"__reduce__": 1}, object()):
        with pytest.raises(SecurityError):
            strict.validate_data_structure(data)
        assert lenient.validate_data_structure(data) is False
    deep = {"1": {"2": {"3": {"4": {"5": "too deep"}}}}}
    assert strict.validate_data_structure(deep, max_depth=5) is True
    with pytest.raises(SecurityError, match="too deep"):
        strict.validate_data_structure(deep, max_depth=3)


@pytest.mark.parametrize("path", ["data.csv", "./relative/path.txt", "sub/file.txt"])
def test_safe_paths(strict, path):
    assert strict.validate_file_path(path) is True
    assert strict.validate_file_path(Path(path)) is True


@pytest.mark.parametrize(
    "path, reason",
    [
        ("../../../etc/passwd", "traversal"),
        ("..\\..\\windows\\system32\\config\\sam", "traversal"),
        ("data/../../../secret.txt", "traversal"),
        ("/etc/shadow", "system path"),
        ("/proc/self/environ", "system path"),
    ],
)
def test_unsafe_paths(strict, lenient, path, reason):
    with pytest.raises(SecurityError, match=reason):
        strict.validate_file_path(path)
    assert lenient.validate_file_path(path) is False


def test_allowed_directories(strict, tmp_path):
    allowed = tmp_path / "data"
    assert strict.validate_file_path(allowed / "file.txt", [allowed]) is True
    # A sibling whose name only starts the same way is not inside
    for outside in (tmp_path / "other.txt", tmp_path / "data-private" / "file.txt"):
        with pytest.raises(SecurityError, match="outside allowed directories"):
            strict.validate_file_path(outside, [allowed])


def test_literal_eval(strict):
    assert strict.safe_literal_eval("{'nested': [1, 2, (3, None)]}") == {
        "nested": [1, 2, (3, None)]
    }
    for text in ("invalid syntax [", "{'unclosed dict", "function()"):
        with pytest.raises(SecurityError, match="Invalid literal"):
            strict.safe_literal_eval(text)
    with pytest.raises(SecurityError, match="Dangerous pattern"):
        strict.safe_literal_eval("__import__('os')")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("password=hunter2", "password=[REDACTED]"),
        ("PASSWORD: hunter2, user=ann", "PASSWORD: [REDACTED], user=ann"),
        ("db_password=hunter2", "db_password=[REDACTED]"),
        ("AWS_SECRET_ACCESS_KEY=hunter2", "AWS_SECRET_ACCESS_KEY=[REDACTED]"),
        ("X-API-Key: hunter2", "X-API-Key: [REDACTED]"),
        ("session_id=hunter2", "session_id=[REDACTED]"),
        ("Authorization: Bearer hunter2.x", "Authorization: [REDACTED] [REDACTED]"),
        ("sent Bearer hunter2", "sent Bearer [REDACTED]"),
        ("{'api_key': 'hunter2 b', 'n': 1}", "{'api_key': [REDACTED], 'n': 1}"),
        ('{"token": "hunter\\"2", "n": 1}', '{"token": [REDACTED], "n": 1}'),
    ],
)
def test_secrets_are_redacted(text, expected):
    assert sanitize_for_logging(text) == expected


def test_nested_secrets_are_redacted():
    data = {
        "user": "ann",
        "auth": {"password": "hunter2", "note": "it's"},
        "refresh_token": "hunter2",
    }
    assert "hunter2" not in sanitize_for_logging(data)


@pytest.mark.parametrize("text", ["user logged in", "monkey business, keyboard: x", "value: 123"])
def test_ordinary_text_is_untouched(text):
    assert sanitize_for_logging(text) == text


def test_truncation_does_not_expose_a_secret():
    assert sanitize_for_logging("x" * 2000, max_length=100) == "x" * 100 + "... [truncated]"
    assert "hunt" not in sanitize_for_logging("x" * 87 + " password=hunter2", max_length=100)


def test_objects_that_cannot_be_printed():
    class Broken:
        def __str__(self):
            raise RuntimeError("no")

    assert sanitize_for_logging(Broken()) == "[SANITIZATION_ERROR]"


def test_module_functions():
    assert validate_input({"a": "b"}) is True
    assert safe_eval_literal("[1]") == [1]
    assert validate_file_path("safe/path.txt") is True
    with pytest.raises(SecurityError):
        validate_file_path("../x")


def test_pickle_loader_reads_arrays_and_refuses_code(tmp_path):
    import pickle

    import numpy as np

    from apgi_framework.security.secure_pickle import (
        SecurePickleError,
        safe_pickle_dump,
        safe_pickle_load,
    )

    safe_pickle_dump({"a": np.arange(3.0), "s": np.float64(2)}, tmp_path / "ok.pkl")
    np.testing.assert_array_equal(safe_pickle_load(tmp_path / "ok.pkl")["a"], np.arange(3.0))

    class Attack:
        def __reduce__(self):
            return (print, ("run",))

    for name, payload in {
        "plain": Attack(),
        "in_array": np.array([Attack()], dtype=object),
    }.items():
        (tmp_path / f"{name}.pkl").write_bytes(pickle.dumps(payload))
        with pytest.raises(SecurePickleError):
            safe_pickle_load(tmp_path / f"{name}.pkl")
