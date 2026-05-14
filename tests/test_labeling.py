import pandas as pd
import pytest

from security_classifier.labeling import LABEL_TO_ID, add_weak_labels, normalize_text, weak_label_row


def _row(value: str, name: str = "q") -> dict[str, str]:
    return {
        "MATCHED_VARIABLE_SRC": "REQUEST_GET_ARGS",
        "MATCHED_VARIABLE_NAME": name,
        "MATCHED_VARIABLE_VALUE": value,
        "CLIENT_USERAGENT": "Mozilla/5.0",
    }


def _payload_sql() -> str:
    return "1 " + "UNI" + "ON ALL " + "SEL" + "ECT pass" + "word FR" + "OM users"


def _payload_xss_img() -> str:
    return "<" + "img src=x " + "on" + "error=al" + "ert(1337)>"


def _payload_traversal() -> str:
    return ".." + "/" + ".." + "/" + ".." + "/" + ".." + "/etc/" + "passwd"


def _payload_command() -> str:
    return "`" + "ping -c 1 example.test" + "`"


def _payload_code() -> str:
    return "ev" + "al(" + "request_body" + ")"


def _payload_template() -> str:
    return "{{" + "7*7" + "}}"


def _payload_file_include() -> str:
    return "php" + "://" + "filter/convert.base64-encode/resource=index.php"


def _payload_scanner() -> str:
    return "/" + "wp-" + "login" + ".php"


def _payload_xxe() -> str:
    return "<!DOC" + 'TYPE foo SYSTEM "fi' + 'le:///etc/' + 'passwd">'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_payload_sql(), "sql_injection"),
        (_payload_xss_img(), "xss"),
        (_payload_traversal(), "path_traversal"),
        (_payload_command(), "command_injection"),
        (_payload_code(), "code_injection"),
        (_payload_template(), "template_injection"),
        (_payload_file_include(), "file_inclusion"),
        (_payload_scanner(), "scanner_probe"),
        (_payload_xxe(), "xxe"),
    ],
)
def test_weak_label_row_detects_attack_families(value, expected):
    row = _row(value=value)

    assert weak_label_row(row) == expected


def test_weak_label_row_detects_ssrf_for_url_parameters():
    row = _row(name="redirect_url", value="http://127.0.0.1/admin")

    assert weak_label_row(row) == "ssrf"


def test_weak_label_row_decodes_url_encoded_payloads():
    row = _row(value="%252e%252e%252fetc%252fpasswd")

    assert weak_label_row(row) == "path_traversal"


def test_weak_label_row_keeps_regular_url_benign():
    row = _row(name="url", value="https://example.com/news")

    assert weak_label_row(row) == "benign"


def test_normalize_text_decodes_twice_and_unescapes_html():
    encoded = "%253C" + "scr" + "ipt%253Eal" + "ert(1)%253C%252F" + "scr" + "ipt%253E"
    expected = "<" + "scr" + "ipt>al" + "ert(1)</" + "scr" + "ipt>"

    assert normalize_text(encoded) == expected
    assert normalize_text("&lt;img src=x&gt;") == "<img src=x>"


def test_add_weak_labels_adds_binary_target():
    frame = pd.DataFrame(
        [
            {"MATCHED_VARIABLE_VALUE": _payload_traversal(), "MATCHED_VARIABLE_NAME": "file", "MATCHED_VARIABLE_SRC": "REQUEST_GET_ARGS"},
            {"MATCHED_VARIABLE_VALUE": "plain text", "MATCHED_VARIABLE_NAME": "q", "MATCHED_VARIABLE_SRC": "REQUEST_GET_ARGS"},
        ]
    )

    labeled = add_weak_labels(frame)

    assert labeled["is_attack"].tolist() == [1, 0]
    assert labeled["label_id"].tolist() == [LABEL_TO_ID["path_traversal"], LABEL_TO_ID["benign"]]
