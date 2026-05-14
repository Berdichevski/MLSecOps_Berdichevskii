from __future__ import annotations

import html
import re
from dataclasses import dataclass
from urllib.parse import unquote_plus

import pandas as pd

LABEL_TO_ID = {
    "benign": 0,
    "sql_injection": 1,
    "xss": 2,
    "path_traversal": 3,
    "command_injection": 4,
    "code_injection": 5,
    "template_injection": 6,
    "scanner_probe": 7,
    "file_inclusion": 8,
    "ssrf": 9,
    "xxe": 10,
}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}


@dataclass(frozen=True)
class Rule:
    label: str
    pattern: re.Pattern[str]


RULES = [
    Rule("xxe", re.compile(r"<!entity\b|<!doctype\b[^>]*(?:system|public)\b[^>]*(?:file://|http://|https://)", re.I | re.S)),
    Rule(
        "sql_injection",
        re.compile(
            r"(\bunion\b\s+(?:all\s+)?\bselect\b|\bselect\b.{0,120}\bfrom\b|\binformation_schema\b|"
            r"\b(?:or|and)\b\s+\d+(?:\.\d+)?\s*=\s*\d+(?:\.\d+)?|"
            r"\b(?:or|and)\b\s+['\"][^'\"]{0,40}['\"]\s*=\s*['\"]|"
            r"\bsleep\s*\(|\bbenchmark\s*\(|\bpg_sleep\s*\(|\bxp_cmdshell\b|/\*!?\d*.*?\*/|@@version)",
            re.I | re.S,
        ),
    ),
    Rule(
        "xss",
        re.compile(
            r"(<\s*script\b|javascript\s*:|on(?:error|load|click|mouseover|focus|submit)\s*=|"
            r"\b(?:alert|prompt|confirm)\s*\(|document\.cookie|"
            r"<\s*(?:svg|img|iframe|body)\b[^>]*(?:on\w+\s*=|src\s*=\s*javascript:))",
            re.I | re.S,
        ),
    ),
    Rule("path_traversal", re.compile(r"(\.\./|\.\.\\|%2e%2e|%252e%252e|/etc/passwd|/etc/shadow|boot\.ini|win\.ini)", re.I)),
    Rule("code_injection", re.compile(r"(<\?php|\beval\s*\(|\bassert\s*\(|\bbase64_decode\s*\(|\bsystem\s*\(|\bshell_exec\s*\(|\bpassthru\s*\(|\bchr\s*\(|\bphpinfo\s*\()", re.I)),
    Rule(
        "command_injection",
        re.compile(
            r"((?:;|\||&&|\|\||`|\$\()\s*(?:/bin/)?"
            r"(?:cat|curl|wget|bash|sh|nc|netcat|cmd(?:\.exe)?|powershell(?:\.exe)?|ping|nslookup|whoami)\b"
            r"(?:\s|$|[;&|`)]))|\b(?:curl|wget)\s+https?://",
            re.I,
        ),
    ),
    Rule("template_injection", re.compile(r"(\{\{[^{}]{1,300}\}\}|\$\{[^{}]{1,300}\}|<%=?[^>]{1,300}%>)", re.I | re.S)),
    Rule("file_inclusion", re.compile(r"(php://|file://|data://|expect://|zip://|/proc/self/environ|/proc/version)", re.I)),
    Rule("scanner_probe", re.compile(r"(wp-login|wp-admin|phpmyadmin|\.env\b|/cgi-bin/|/manager/html|jmx-console|webshell|shell\.php|cmd\.php|indo\.php|acunetix|nikto|nessus|nmap)", re.I)),
]

SSRF_PATTERN = re.compile(r"^https?://(?:169\.254\.169\.254|127\.0\.0\.1|localhost|10\.|172\.(?:1[6-9]|2\d|3[0-1])\.|192\.168\.)", re.I)
URL_PARAM_HINTS = ("url", "uri", "redirect", "next", "dest", "continue")


def normalize_text(value: object) -> str:
    text = "" if value is None else str(value)
    for _ in range(2):
        text = unquote_plus(text)
    return html.unescape(text)


def weak_label_row(row: pd.Series | dict) -> str:
    value = normalize_text(row.get("MATCHED_VARIABLE_VALUE", ""))
    variable_name = normalize_text(row.get("MATCHED_VARIABLE_NAME", ""))
    variable_src = normalize_text(row.get("MATCHED_VARIABLE_SRC", ""))
    user_agent = normalize_text(row.get("CLIENT_USERAGENT", ""))
    searchable = " ".join([variable_src, variable_name, value, user_agent])

    for rule in RULES:
        if rule.pattern.search(searchable):
            return rule.label

    if any(hint in variable_name.lower() for hint in URL_PARAM_HINTS) and SSRF_PATTERN.search(value.strip()):
        return "ssrf"

    return "benign"


def add_weak_labels(df: pd.DataFrame) -> pd.DataFrame:
    labeled = df.copy()
    labeled["label_name"] = labeled.apply(weak_label_row, axis=1)
    labeled["label_id"] = labeled["label_name"].map(LABEL_TO_ID).astype(int)
    labeled["is_attack"] = (labeled["label_id"] != 0).astype(int)
    return labeled
