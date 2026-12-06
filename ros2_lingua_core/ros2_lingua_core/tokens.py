"""
ros2_lingua_core.tokens
------------------------
State tokens with arguments.

The robot's state is a set of plain strings ("robot_is_balanced",
"at(kitchen)"). A capability's preconditions, postconditions and
delete_conditions may be templates that refer to its own parameters:

    postconditions=["at({location_name})"]

instantiate() fills a template in with a step's parameter values
("at(kitchen)"); match() goes the other way, binding a template to a
concrete token ({"location_name": "kitchen"}) so the backward chainer can
insert a producer with the right arguments.

In delete_conditions, {*} matches any value: "at({*})" clears every at(...)
token. A clear token containing "*" is a pattern (see matches_pattern()).

A token without braces is an ordinary token: matched by equality, exactly as
before templates existed.
"""

import re
from collections.abc import Iterable, Mapping
from typing import Any

WILDCARD = "*"
_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_template(token: str) -> bool:
    """True if the token has {placeholders}."""
    return "{" in token


def placeholders(template: str) -> list[str]:
    """The placeholder names in a template, in order ("*" for wildcards)."""
    return _PLACEHOLDER.findall(template)


def check_template(
    template: str, parameter_names: Iterable[str], allow_wildcard: bool = False
) -> str | None:
    """Return why a template is malformed, or None if it is fine."""
    if not isinstance(template, str) or not template:
        return "must be a non-empty string"
    stripped = _PLACEHOLDER.sub("", template)
    if "{" in stripped or "}" in stripped:
        return "has unbalanced braces"
    names = set(parameter_names)
    for name in placeholders(template):
        if name == WILDCARD:
            if not allow_wildcard:
                return "uses {*}, which is only allowed in delete_conditions"
        elif not _NAME.fullmatch(name):
            return f"has an invalid placeholder {{{name}}}"
        elif name not in names:
            return f"refers to {{{name}}}, which is not one of the capability's parameters"
    return None


def _format(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def instantiate(template: str, parameters: Mapping[str, Any]) -> str:
    """
    Fill a template in with parameter values. {*} becomes "*".
    Raises KeyError if a placeholder has no value.
    """
    if not is_template(template):
        return template

    def fill(m: "re.Match[str]") -> str:
        name = m.group(1)
        if name == WILDCARD:
            return WILDCARD
        return _format(parameters[name])

    return _PLACEHOLDER.sub(fill, template)


def instantiate_all(templates: Iterable[str], parameters: Mapping[str, Any]) -> list[str]:
    """instantiate() each template; raises KeyError on the first missing value."""
    return [instantiate(t, parameters) for t in templates]


def match(template: str, token: str) -> dict[str, str] | None:
    """
    Bind a template to a concrete token. Returns the placeholder values
    (as strings), or None if the token doesn't fit the template.

        match("at({location_name})", "at(table)") == {"location_name": "table"}
        match("robot_is_balanced", "robot_is_balanced") == {}
    """
    if not is_template(template):
        return {} if template == token else None
    pattern = ""
    seen: set[str] = set()
    last = 0
    for m in _PLACEHOLDER.finditer(template):
        pattern += re.escape(template[last : m.start()])
        name = m.group(1)
        if name == WILDCARD:
            pattern += ".+?"
        elif name in seen:
            pattern += f"(?P={name})"
        else:
            pattern += f"(?P<{name}>.+?)"
            seen.add(name)
        last = m.end()
    pattern += re.escape(template[last:])
    found = re.fullmatch(pattern, token)
    return dict(found.groupdict()) if found else None


def matches_pattern(pattern: str, token: str) -> bool:
    """
    True if a clear token matches. "*" in it stands for any non-empty text
    ("at(*)" matches "at(kitchen)"); without "*" it must be equal.
    """
    if WILDCARD not in pattern:
        return pattern == token
    regex = ".+?".join(re.escape(part) for part in pattern.split(WILDCARD))
    return re.fullmatch(regex, token) is not None


def apply_changes(state: set[str], set_tokens: Iterable[str], clear_tokens: Iterable[str]) -> None:
    """
    Apply a step's effects to a state, in place.

    Pattern clears ("at(*)") go first, so a step can clear at(*) and set
    at(kitchen) together. Then set_tokens are added, and exact clears go last:
    a token named in both set and clear ends up cleared, as before.
    """
    clear_tokens = list(clear_tokens)
    patterns = [c for c in clear_tokens if WILDCARD in c]
    if patterns:
        state.difference_update({t for t in state if any(matches_pattern(p, t) for p in patterns)})
    state.update(set_tokens)
    state.difference_update(c for c in clear_tokens if WILDCARD not in c)
