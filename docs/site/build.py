#!/usr/bin/env python3
"""Build the project website (docs/index.html) from README.md.

The README is the single source of truth. This script renders it into
docs/site/template.html, so the site can't drift from it:

    python3 docs/site/build.py          # regenerate docs/index.html
    python3 docs/site/build.py --check  # exit 1 if docs/index.html is out of date (CI)

Standard library only, so it runs anywhere and its output never changes
because a dependency did. It understands the Markdown the README uses:
headings, paragraphs, fenced code, tables, nested lists, task lists, block
quotes, rules, inline code, bold, italics, links and images.
"""

from __future__ import annotations

import argparse
import difflib
import html
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REPO_URL = "https://github.com/purahan/ros2_lingua"
SITE_URL = "https://purahan.github.io/ros2_lingua/"

# README sections that the page shows somewhere other than the docs column.
TOC_HEADING = "Table of Contents"
FEATURES_HEADING = "Key Features"

# The hero's code windows, one per set: (window title, [(README section, code block index)]).
# The build fails if a section or block is missing, so a README restructure is noticed here.
HERO_SETS = [
    ("Terminal", [("Quick Start", 2), ("Quick Start", 3)]),
    ("my_robot/capabilities.py", [("Integrating With Your Robot - Python", 0)]),
    ("my_robot/navigation_node.py", [("Integrating With Your Robot - Python", 1)]),
]


class BuildError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Block parsing
# --------------------------------------------------------------------------- #


@dataclass
class Block:
    kind: str  # heading, para, code, table, list, quote, hr
    text: str = ""
    level: int = 0
    lang: str = ""
    rows: list[list[str]] = field(default_factory=list)
    items: list[list[Block]] = field(default_factory=list)
    ordered: bool = False
    children: list[Block] = field(default_factory=list)


FENCE = re.compile(r"^(\s*)```\s*([\w+-]*)\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
HR = re.compile(r"^\s*(-{3,}|\*{3,})\s*$")
LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s+(.*)$")
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _starts_block(line: str, nxt: str | None) -> bool:
    return bool(
        FENCE.match(line)
        or HEADING.match(line)
        or HR.match(line)
        or LIST_ITEM.match(line)
        or line.lstrip().startswith(">")
        or (line.lstrip().startswith("|") and nxt is not None and TABLE_SEP.match(nxt))
    )


def _split_row(line: str) -> list[str]:
    line = line.strip().replace("\\|", "\x00")
    line = line.removeprefix("|").removesuffix("|")
    return [c.strip().replace("\x00", "|") for c in line.split("|")]


def parse_blocks(lines: list[str]) -> list[Block]:
    blocks: list[Block] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if not line.strip():
            i += 1
            continue
        m = FENCE.match(line)
        if m:
            indent = len(m.group(1))
            body: list[str] = []
            i += 1
            while i < len(lines) and not FENCE.match(lines[i]):
                body.append(lines[i][indent:] if lines[i][:indent].strip() == "" else lines[i])
                i += 1
            if i >= len(lines):
                raise BuildError("unclosed code fence")
            blocks.append(Block("code", "\n".join(body), lang=m.group(2).lower()))
            i += 1
            continue
        m = HEADING.match(line)
        if m:
            blocks.append(Block("heading", m.group(2), level=len(m.group(1))))
            i += 1
            continue
        if HR.match(line):
            blocks.append(Block("hr"))
            i += 1
            continue
        if line.lstrip().startswith("|") and nxt is not None and TABLE_SEP.match(nxt):
            rows = [_split_row(line)]
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        if line.lstrip().startswith(">"):
            quoted = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                quoted.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            blocks.append(Block("quote", children=parse_blocks(quoted)))
            continue
        m = LIST_ITEM.match(line)
        if m:
            i = _parse_list(lines, i, blocks)
            continue
        para = [line.strip()]
        i += 1
        while i < len(lines) and lines[i].strip():
            if _starts_block(lines[i], lines[i + 1] if i + 1 < len(lines) else None):
                break
            para.append(lines[i].strip())
            i += 1
        blocks.append(Block("para", " ".join(para)))
    return blocks


def _parse_list(lines: list[str], i: int, out: list[Block]) -> int:
    first = LIST_ITEM.match(lines[i])
    assert first
    base = len(first.group(1))
    ordered = first.group(2)[0].isdigit()
    items: list[list[str]] = []
    while i < len(lines):
        line = lines[i]
        m = LIST_ITEM.match(line)
        if m and len(m.group(1)) == base:
            items.append([m.group(3)])
            i += 1
            continue
        if not line.strip():
            # a blank line ends the list unless the next line continues it
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            nm = LIST_ITEM.match(nxt)
            indent = len(nxt) - len(nxt.lstrip())
            if nxt.strip() and (indent > base or (nm and len(nm.group(1)) == base)):
                items[-1].append("")
                i += 1
                continue
            break
        indent = len(line) - len(line.lstrip())
        if indent > base:
            items[-1].append(line[base + 2 :] if line[: base + 2].strip() == "" else line.strip())
            i += 1
            continue
        if not _starts_block(line, None):  # lazy continuation of the item's paragraph
            items[-1].append(line.strip())
            i += 1
            continue
        break
    out.append(Block("list", ordered=ordered, items=[parse_blocks(it) for it in items]))
    return i


# --------------------------------------------------------------------------- #
# Inline rendering
# --------------------------------------------------------------------------- #


def link_target(url: str) -> str:
    """Turn README-relative links into links that work on the website."""
    if url.startswith(SITE_URL):
        return "#top"
    if url.startswith("./") or not re.match(r"^[a-z]+:|^#", url):
        path = url.removeprefix("./").rstrip("/")
        kind = "blob" if "." in path.rsplit("/", 1)[-1] else "tree"
        return f"{REPO_URL}/{kind}/main/{path}"
    return url


def inline(text: str) -> str:
    stash: list[str] = []

    def keep(fragment: str) -> str:
        stash.append(fragment)
        return f"\x01{len(stash) - 1}\x02"

    text = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{html.escape(m.group(1))}</code>"), text)
    text = html.escape(text, quote=False)

    def image(m: re.Match[str]) -> str:
        return keep(
            f'<img src="{html.escape(link_target(m.group(2)))}" alt="{html.escape(m.group(1))}"'
            ' loading="lazy">'
        )

    text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", image, text)

    def anchor(m: re.Match[str]) -> str:
        url = link_target(html.unescape(m.group(2)))
        external = url.startswith("http") and not url.startswith(SITE_URL)
        attrs = ' rel="noopener"' if external else ""
        return keep(f'<a href="{html.escape(url)}"{attrs}>{m.group(1)}</a>')

    # link text may hold stashed code or images, so match it lazily up to "]("
    text = re.sub(r"\[((?:[^\]]|\x01\d+\x02)+?)\]\(([^)\s]+)\)", anchor, text)
    text = re.sub(
        r"\(#(\d+)\)",
        lambda m: keep(f'(<a href="{REPO_URL}/issues/{m.group(1)}">#{m.group(1)}</a>)'),
        text,
    )
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
    while "\x01" in text:
        text = re.sub(r"\x01(\d+)\x02", lambda m: stash[int(m.group(1))], text)
    return text


def plain(text: str) -> str:
    """Inline Markdown reduced to plain text (for slugs, titles and meta tags)."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return re.sub(r"[`*]", "", text).strip()


def slugify(text: str, seen: dict[str, int]) -> str:
    """GitHub's heading anchors, so README links like #registry--state work here too."""
    slug = re.sub(r"[^\w\- ]", "", plain(text).lower()).replace(" ", "-")
    n = seen.get(slug, 0)
    seen[slug] = n + 1
    return slug if n == 0 else f"{slug}-{n}"


# --------------------------------------------------------------------------- #
# Code highlighting
# --------------------------------------------------------------------------- #

PY_KEYWORDS = (
    "False None True and as assert async await break class continue def del elif else except "
    "finally for from global if import in is lambda nonlocal not or pass raise return try while "
    "with yield self"
)
CPP_KEYWORDS = (
    "auto bool break case char class const constexpr continue default delete do double else enum "
    "explicit false float for if inline int long namespace new nullptr operator private protected "
    "public return short static struct switch template this true typename using virtual void while"
)


def _kw(words: str) -> str:
    return r"\b(?:" + "|".join(words.split()) + r")\b"


LANGS: dict[str, re.Pattern[str]] = {
    "python": re.compile(
        r"(?P<com>#[^\n]*)"
        r'|(?P<str>[rbf]?(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'))'
        r"|(?P<dec>@[\w.]+)"
        r"|(?P<kw>" + _kw(PY_KEYWORDS) + r")"
        r"|(?P<num>\b\d+(?:\.\d+)?(?:e-?\d+)?\b)"
        r"|(?P<fn>\b[A-Za-z_]\w*(?=\())"
    ),
    "bash": re.compile(
        r"(?P<com>(?:(?<=\s)|^)#[^\n]*)"
        r'|(?P<str>"(?:\\.|[^"\\])*"|\'[^\']*\')'
        r"|(?P<var>\$\{?\w+\}?)"
        r"|(?P<flag>(?<![\w-])--?[A-Za-z][\w-]*)"
        r"|(?P<kw>(?:(?<=^)|(?<=\n)|(?<=&& )|(?<=\| ))(?:ros2|colcon|sudo|cd|mkdir|git|rosdep|"
        r"source|pip|curl|ollama|export|python3|cp)\b)"
    ),
    "cpp": re.compile(
        r"(?P<com>//[^\n]*|/\*[\s\S]*?\*/)"
        r"|(?P<pre>^\s*#\s*\w+)"
        r'|(?P<str>"(?:\\.|[^"\\\n])*"|<[\w./]+\.hpp>|<memory>)'
        r"|(?P<kw>" + _kw(CPP_KEYWORDS) + r")"
        r"|(?P<num>\b\d+(?:\.\d+)?\b)"
        r"|(?P<fn>\b[A-Za-z_]\w*(?=\())",
        re.M,
    ),
    "xml": re.compile(r"(?P<com><!--[\s\S]*?-->)|(?P<kw></?[\w:-]+>?)|(?P<str>\"[^\"]*\")"),
    "cmake": re.compile(r"(?P<com>#[^\n]*)|(?P<fn>\b\w+(?=\())|(?P<kw>\b[A-Z_]{3,}\b)"),
    "bibtex": re.compile(r"(?P<kw>@\w+)|(?P<fn>^\s*\w+(?=\s*=))|(?P<str>\{[^{}\n]*\})", re.M),
}
LANGS["sh"] = LANGS["bash"]
LANGS["py"] = LANGS["python"]
LANGS["c++"] = LANGS["cpp"]
LANG_LABELS = {"bash": "Shell", "sh": "Shell", "python": "Python", "py": "Python", "cpp": "C++"}


def highlight(code: str, lang: str) -> str:
    pattern = LANGS.get(lang)
    if pattern is None:
        return html.escape(code, quote=False)
    out, pos = [], 0
    for m in pattern.finditer(code):
        if m.start() == m.end():
            continue
        out.append(html.escape(code[pos : m.start()], quote=False))
        kind = m.lastgroup
        out.append(f'<span class="tk-{kind}">{html.escape(m.group(), quote=False)}</span>')
        pos = m.end()
    out.append(html.escape(code[pos:], quote=False))
    return "".join(out)


# --------------------------------------------------------------------------- #
# Block rendering
# --------------------------------------------------------------------------- #


class Renderer:
    def __init__(self) -> None:
        self.seen: dict[str, int] = {}

    def heading_id(self, text: str) -> str:
        return slugify(text, self.seen)

    def render(self, blocks: list[Block], tight: bool = False) -> str:
        return "\n".join(self.block(b, tight) for b in blocks)

    def block(self, b: Block, tight: bool = False) -> str:
        if b.kind == "heading":
            hid = self.heading_id(b.text)
            level = max(b.level, 2)
            return (
                f'<h{level} id="{hid}">{inline(b.text)}'
                f'<a class="anchor" href="#{hid}" aria-label="Link to this section">#</a></h{level}>'
            )
        if b.kind == "para":
            return inline(b.text) if tight else f"<p>{inline(b.text)}</p>"
        if b.kind == "code":
            return code_block(b.text, b.lang)
        if b.kind == "hr":
            return ""
        if b.kind == "quote":
            return f'<div class="note">{self.render(b.children)}</div>'
        if b.kind == "table":
            head, *body = b.rows
            ths = "".join(f"<th>{inline(c)}</th>" for c in head)
            trs = "".join(
                "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in body
            )
            return (
                '<div class="table-wrap" tabindex="0" role="region" aria-label="Table">'
                f"<table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div>"
            )
        if b.kind == "list":
            tag = "ol" if b.ordered else "ul"
            is_tasks = all(
                it and it[0].kind == "para" and re.match(r"\[[ xX]\] ", it[0].text)
                for it in b.items
            )
            lis = []
            for item in b.items:
                single = len(item) == 1 or all(x.kind == "list" for x in item[1:])
                if is_tasks:
                    done = item[0].text[1] in "xX"
                    item = [Block("para", item[0].text[4:])] + item[1:]
                    mark = (
                        f'<span class="task task--{"done" if done else "open"}" role="img" '
                        f'aria-label="{"Done" if done else "Planned"}"></span>'
                    )
                    lis.append(f"<li>{mark}<span>{self.render(item, tight=single)}</span></li>")
                else:
                    lis.append(f"<li>{self.render(item, tight=single)}</li>")
            cls = ' class="tasks"' if is_tasks else ""
            return f"<{tag}{cls}>{''.join(lis)}</{tag}>"
        raise BuildError(f"unknown block {b.kind}")


def code_block(code: str, lang: str) -> str:
    label = LANG_LABELS.get(lang, lang.upper() if lang else "")
    diagram = not lang and any(ch in code for ch in "┌│├└")
    cls = "code code--diagram" if diagram else "code"
    head = (
        f'<div class="code__bar"><span class="code__lang">{html.escape(label)}</span>'
        '<button class="code__copy" type="button">Copy</button></div>'
    )
    return f'<div class="{cls}">{head}<pre tabindex="0"><code>{highlight(code, lang)}</code></pre></div>'


# --------------------------------------------------------------------------- #
# Page assembly
# --------------------------------------------------------------------------- #


@dataclass
class Section:
    title: str
    blocks: list[Block]


def split_sections(blocks: list[Block]) -> tuple[list[Block], list[Section]]:
    preamble: list[Block] = []
    sections: list[Section] = []
    for b in blocks:
        if b.kind == "heading" and b.level == 2:
            sections.append(Section(b.text, []))
        elif b.kind == "heading" and b.level == 1 and not sections:
            continue
        elif sections:
            sections[-1].blocks.append(b)
        else:
            preamble.append(b)
    return preamble, sections


def find_section(sections: list[Section], title: str) -> Section:
    for s in sections:
        if plain(s.title) == title:
            return s
    raise BuildError(f'README has no "## {title}" section (the site needs it)')


def code_blocks(section: Section) -> list[Block]:
    out: list[Block] = []

    def walk(blocks: list[Block]) -> None:
        for b in blocks:
            if b.kind == "code":
                out.append(b)
            for item in b.items:
                walk(item)
            walk(b.children)

    walk(section.blocks)
    return out


def build_hero_sets(sections: list[Section]) -> str:
    windows = []
    for n, (title, refs) in enumerate(HERO_SETS):
        parts = []
        for name, index in refs:
            blocks = code_blocks(find_section(sections, name))
            if index >= len(blocks):
                raise BuildError(f'"## {name}" has no code block #{index} (the hero shows it)')
            b = blocks[index]
            text = b.text
            if b.lang == "python" and text.startswith("# ") and title in text.splitlines()[0]:
                text = "\n".join(text.splitlines()[1:])  # the window title already names the file
            if b.lang in ("bash", "sh"):
                text = "\n".join(
                    ("$ " + ln if ln.strip() and not ln.startswith((" ", "#")) else ln)
                    for ln in text.splitlines()
                )
            parts.append(highlight(text, b.lang))
        body = "\n\n".join(parts)
        hidden = "" if n == 0 else ' aria-hidden="true"'
        windows.append(
            f'<figure class="win{" is-on" if n == 0 else ""}" data-set="{n}"{hidden}>'
            f'<div class="win__bar"><i></i><i></i><i></i><span>{html.escape(title)}</span></div>'
            f"<pre><code>{body}</code></pre></figure>"
        )
    return "\n".join(windows)


# Feature icons, picked by a word in the feature's bold title (first match wins).
# A feature with no match gets the plain dot, so a new README feature never breaks the build.
# Each value is the inside of a 24x24 SVG drawn with strokes (see .feature__icon in the template).
FEATURE_ICONS = [
    (
        "multi-robot",
        '<rect x="3" y="3" width="8" height="8" rx="1.5"/><rect x="13" y="3" width="8" height="8" rx="1.5"/><rect x="3" y="13" width="8" height="8" rx="1.5"/><rect x="13" y="13" width="8" height="8" rx="1.5"/>',
    ),
    (
        "advertis",
        '<path d="M4 10v4a1 1 0 0 0 1 1h3l5 4V5L8 9H5a1 1 0 0 0-1 1z"/><path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12"/>',
    ),
    (
        "chain",
        '<circle cx="6" cy="6" r="2.5"/><circle cx="6" cy="18" r="2.5"/><circle cx="18" cy="12" r="2.5"/><path d="M6 8.5v7M8.3 7.2l7.4 3.6"/>',
    ),
    (
        "halluc",
        '<path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/>',
    ),
    ("tag", '<path d="M3 12V4a1 1 0 0 1 1-1h8l9 9-9 9z"/><circle cx="8" cy="8" r="1.5"/>'),
    (
        "parameter",
        '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    ),
    (
        "error",
        '<path d="M8 4H5a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h3M16 4h3a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1h-3"/><path d="M12 8v5M12 16.5v.01"/>',
    ),
    ("recover", '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v4h4"/><path d="M12 8v4l3 2"/>'),
    (
        "approv",
        '<circle cx="9" cy="8" r="4"/><path d="M2 20c0-3.3 3.1-6 7-6 1.5 0 2.9.4 4 1.1"/><path d="M15 18l2 2 4-4"/>',
    ),
    (
        "retr",
        '<path d="M17 2l3 3-3 3"/><path d="M4 11V9a4 4 0 0 1 4-4h12"/><path d="M7 22l-3-3 3-3"/><path d="M20 13v2a4 4 0 0 1-4 4H4"/>',
    ),
    ("c++", '<path d="M8 7l-5 5 5 5M16 7l5 5-5 5M13.5 4l-3 16"/>'),
    (
        "llm",
        '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M10 10h4v4h-4zM9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    ),
    (
        "robot",
        '<rect x="4" y="8" width="16" height="12" rx="2"/><path d="M12 8V4M9.5 4h5"/><circle cx="9" cy="13.5" r="1.3"/><circle cx="15" cy="13.5" r="1.3"/><path d="M9.5 17h5M2 13v3M22 13v3"/>',
    ),
    ("ros-free", '<path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M3 7l9 5 9-5M12 12v10"/>'),
    (
        "mock",
        '<path d="M9 3h6M10 3v6l-5.5 9.5A1.7 1.7 0 0 0 6 21h12a1.7 1.7 0 0 0 1.5-2.5L14 9V3"/><path d="M7.5 15h9"/>',
    ),
]
DEFAULT_ICON = '<circle cx="12" cy="12" r="3"/>'


def feature_icon(title: str) -> str:
    key = plain(title).lower()
    path = next((svg for word, svg in FEATURE_ICONS if word in key), DEFAULT_ICON)
    return (
        '<span class="feature__icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        f"{path}</svg></span>"
    )


def build_features(section: Section) -> str:
    lists = [b for b in section.blocks if b.kind == "list"]
    if not lists:
        raise BuildError(f'"## {FEATURES_HEADING}" has no list')
    cards = []
    for item in lists[0].items:
        text = item[0].text
        m = re.match(r"\*\*(.+?)\*\*:?\s*(.*)", text)
        if not m:
            raise BuildError(f"feature without a bold title: {text[:40]}")
        title, rest = m.group(1).rstrip(":"), m.group(2)
        title = title[0].upper() + title[1:]
        rest = rest[0].upper() + rest[1:] if rest else rest
        cards.append(
            f'<li class="feature">{feature_icon(title)}'
            f"<h3>{inline(title)}</h3><p>{inline(rest)}</p></li>"
        )
    return "\n".join(cards)


def build(readme: str, template: str) -> str:
    blocks = parse_blocks(readme.splitlines())
    preamble, sections = split_sections(blocks)

    quotes = [b for b in preamble if b.kind == "quote"]
    if not quotes or not quotes[0].children:
        raise BuildError("README needs a tagline block quote under its title")
    tagline = plain(quotes[0].children[0].text)

    intro_paras = [
        b
        for b in preamble
        if b.kind == "para" and not b.text.startswith("[![") and SITE_URL not in b.text
    ]
    if not intro_paras:
        raise BuildError("README needs an introduction paragraph above its first section")
    intro = intro_paras[0].text
    lead = re.split(r"(?<=\.)\s+(?=[A-Z`])", intro, maxsplit=1)[0]

    prereq = find_section(sections, "Prerequisites")
    prereq_list = next((b for b in prereq.blocks if b.kind == "list"), None)
    if prereq_list is None:
        raise BuildError('"## Prerequisites" has no list')
    facts = [plain(it[0].text) for it in prereq_list.items[:2]]

    r = Renderer()
    # ids the page itself uses come first, so README headings never take them
    for reserved in ("top", "overview", "docs", "features"):
        r.seen[reserved] = 1

    overview = [b for b in preamble if b.kind in ("para", "code") and b is not quotes[0]]
    overview = [b for b in overview if b.kind == "code" or b in intro_paras]
    doc_html = [
        '<section class="doc" id="overview" aria-labelledby="overview-h">'
        '<h2 id="overview-h">Overview</h2>' + r.render(overview) + "</section>"
    ]
    nav = [("overview", "Overview")]
    features_html = ""
    for s in sections:
        title = plain(s.title)
        if title == TOC_HEADING:
            continue
        if title == FEATURES_HEADING:
            features_html = build_features(s)
            r.heading_id(s.title)  # keep README links to #key-features working
            continue
        hid = r.heading_id(s.title)
        nav.append((hid, title))
        doc_html.append(
            f'<section class="doc" aria-labelledby="{hid}">'
            f'<h2 id="{hid}">{inline(s.title)}'
            f'<a class="anchor" href="#{hid}" aria-label="Link to this section">#</a></h2>'
            f"{r.render(s.blocks)}</section>"
        )
    if not features_html:
        raise BuildError(f'README has no "## {FEATURES_HEADING}" section')

    nav_html = "\n".join(f'<li><a href="#{i}">{html.escape(t)}</a></li>' for i, t in nav)
    values = {
        "TAGLINE": html.escape(tagline),
        "DESCRIPTION": html.escape(plain(lead)),
        "LEAD": inline(lead),
        "FACTS": " · ".join(html.escape(f) for f in facts),
        "HERO_SETS": build_hero_sets(sections),
        "FEATURES": features_html,
        "DOC_NAV": nav_html,
        "DOCS": "\n".join(doc_html),
        "REPO_URL": REPO_URL,
        "SITE_URL": SITE_URL,
    }
    out = template
    for key, value in values.items():
        out = out.replace("{{" + key + "}}", value)
    left = re.findall(r"\{\{[A-Z_]+\}\}", out)
    if left:
        raise BuildError(f"template placeholders left unfilled: {sorted(set(left))}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="fail if docs/index.html is stale")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "index.html")
    args = parser.parse_args()

    def shown(path: Path) -> str:
        return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)

    try:
        page = build(
            args.readme.read_text(encoding="utf-8"),
            (HERE / "template.html").read_text(encoding="utf-8"),
        )
    except BuildError as e:
        print(f"build.py: {e}", file=sys.stderr)
        return 2

    if args.check:
        current = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        if current == page:
            print(f"{shown(args.out)} is up to date with README.md")
            return 0
        diff = difflib.unified_diff(
            current.splitlines(), page.splitlines(), "committed", "from README.md", lineterm="", n=1
        )
        print("\n".join(list(diff)[:40]))
        print(
            f"\n{shown(args.out)} is out of date with README.md.\n"
            "Run `python3 docs/site/build.py` and commit the result.",
            file=sys.stderr,
        )
        return 1

    args.out.write_text(page, encoding="utf-8")
    print(f"wrote {shown(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
