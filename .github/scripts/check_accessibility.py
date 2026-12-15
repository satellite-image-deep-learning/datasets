"""Check reports and catalogue entries without following links or downloading datasets."""

import csv
import io
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

CONFIRMATION = "- [x] I ran an LLM assessment for every new link and checked the evidence myself."
FIELDS = ("URL", "Model", "Scope", "Rating", "Reason", "Licences", "Evidence")
URL = re.compile(r"""https?://[^\s<>"'()]+(?:\([^()\s]*\)[^\s<>"'()]*)*""", re.I)

HEADING = re.compile(r"^ {0,3}#{1,6}(?:\s|$)")
BULLET = re.compile(r"^ {0,3}[-*+]\s+")

LIGHT = {"green": "🟢", "yellow": "🟡", "red": "🔴", "unrated": ""}
NOTE = re.compile(r"·\s*\*([^*]*)\*\s*$")
COLUMNS = ("Dataset", "Rating", "Catalogue URL", "Release or source revision", "Checked",
           "Hosting", "Access URL", "Access requirements", "Evidence and limitations",
           "Data licence or terms", "Source", "README note")


def destinations(text):
    return {match.rstrip(".,;:!") for match in URL.findall(text)}


def repository(url):
    """Return the catalogue key for a GitHub or GitLab repository URL."""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    host = (parsed.hostname or "").removeprefix("www.")
    path = parsed.path.strip("/").lower()
    parts = path.split("/")
    if len(parts) < 2 or not all(parts[:2]):
        return None
    if host == "github.com":
        if parts[0] in {"topics", "orgs", "users", "sponsors", "search", "collections",
                        "marketplace", "features", "settings", "actions", "apps"}:
            return None
        name = "/".join(parts[:2]).removesuffix(".git")
        return None if name == "satellite-image-deep-learning/datasets" else name
    if host.startswith("gitlab.") or host == "git.tu-berlin.de":
        if parts[0] not in {"-", "explore", "groups", "users", "help"}:
            return host + "/" + path.split("/-/")[0].removesuffix(".git")
    return None


def repositories(text):
    return {key for url in destinations(text) if (key := repository(url))}


def check_entries(text):
    errors = []
    seen = {}
    previous = None
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if HEADING.match(line) or re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", stripped):
            previous = None
        elif BULLET.match(line):
            previous = number
            if re.search(r"#{2,6}\s", line):
                errors.append(f"README.md line {number}: put headings on a separate line.")
            for key in sorted(entry_keys(line)):
                if key in seen:
                    errors.append(f"README.md line {number}: duplicate entry for {key} "
                                  f"(first listed on line {seen[key]}). Merge the listings.")
                else:
                    seen[key] = number
        elif stripped.startswith(("<", ">", "```", "~~~", "|")):
            previous = None
        elif previous is not None:
            # Markdown also treats indented text after a blank as part of a list item.
            if (number == previous + 1 or line[:1].isspace()
                    or not stripped.endswith((".", "!", "?", ":"))):
                errors.append(f"README.md line {number}: possible split description or orphaned "
                              f"text after line {previous}. Keep each entry on one line "
                              "with the assessment note last.")
            previous = None
    return errors


def reports(body):
    current = {}
    for line in body.splitlines():
        key, _, value = line.strip().partition(":")
        if key == "URL":
            if current:
                yield current
            current = {}
        if key in FIELDS:
            current[key] = value.strip()
    if current:
        yield current


def check_reports(before, after, body, catalogue):
    added = destinations(after) - destinations(before)
    if not added:
        return []
    errors = []
    if not any(line.strip().lower() == CONFIRMATION.lower() for line in body.splitlines()):
        errors.append("Complete the contributor confirmation in the PR template.")
    submitted = list(reports(body))
    for url in sorted(added):
        matches = [report for report in submitted if report["URL"] == url]
        if len(matches) != 1:
            errors.append(f"{url} needs exactly one report.")
            continue
        report = matches[0]
        missing = [key for key in FIELDS if not report.get(key)]
        if missing:
            errors.append(f"{url} needs {', '.join(missing)}.")
        if report.get("Rating", "").lower() not in LIGHT:
            errors.append(f"{url} needs a valid rating.")
        key = identity(url)
        if key in catalogue and report.get("Rating", "").lower() != catalogue[key]:
            errors.append(f"{url}: report rating disagrees with ACCESSIBILITY.csv.")
        if not destinations(report.get("Evidence", "")):
            errors.append(f"{url} needs a source URL in Evidence.")
    return errors


def identity(url):
    if any(char.isspace() for char in url):
        raise ValueError(f"unexpected whitespace in URL {url!r}")
    repo = repository(url)
    if repo:
        return repo
    parsed = urlsplit(url)
    host = (parsed.hostname or "").removeprefix("www.")
    if not host or parsed.scheme not in ("https", "http"):
        raise ValueError("expected an HTTP(S) URL")
    path = parsed.path.strip("/")
    if host == "zenodo.org":
        path = path.replace("record/", "records/")
    if host == "kaggle.com":
        path = path.removeprefix("datasets/").replace("competitions/", "c/").removesuffix("/overview")
    if host == "huggingface.co" and path.startswith("datasets/"):
        path = "/".join(path.split("/")[:3])
    if host in ("zenodo.org", "kaggle.com", "huggingface.co"):
        return host + "/" + path
    return parsed._replace(netloc=host, path="/" + path).geturl()


def primary(line):
    match = URL.search(line) if BULLET.match(line) else None
    return match[0].rstrip(".,;:!") if match else None


def entry_keys(line):
    keys = repositories(line)
    if url := primary(line):
        keys.add(identity(url))
    return keys


def read_rows(stream, errors):
    records = {}
    reader = csv.DictReader(stream, strict=True)
    if tuple(reader.fieldnames or []) != COLUMNS:
        errors.append("ACCESSIBILITY.csv: restore the expected header.")
        return records
    for row in reader:
        where = f"ACCESSIBILITY.csv line {reader.line_num}"
        if None in row or any(not (row[field] or "").strip() for field in COLUMNS[:-1]):
            errors.append(f"{where}: fill all fields except the optional README note.")
            continue
        key = identity(row["Catalogue URL"])
        if key in records:
            errors.append(f"{where}: duplicate row for {key}.")
        try:
            if date.fromisoformat(row["Checked"]).isoformat() != row["Checked"]:
                raise ValueError("use YYYY-MM-DD for Checked")
            for url in [row["Access URL"], *row["Source"].split()]:
                identity(url)
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
        if row["Rating"].lower() not in LIGHT:
            errors.append(f"{where}: invalid rating for {key}.")
        records[key] = row
    return records


def check_catalogue(before, after, records, previous, body):
    errors = check_entries(after)
    linked = set()
    existing = {identity(url) for line in before.splitlines() if (url := primary(line))}
    supporting = {identity(report["URL"]) for report in reports(body)
                  if report.get("Scope", "").lower().startswith("supporting resource")
                  and report.get("Rating", "").lower() == "unrated" and report["URL"]}
    last_rank = -1
    for number, line in enumerate(after.splitlines(), 1):
        where = f"README.md line {number}"
        if HEADING.match(line):
            last_rank = -1
        if not BULLET.match(line):
            continue
        text = BULLET.sub("", line)
        light = text[:1] if text[:1] in ("🟢", "🟡", "🔴") else ""
        if any(symbol in text[1:] for symbol in ("🟢", "🟡", "🔴")):
            errors.append(f"{where}: put one light first and use one release per bullet.")
        url = primary(line)
        if not url:
            if light:
                errors.append(f"{where}: rated entry needs a catalogue URL.")
            continue
        rank = list(LIGHT.values()).index(light)
        if rank < last_rank:
            errors.append(f"{where}: move {url} up. Expected 🟢, 🟡, 🔴, then unmarked.")
        last_rank = max(rank, last_rank)
        key = identity(url)
        linked.add(key)
        row = records.get(key)
        if row is None:
            if NOTE.search(line):
                errors.append(f"{where}: unmarked links cannot have assessment notes.")
            if light or key in previous or (key not in existing and key not in supporting):
                errors.append(f"{where}: add an ACCESSIBILITY.csv row for {url}.")
            continue
        if row["Catalogue URL"] != url:
            errors.append(f"{where}: use the exact Catalogue URL for {key}.")
        if light != LIGHT.get(row["Rating"].lower()):
            errors.append(f"{where}: rating for {url} disagrees with ACCESSIBILITY.csv.")
        match = NOTE.search(line)
        note = match[1] if match else ""
        if len(re.findall(r"·\s*\*[^*]+\*", line)) > 1:
            errors.append(f"{where}: keep one assessment note at the end.")
        if light in ("🟡", "🔴"):
            words = sum(any(c.isalnum() for c in w) for w in note.split())
            if not 3 <= words <= 10:
                errors.append(f"{where}: end with a 3–10 word italic note, e.g. · *Registration is required.*")
        elif match or re.search(r"\*\([^*]+\)\*", line):
            errors.append(f"{where}: remove the assessment note from {url}.")
        if row["README note"] != note:
            errors.append(f"{where}: README note for {url} disagrees with ACCESSIBILITY.csv.")
    for key in sorted(records.keys() - linked):
        errors.append(f"ACCESSIBILITY.csv: no corresponding README entry for {key}.")
    return errors


def validate(before, after, csv_file, previous_file, body):
    errors = []
    try:
        records = read_rows(csv_file, errors)
        previous = read_rows(previous_file, errors) if previous_file else {}
        body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
        errors.extend(check_catalogue(before, after, records, previous, body))
        if previous_file is not None:
            ratings = {k: row["Rating"].lower() for k, row in records.items()}
            errors.extend(check_reports(before, after, body, ratings))
    except (csv.Error, ValueError) as exc:
        errors.append(f"Invalid catalogue data: {exc}")
    return errors


if __name__ == "__main__":
    before, after, current, *old = map(Path, sys.argv[1:])
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    previous = io.StringIO(old[0].read_text(encoding="utf-8-sig")) if old else None
    with current.open(encoding="utf-8-sig", newline="") as stream:
        errors = validate(before.read_text(), after.read_text(), stream, previous,
                          event["pull_request"]["body"] or "")
    if errors:
        for error in errors:
            print("Validation error:", error)
        sys.exit(1)
    print("Catalogue checks passed. Review evidence manually.")
