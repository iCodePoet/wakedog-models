"""Writes index.json, which the apps read, and the table in README.md. Standard library only.

    python tools/publish.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import rules

REPOSITORY = os.environ.get("GITHUB_REPOSITORY", "iCodePoet/wakedog-models")
START, END = "<!-- models:start -->", "<!-- models:end -->"
GRADES = {"good": "🟢 Good", "fair": "🟡 Fair", "experimental": "🧪 Experimental", "unmeasured": "⚪ Not measured"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=rules.ROOT, check=True, capture_output=True, text=True).stdout.strip()


def address(model: Path) -> str:
    """An address with the commit in it, so the file behind it never changes."""
    commit = git("log", "-1", "--format=%H", "--", str(model))
    rules.need(commit, f"{model.name} has not been committed yet")
    path = git("rev-parse", "--show-prefix") + model.relative_to(rules.ROOT).as_posix()
    return f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{path}"


def quality(result: dict, tests: dict) -> dict:
    people = tests["realVoices"]
    return {
        "grade": rules.grade(result),
        **{key: result[key] for key in ("quiet", "noisy", "falseAlarms", "speechHours")},
        "realVoices": {key: sum(row[key] for row in people) for key in ("people", "said", "heard")} if people else None,
    }


def entries() -> list[dict]:
    words = []
    for folder in rules.model_folders():
        try:
            manifest, tests = rules.read_folder(folder)
            result = rules.read_result(manifest["id"], manifest["file"]["sha256"], manifest["recommendedThreshold"])
            rules.need(result, "it has not been measured yet")
            rules.need(not (weak := rules.too_weak(result)), weak)
            manifest["file"]["url"] = address(folder / manifest["file"]["name"])
        except rules.Problem as problem:
            # One bad folder must not keep the others from being listed.
            print(f"left out {folder.name}: {problem}")
            continue
        page = f"https://github.com/{REPOSITORY}/tree/main/{git('rev-parse', '--show-prefix')}models/{folder.name}"
        words.append({"source": page, **manifest, "quality": quality(result, tests)})
    return sorted(words, key=lambda word: (word["displayName"].casefold(), word["id"]))


def table(words: list[dict]) -> str:
    rows = ["| Word | Language | Grade | Quiet | Noisy | False alarms | Real voices | Shared by | License |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for word in words:
        q, model_id = word["quality"], word["id"]
        share = ["–" if q[key] is None else f"{q[key]:.0%}" for key in ("quiet", "noisy")]
        real, who = q["realVoices"], word.get("contributor")
        rows.append(" | ".join([
            f"| **{word['displayName']}**<br>[`{model_id}`](models/{model_id})", word["language"], GRADES[q["grade"]], *share,
            f"{q['falseAlarms']} in {q['speechHours']:.1f} h",
            f"{real['heard']} of {real['said']}, {real['people']} {'person' if real['people'] == 1 else 'people'}" if real else "Not tested",
            f"[@{who}](https://github.com/{who})" if who else "–",
            f"[{word['license']['id']}]({word['license']['url']}) |",
        ]))
    return "\n".join(rows)


def main() -> None:
    words = entries()
    index = {"schemaVersion": 1, "words": words}
    rules.INDEX.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    page = rules.README.read_text(encoding="utf-8")
    before, rest = page.split(START)
    after = rest.split(END)[1]
    rules.README.write_text(f"{before}{START}\n{table(words)}\n{END}{after}", encoding="utf-8", newline="\n")
    print(f"{len(words)} models listed")


if __name__ == "__main__":
    sys.exit(main())
