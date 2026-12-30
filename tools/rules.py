"""The files of a model folder and what may be in them. Standard library only."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS, RESULTS = ROOT / "models", ROOT / "results"
README, INDEX = ROOT / "README.md", ROOT / "index.json"

MAX_MODEL_BYTES = 5_000_000
MAX_JSON_BYTES = 20_000

# Words the apps already offer, and names that Windows cannot use for a file.
RESERVED = {"hey_jarvis", "alexa", "hey_mycroft", "hey_rhasspy"}
RESERVED |= {"con", "prn", "aux", "nul"} | {f"{port}{n}" for port in ("com", "lpt") for n in range(10)}

_CC = "https://creativecommons.org/licenses/{}/4.0/"
LICENSES = {  # id: (name, address, non-commercial)
    "CC-BY-NC-SA-4.0": ("Creative Commons Attribution-NonCommercial-ShareAlike 4.0", _CC.format("by-nc-sa"), True),
    "CC-BY-NC-4.0": ("Creative Commons Attribution-NonCommercial 4.0", _CC.format("by-nc"), True),
    "CC-BY-SA-4.0": ("Creative Commons Attribution-ShareAlike 4.0", _CC.format("by-sa"), False),
    "CC-BY-4.0": ("Creative Commons Attribution 4.0", _CC.format("by"), False),
    "CC0-1.0": ("Creative Commons Zero 1.0", "https://creativecommons.org/publicdomain/zero/1.0/", False),
    "Apache-2.0": ("Apache License 2.0", "https://www.apache.org/licenses/LICENSE-2.0", False),
    "MIT": ("MIT License", "https://opensource.org/license/mit", False),
}

PRIVATE = [
    (re.compile(r"(/home/|/Users/|[A-Za-z]:\\+Users\\+)\w"), "a folder on your computer"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"), "an email address"),
]


class Problem(Exception):
    """Something the contributor has to fix. The message says what."""


def need(condition, message: str) -> None:
    if not condition:
        raise Problem(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_number(value, low: float, high: float) -> bool:
    return type(value) in (int, float) and low <= value <= high  # NaN fails both comparisons.


def is_count(value, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def no_private(text: str, where: str) -> None:
    for pattern, what in PRIVATE:
        need(not pattern.search(text), f"{where} contains {what}. Remove it, since everything here is public")


def text(value, where: str, longest: int) -> str:
    need(isinstance(value, str) and value.strip() == value and value, f"{where} must be text without spaces around it")
    need(len(value) <= longest, f"{where} is longer than {longest} characters")
    # Control characters can hide or reorder what people see.
    need(not any(unicodedata.category(c) in ("Cc", "Cf", "Cs", "Co", "Cn") for c in value), f"{where} has invisible characters")
    no_private(value, where)
    return value


def fields(value, where: str, required: set, optional: set = frozenset()) -> dict:
    need(isinstance(value, dict), f"{where} must be an object")
    missing, unknown = required - value.keys(), value.keys() - required - optional
    need(not missing, f"{where} is missing {', '.join(sorted(missing))}")
    need(not unknown, f"{where} has fields that don't belong there: {', '.join(sorted(unknown))}")
    return value


def read_json(path: Path) -> dict:
    need(path.stat().st_size <= MAX_JSON_BYTES, f"{path.name} is larger than {MAX_JSON_BYTES:,} bytes")

    def once(pairs):
        need(len({key for key, _ in pairs}) == len(pairs), f"{path.name} has the same field twice")
        return dict(pairs)

    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=once)
    except (ValueError, RecursionError) as error:
        raise Problem(f"{path.name} is not valid JSON: {error}") from None


def read_manifest(folder: Path) -> dict:
    """models/<id>/<id>.json, the manifest from WakeDog's spec with stricter rules for sharing."""
    name = f"{folder.name}.json"
    m = fields(read_json(folder / name), name, {
        "schemaVersion", "id", "displayName", "language", "pipeline", "file", "recommendedThreshold", "license", "attribution",
    }, {"source", "contributor"})
    need(m["schemaVersion"] == 1 and m["pipeline"] == "openwakeword-v1", f"{name}: schemaVersion must be 1 and pipeline openwakeword-v1")
    need(m["id"] == folder.name, f"{name}: id must be the same as the folder name, {folder.name}")
    shown = text(m["displayName"], "displayName", 40)
    need(all(unicodedata.category(c)[0] in "LMN" or c in " '’-.,!?" for c in shown), "displayName may only have letters, digits, spaces and ' - . , ! ?")
    need(isinstance(m["language"], str) and re.fullmatch(r"[a-z]{2,3}(-[A-Z]{2})?", m["language"]), "language must be a code such as en, ko or pt-BR")
    need(is_number(m["recommendedThreshold"], 0.05, 0.99), "recommendedThreshold must be from 0.05 to 0.99")
    text(m["attribution"], "attribution", 500)
    if "contributor" in m:
        need(isinstance(m["contributor"], str) and re.fullmatch(r"[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}", m["contributor"]),
             "contributor must be your GitHub name without the @. Leave the line out to stay unnamed")
    if "source" in m:
        need(re.fullmatch(r"https://[^\s<>\"]{1,300}", text(m["source"], "source", 308)), "source must be an https address")

    file, model = fields(m["file"], "file", {"name", "sha256", "sizeBytes"}), folder / f"{folder.name}.onnx"
    need(file["name"] == model.name, f"file.name must be {model.name}")
    need(file["sizeBytes"] == model.stat().st_size and file["sha256"] == sha256(model),
         f"file.sha256 or file.sizeBytes does not match {model.name}. Were both files made in the same run?")

    lic = fields(m["license"], "license", {"id", "name", "url", "nonCommercial"})
    need(isinstance(lic["id"], str) and lic["id"] in LICENSES, f"license.id must be one of {', '.join(LICENSES)}")
    need((lic["name"], lic["url"], lic["nonCommercial"]) == LICENSES[lic["id"]],
         f"for {lic['id']}, the license must be exactly {json.dumps(dict(zip(('name', 'url', 'nonCommercial'), LICENSES[lic['id']])))}")
    return m


def read_tests(folder: Path) -> dict:
    """models/<id>/<id>.tests.json, what the contributor tried with real people and real sound."""
    name = f"{folder.name}.tests.json"
    t = fields(read_json(folder / name), name, {"schemaVersion", "madeWith", "realVoices", "everydaySound"}, {"notes"})
    need(t["schemaVersion"] == 1, f"{name}: schemaVersion must be 1")
    text(t["madeWith"], "madeWith", 300)
    if "notes" in t:
        text(t["notes"], "notes", 1000)
    for key in ("realVoices", "everydaySound"):
        need(isinstance(t[key], list) and len(t[key]) <= 20, f"{key} must be a list of at most 20 tests. Leave it empty if you did none")
    for i, row in enumerate(t["realVoices"]):
        where = f"realVoices[{i}]"
        fields(row, where, {"people", "said", "heard", "threshold", "device", "place"})
        need(is_count(row["people"], 1, 10_000), f"{where}.people must be a whole number from 1")
        need(is_count(row["said"], 1, 1_000_000), f"{where}.said must be a whole number from 1")
        need(is_count(row["heard"], 0, row["said"]), f"{where}.heard must be a whole number up to said")
        need(is_number(row["threshold"], 0.05, 0.99), f"{where}.threshold must be from 0.05 to 0.99")
        text(row["device"], f"{where}.device", 100)
        text(row["place"], f"{where}.place", 200)
    for i, row in enumerate(t["everydaySound"]):
        where = f"everydaySound[{i}]"
        fields(row, where, {"hours", "falseAlarms", "threshold", "sound"})
        need(is_number(row["hours"], 0.1, 100_000), f"{where}.hours must be at least 0.1")
        need(is_count(row["falseAlarms"], 0, 1_000_000), f"{where}.falseAlarms must be a whole number")
        need(is_number(row["threshold"], 0.05, 0.99), f"{where}.threshold must be from 0.05 to 0.99")
        text(row["sound"], f"{where}.sound", 200)
    return t


def read_folder(folder: Path) -> tuple[dict, dict]:
    """Checks everything that can be checked without opening the model."""
    name = folder.name
    need(folder.is_dir() and not folder.is_symlink(), f"models/ may only contain folders, but {name} is not one")
    need(re.fullmatch(r"[a-z0-9_]{1,64}", name), f"the folder name {name!r} may only have a-z, 0-9 and _, up to 64 characters")
    need(name not in RESERVED, f"the name {name} is taken. Choose another, such as {name}_2")
    expected = {f"{name}.onnx", f"{name}.json", f"{name}.tests.json"}
    found = {path.name for path in folder.iterdir()}
    need(found == expected, f"the folder must contain exactly {', '.join(sorted(expected))}. "
         f"Missing: {', '.join(sorted(expected - found)) or 'none'}. Not allowed: {', '.join(sorted(found - expected)) or 'none'}")
    need(all(path.is_file() and not path.is_symlink() for path in folder.iterdir()), "links and folders are not allowed inside a model folder")
    size = (folder / f"{name}.onnx").stat().st_size
    need(size <= MAX_MODEL_BYTES, f"{name}.onnx is {size:,} bytes. The limit is {MAX_MODEL_BYTES:,}")
    return read_manifest(folder), read_tests(folder)


def model_folders() -> list[Path]:
    return sorted(MODELS.iterdir()) if MODELS.is_dir() else []


# What measure.py writes to results/<id>.json. publish.py reads it back and trusts nothing in it.
def read_result(model_id: str, digest: str, threshold: float) -> dict | None:
    """The measurement of exactly this model at this threshold, or None if there is none yet."""
    path = RESULTS / f"{model_id}.json"
    if not path.is_file() or path.is_symlink():
        return None
    r = fields(read_json(path), path.name, {
        "schemaVersion", "test", "sha256", "threshold", "clips", "quiet", "noisy", "falseAlarms", "speechHours", "speechLanguages",
    })
    need(r["schemaVersion"] == 1 and type(r["test"]) is int, f"{path.name}: unknown version")
    if r["sha256"] != digest or r["threshold"] != threshold or r["test"] != TEST_VERSION:
        return None
    need(is_count(r["clips"], 0, 100_000), f"{path.name}: clips")
    for key in ("quiet", "noisy"):
        need(r[key] is None or is_number(r[key], 0, 1), f"{path.name}: {key}")
    need(is_count(r["falseAlarms"], 0, 1_000_000) and is_number(r["speechHours"], 0.1, 1000), f"{path.name}: falseAlarms")
    need(isinstance(r["speechLanguages"], list) and all(isinstance(x, str) and re.fullmatch("[a-z]{2,3}", x) for x in r["speechLanguages"]),
         f"{path.name}: speechLanguages")
    return r


# Raise this when measure.py changes in a way that changes the numbers. Every model is then measured again.
TEST_VERSION = 1


def grade(result: dict) -> str:
    """One word for people who don't want to read numbers. README.md explains the limits."""
    if result["quiet"] is None:
        return "unmeasured"
    alarms = result["falseAlarms"] / result["speechHours"]
    if result["quiet"] >= 0.9 and result["noisy"] >= 0.75 and alarms <= 0.5:
        return "good"
    if result["quiet"] >= 0.75 and result["noisy"] >= 0.6 and alarms <= 1:
        return "fair"
    return "experimental"


def too_weak(result: dict) -> str | None:
    """Why the model should not be merged, if so."""
    if result["quiet"] is not None and result["quiet"] < 0.5:
        return f"it heard the word in only {result['quiet']:.0%} of the quiet recordings (at least 50% is needed)"
    if result["falseAlarms"] / result["speechHours"] > 3:
        return f"it had {result['falseAlarms']} false alarms in {result['speechHours']} hours of speech (at most 3 per hour are allowed)"
    return None
