"""Measures how well models hear their word, with the same test for everyone.

    python tools/measure.py hey_claude    one model
    python tools/measure.py               every model that has not been measured yet

It needs a copy of https://github.com/iCodePoet/wakedog next to this repository, or in the folder that
the WAKEDOG environment variable names. It uses the synthetic voices of WakeDog's training tool that
training never uses, and recordings of real people reading sentences (the test part of FLEURS).
"""

import argparse
import csv
import json
import os
import sys
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import rules

sys.path.insert(0, str(Path(os.environ.get("WAKEDOG", rules.ROOT.parent / "wakedog")) / "training"))
from wakedog_train import augment, features, sources, voices  # noqa: E402

CLIPS = 200
VOICES = 60
# As in the apps: after a detection, the same word is ignored for 2 seconds.
COOLDOWN = 2 * 16_000 // features.CHUNK

_state = {}


def test_speech(language: str) -> list[sources.Utterance]:
    """The test part of FLEURS. Unpacked while it downloads, so that the rest takes up no space."""
    locale = sources.FLEURS_LOCALES[language]
    root = sources.cache_dir() / "fleurs-test"
    folder = root / locale
    if not (folder / ".complete").exists():
        url = sources.FLEURS_URL.format(locale)
        print(f"  downloading about 2 GB: {url}", flush=True)
        root.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                if member.name.startswith(f"{locale}/audio/test/") or member.name == f"{locale}/test.tsv":
                    tar.extract(member, root, filter="data")
        (folder / ".complete").touch()
    with open(folder / "test.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    found = [sources.Utterance(folder / "audio" / "test" / row[1], row[3]) for row in rows]
    return sorted({u.path: u for u in found if u.path.exists()}.values(), key=lambda u: u.path.name)


def _open(base: dict, model: str, talkers: list) -> None:
    _state["features"] = features.Features(base)
    _state["model"] = features.session(model)
    _state["noises"] = sources.noise_clips()
    _state["talkers"] = [sources.read_wav(path) for path in talkers]


def _score(audio: np.ndarray) -> np.ndarray:
    return features.score(_state["model"], _state["features"](features.to_pcm(audio)))


def _said(job) -> tuple[float, float]:
    """The best score for one recording of the word, in a quiet room and in all sorts of places."""
    clip, index = job
    # Enough silence before it to fill the model's input, and some after it for a late detection.
    audio = np.pad(clip, (3 * 16_000, 16_000))
    best = []
    for clean in (1, 0):
        rng = np.random.default_rng([rules.TEST_VERSION, clean, index])

        def noise(length: int) -> np.ndarray:
            def talker(n: int) -> np.ndarray:
                return augment.fit(_state["talkers"][rng.integers(len(_state["talkers"]))], n, rng)
            return augment.background(length, _state["noises"], talker, rng)

        best.append(float(_score(augment.scene(audio, noise, rng, clean=clean)).max()))
    return best[0], best[1]


def _heard_in_speech(job) -> tuple[int, float]:
    """False alarms in one recording of ordinary speech, and its length in seconds."""
    path, threshold = job
    audio = sources.read_wav(path)
    count, wait = 0, 0
    for score in _score(np.pad(audio, (3 * 16_000, 8_000))):
        wait -= 1
        if score >= threshold and wait <= 0:
            count, wait = count + 1, COOLDOWN
    return count, len(audio) / 16_000


def speak(phrase: str, language: str) -> list[np.ndarray]:
    folder = sources.tts_dir()
    work = sources.cache_dir() / "voices"
    work.mkdir(parents=True, exist_ok=True)
    file = work / f"measure-{rules.TEST_VERSION}.bin"
    rng = np.random.default_rng(rules.TEST_VERSION)
    voices.make_voices(folder / "voice.bin", file, VOICES, True, rng)
    lines = voices.make_lines([phrase] * CLIPS, language, VOICES, 0, rng)
    clips = [clip for clip in voices.speak(lines, folder, file, lambda items, total: items) if len(clip) > 1600]
    # The voice now and then skips or repeats words, which shows as an odd length.
    middle = np.median([len(clip) for clip in clips])
    return [clip for clip in clips if 0.5 * middle < len(clip) < 1.9 * middle]


def measure(manifest: dict, model: Path) -> dict:
    phrase, language = manifest["displayName"], manifest["language"].split("-")[0]
    threshold = manifest["recommendedThreshold"]
    spoken = language in sources.FLEURS_LOCALES
    languages = [language, "en"] if spoken and language != "en" else ["en"]
    word = sources.normalize_text(phrase)
    speech = [u.path for name in languages for u in test_speech(name) if word not in sources.normalize_text(u.text)]
    clips = speak(phrase, language) if spoken else []
    # Downloaded here, before several processes want them at the same time.
    base = sources.base_models()
    sources.noise_clips()
    talkers = speech[:: max(1, len(speech) // 60)]
    with ProcessPoolExecutor(os.cpu_count() or 1, get_context("spawn"), _open, (base, str(model), talkers)) as pool:
        said = list(pool.map(_said, [(clip, i) for i, clip in enumerate(clips)], chunksize=4))
        heard = list(pool.map(_heard_in_speech, [(path, threshold) for path in speech], chunksize=4))
    return {
        "schemaVersion": 1,
        "test": rules.TEST_VERSION,
        "sha256": manifest["file"]["sha256"],
        "threshold": threshold,
        "clips": len(clips),
        "quiet": round(sum(q >= threshold for q, _ in said) / len(said), 3) if said else None,
        "noisy": round(sum(n >= threshold for _, n in said) / len(said), 3) if said else None,
        "falseAlarms": sum(count for count, _ in heard),
        "speechHours": round(sum(seconds for _, seconds in heard) / 3600, 2),
        "speechLanguages": languages,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", help="folders in models/ (default: those without a current measurement)")
    parser.add_argument("--allow-weak", action="store_true", help="succeed even if a model is not good enough")
    args = parser.parse_args()
    rules.RESULTS.mkdir(exist_ok=True)
    report, failed = [], False
    for folder in [rules.MODELS / model_id for model_id in args.ids] or rules.model_folders():
        manifest, _ = rules.read_folder(folder)
        key = manifest["id"], manifest["file"]["sha256"], manifest["recommendedThreshold"]
        if not args.ids and rules.read_result(*key):
            continue
        print(f"Measuring {folder.name}", flush=True)
        result = measure(manifest, folder / manifest["file"]["name"])
        target = rules.RESULTS / f"{folder.name}.json"
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
        problem = rules.too_weak(result)
        failed |= bool(problem)
        report.append(summary(manifest, result, problem))
        print(report[-1], flush=True)
    if report and (page := os.environ.get("GITHUB_STEP_SUMMARY")):
        with open(page, "a", encoding="utf-8") as f:
            f.write("\n".join(report))
    return failed and not args.allow_weak


def summary(manifest: dict, r: dict, problem: str | None) -> str:
    def share(value) -> str:
        return "not measured, since the test voices don't speak this language" if value is None else f"{value:.0%} of {r['clips']}"

    return f"""
### {manifest['displayName']} (`{manifest['id']}`): {'not good enough' if problem else rules.grade(r)}

| Test | Result |
| --- | --- |
| Heard in a quiet room (synthetic voices) | {share(r['quiet'])} |
| Heard with noise (synthetic voices) | {share(r['noisy'])} |
| False alarms while real people talk ({', '.join(r['speechLanguages'])}) | {r['falseAlarms']} in {r['speechHours']} hours |
{f'{chr(10)}**Can not be added yet:** {problem}.{chr(10)}' if problem else ''}"""


if __name__ == "__main__":
    sys.exit(main())
