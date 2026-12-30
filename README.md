# WakeDog models

[![Checks](https://github.com/iCodePoet/wakedog-models/actions/workflows/models.yml/badge.svg?branch=main)](https://github.com/iCodePoet/wakedog-models/actions/workflows/models.yml?query=branch%3Amain)
[![Words](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FiCodePoet%2Fwakedog-models%2Fmain%2Findex.json&query=%24.words.length&label=words&color=blue)](#words)
[![Pull requests welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](CONTRIBUTING.md)

**Wake words that people made and shared.** Pick one below, [add your own](CONTRIBUTING.md), or [ask for a word](https://github.com/iCodePoet/wakedog-models/issues/new?template=request.yml).

These are models for [WakeDog](https://github.com/iCodePoet/wakedog), an app that waits for a word you choose, on Android, macOS, Windows and Linux. They also work in anything else that runs [openWakeWord](https://github.com/dscripka/openWakeWord) models in ONNX format.

## Words

<!-- models:start -->
| Word | Language | Grade | Quiet | Noisy | False alarms | Real voices | Shared by | License |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **hey claude**<br>[`hey_claude`](models/hey_claude) | en | 🟡 Fair | 84% | 70% | 1 in 1.8 h | Not tested | [@iCodePoet](https://github.com/iCodePoet) | [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| **헤이 클로드**<br>[`hey_claude_ko`](models/hey_claude_ko) | ko | 🟢 Good | 93% | 85% | 1 in 3.1 h | Not tested | [@iCodePoet](https://github.com/iCodePoet) | [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
<!-- models:end -->

To use one, open its folder, download the `.onnx` file, and import it in the app. Set the word's sensitivity to the `recommendedThreshold` in the `.json` file next to it.

## Should you use this model?

**The grade** sums up the measured columns:

| Grade | Heard, quiet | Heard, noisy | False alarms while people talk |
| --- | --- | --- | --- |
| 🟢 Good | at least 90% | at least 75% | at most 1 in 2 hours |
| 🟡 Fair | at least 75% | at least 60% | at most 1 per hour |
| 🧪 Experimental | less than that | | |
| ⚪ Not measured | The test voices don't speak this language, so go by the real voices column | | |

**Quiet, Noisy and False alarms** are measured by this repository, in the same way for every model, so you can compare them:

- *Quiet* and *Noisy*: how often it heard the word, said 200 times by 60 synthetic voices, made from two that WakeDog's training tool never trains on. *Noisy* adds noise, music, other people talking, echo and different microphones.
- *False alarms*: how often it went off by mistake while real people read sentences aloud (the test part of [FLEURS](https://arxiv.org/abs/2205.12446)), in the word's language and in English.

**Real voices** is what the person who shared the model reports. Nobody has checked it. The `.tests.json` file in the model's folder says how they tested.

What the numbers can't tell you:

- **Synthetic voices are not people.** A model can do well here and still miss you, especially from across a room.
- **A few hours of speech is not a day at home.** "0 in 3 hours" does not mean never. Television, music and similar words can still set it off.
- **Your own test counts most.** Say the word 20 times from where you would normally say it, then leave the app listening for an evening. [Tell others how it went](https://github.com/iCodePoet/wakedog-models/issues/new?template=how-it-works.yml).

## Safety

Every model is checked automatically before it is listed: it has to be a single small file with ordinary neural network operations, it can't refer to other files, and it is run with limits on time and memory. A person looks at every addition. This lowers the risk, but it is not a guarantee.

## Licenses

Each model has its own license, shown in the table and in its folder. Some are for non-commercial use only, so check before you use one in a product. Every model also needs two shared models. Those that [come with WakeDog](https://github.com/iCodePoet/wakedog/blob/main/spec/models/README.md) are under Apache 2.0. openWakeWord lists its own as CC BY-NC-SA 4.0. The scripts in this repository are under the [Apache License 2.0](LICENSE).

The names say what a model listens for, and nothing more. The models are not made, approved or endorsed by the owners of any product or company whose name they contain. If you own a name, a voice or data used here and want a model removed, [open an issue](https://github.com/iCodePoet/wakedog-models/issues/new?template=remove.yml).

## For developers

[`index.json`](index.json) lists every model with its manifest, download address, SHA-256 and test results. The addresses contain a commit, so the file behind one never changes. Always compare the SHA-256 after downloading.

```
https://raw.githubusercontent.com/iCodePoet/wakedog-models/main/index.json
```

The manifest is described in [WakeDog's spec](https://github.com/iCodePoet/wakedog/blob/main/spec/README.md#model-manifest). `contributor` is the GitHub name of the person who shared the model, if they wanted it shown. This list adds `quality`:

| Field | Meaning |
| --- | --- |
| `grade` | `good`, `fair`, `experimental` or `unmeasured` |
| `quiet`, `noisy` | Share of recordings heard, from 0 to 1, or `null` if not measured |
| `falseAlarms`, `speechHours` | False alarms in that many hours of speech |
| `realVoices` | `people`, `said` and `heard`, as reported by the contributor, or `null` |

## Contributors

Thank you to everyone who has shared a wake word, tested one with their own voice or worked on [WakeDog](https://github.com/iCodePoet/wakedog):

<!-- contributors:start -->
<a href="https://github.com/iCodePoet"><img src="https://avatars.githubusercontent.com/u/29420674?s=128&amp;v=4" width="64" height="64" alt="iCodePoet" title="iCodePoet"></a>
<a href="https://github.com/iCodePoet/wakedog/blob/main/CONTRIBUTING.md"><img src="https://raw.githubusercontent.com/iCodePoet/wakedog/main/assets/contributors/you.svg" width="64" height="64" alt="You?" title="You?"></a>
<!-- contributors:end -->
