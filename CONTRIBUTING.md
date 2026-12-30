# Share a wake word

You need a trained model and a GitHub account. Everything can be done in the browser.

No model? [Ask for a word](https://github.com/iCodePoet/wakedog-models/issues/new?template=request.yml), or [say one of the shared words 20 times](https://github.com/iCodePoet/wakedog-models/issues/new?template=how-it-works.yml) and tell others how often it was heard. That helps just as much.

## 1. Make the model

Use [WakeDog's training tool](https://github.com/iCodePoet/wakedog/tree/main/training). You type a word and get `<id>.onnx` and `<id>.json`. Models made with openWakeWord's own training work too, if you write the `.json` file yourself.

Choose an id that says the word and, if it isn't English, the language, such as `hey_claude_ko`. If the id is taken, add a number: `hey_claude_ko_2`.

## 2. Try it

Import the `.onnx` file in the app, then:

- **Say the word** at least 20 times from where you would normally say it, and count how often the app hears it. Ask others to try as well.
- **Leave it listening** for a few hours with people talking or the television on, and count the false alarms.

People use these numbers to decide whether a model is worth trying, so write down what happened, not what you hoped for. A model that hears 14 of 20 is still welcome. If you haven't tested with real voices, say so by leaving the lists empty. The table then shows "Not tested".

## 3. Write down the results

Save this as `<id>.tests.json` and change it to what you did:

```json
{
  "schemaVersion": 1,
  "madeWith": "WakeDog training tool, default settings",
  "realVoices": [
    { "people": 2, "said": 40, "heard": 35, "threshold": 0.5, "device": "Pixel 8", "place": "Living room, 2 m away" }
  ],
  "everydaySound": [
    { "hours": 4, "falseAlarms": 1, "threshold": 0.5, "sound": "TV news in Korean" }
  ],
  "notes": "Often misses whispering."
}
```

| Field | What to write |
| --- | --- |
| `madeWith` | The tool and the settings you changed. If you used other voices or recordings, name them and their licenses |
| `realVoices` | One entry for each test. `said` and `heard` are totals for all `people` together. Empty (`[]`) if you did none |
| `everydaySound` | One entry for each test. Empty (`[]`) if you did none |
| `threshold` | The sensitivity set in the app during the test |
| `notes` | Optional. Anything that helps others decide |

You don't have to measure anything else. The automatic test measures every model with the same voices and recordings and puts its numbers next to yours.

## 4. Add your name, if you like

To be shown as the person who shared the model, add your GitHub name to `<id>.json`. Mind the comma after the line before it:

```json
  "attribution": "Trained with WakeDog. …",
  "contributor": "octocat"
```

The table, the list in the apps and the [contributors](README.md#contributors) then show it. Without that line, no name is shown there. Your GitHub name stays visible in the pull request either way.

## 5. Send it

Put the three files in one folder named after the id:

```
models/hey_claude_ko/hey_claude_ko.onnx
models/hey_claude_ko/hey_claude_ko.json
models/hey_claude_ko/hey_claude_ko.tests.json
```

Drag the folder onto [this upload page](https://github.com/iCodePoet/wakedog-models/upload/main/models) and choose **Propose changes**. GitHub makes a copy of the repository for you and opens a pull request.

The checks start once a maintainer allows them. They take about 10 minutes and show the measured numbers. After the pull request is merged, the model appears in the list by itself. Leave `index.json`, `results/` and the table in the README alone.

## Rules

- **Only share what you may share.** You made the model, or its license allows sharing. The voices and recordings it was trained on allow it too. WakeDog's training tool marks its models as Apache 2.0. Models that it marked CC BY-NC-SA 4.0 keep that license: train again to get one under Apache 2.0.
- **No voices without consent.** Don't train on recordings of people who didn't agree to it, and don't upload recordings here.
- **Names.** You can use a product's name if that is the word people say. Don't suggest that its owner made or approved the model. Add "Unofficial model, not affiliated with …" to `attribution`.
- **No insults, slurs or sexual words,** and no everyday words or names meant to set off other people's devices.
- **Nothing private.** Everything here is public for good, including your GitHub name. The checks refuse email addresses and folder paths in the files.
- **Only your own name.** `contributor` has to be the GitHub account that sends the pull request.
- **Good enough to be useful.** At least 50% heard in the quiet test, and at most 3 false alarms per hour.
- **One model for each pull request.** To replace a model, use the same id. Only the person who shared it or a maintainer can do that. Otherwise add yours under a new id.

By sending a model, you agree to share it under the license in its manifest. Changes to the scripts and documents are under the [Apache License 2.0](LICENSE).

## Running the checks yourself

This is optional. It needs Python 3.11 or newer on Linux or macOS.

```sh
git clone https://github.com/iCodePoet/wakedog
git clone https://github.com/iCodePoet/wakedog-models
cd wakedog-models
python -m venv .venv && . .venv/bin/activate
pip install -r tools/requirements.txt
python tools/check.py hey_claude_ko       # a few seconds
python tools/measure.py hey_claude_ko     # downloads about 4 GB the first time
```

## For maintainers

The checks can't judge these, so look at them before merging:

1. The pull request only adds or changes one folder in `models/`. A change to `tools/` or `.github/` belongs in its own pull request, because it can switch the checks off.
2. The word, the name and the attribution follow the rules above.
3. A replacement comes from the person who shared the model.
4. `contributor`, if there is one, is the person who opened the pull request.
5. The measured numbers are in the summary of the "Measure new models" check, and the reported ones are believable next to them.

To take a model down, delete its folder. It leaves the list a few minutes later. The file stays in the Git history, so for a legal request, ask GitHub Support to remove it there too.

To thank someone for an issue, such as a test with real voices, give it the label `thanks`. Their picture appears in both READMEs, unless they left the box in the form empty.
