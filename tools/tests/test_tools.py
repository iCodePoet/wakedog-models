"""Tries to get bad files past the checks. Needs onnx and onnxruntime, but no downloads."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check
import publish
import rules

F = TensorProto.FLOAT


def network(frames=16, nodes=None, tensors=None, out=(1, 1), opset=17, **extra):
    nodes = nodes or [
        helper.make_node("Flatten", ["x"], ["flat"]),
        helper.make_node("MatMul", ["flat", "w"], ["sum"]),
        helper.make_node("Sigmoid", ["sum"], ["score"]),
    ]
    tensors = tensors if tensors is not None else [numpy_helper.from_array(np.full((frames * 96, 1), 0.001, np.float32), "w")]
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", F, [1, frames, 96])],
        [helper.make_tensor_value_info("score", F, out)], tensors,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)
    for key, value in extra.items():
        setattr(model, key, value)
    return model.SerializeToString()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(rules, "ROOT", tmp_path)
    monkeypatch.setattr(rules, "MODELS", tmp_path / "models")
    monkeypatch.setattr(rules, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(rules, "README", tmp_path / "README.md")
    monkeypatch.setattr(rules, "INDEX", tmp_path / "index.json")
    path = tmp_path / "models" / "hey_test"
    path.mkdir(parents=True)
    put(path, network())
    return path


def put(folder, model: bytes, change=lambda manifest: None, tests=None):
    name = folder.name
    (folder / f"{name}.onnx").write_bytes(model)
    lic = rules.LICENSES["CC-BY-NC-SA-4.0"]
    manifest = {
        "schemaVersion": 1, "id": name, "displayName": "hey test", "language": "en", "pipeline": "openwakeword-v1",
        "file": {"name": f"{name}.onnx", "sha256": rules.sha256(folder / f"{name}.onnx"), "sizeBytes": len(model)},
        "recommendedThreshold": 0.5,
        "license": {"id": "CC-BY-NC-SA-4.0", "name": lic[0], "url": lic[1], "nonCommercial": lic[2]},
        "attribution": "Someone",
    }
    change(manifest)
    (folder / f"{name}.json").write_text(json.dumps(manifest))
    tests = tests or {"schemaVersion": 1, "madeWith": "a test", "realVoices": [], "everydaySound": []}
    (folder / f"{name}.tests.json").write_text(json.dumps(tests))


def refused(folder, message):
    with pytest.raises(rules.Problem, match=message):
        check.check_model(folder)


def test_accepts_a_good_model(folder):
    check.check_model(folder)


def test_models_in_this_repository_follow_the_rules():
    for path in rules.model_folders():
        rules.read_folder(path)


@pytest.mark.parametrize("change, message", [
    (lambda m: m.update(id="other"), "same as the folder name"),
    (lambda m: m.update(displayName="hey | <b>test</b>"), "may only have letters"),
    (lambda m: m.update(displayName="hey \u202etest"), "invisible"),
    (lambda m: m.update(displayName="x" * 41), "longer than"),
    (lambda m: m.update(displayName=5), "must be text"),
    (lambda m: m.update(attribution="me@example.com"), "email address"),
    (lambda m: m.update(attribution="/home/me/model"), "folder on your computer"),
    (lambda m: m.update(recommendedThreshold=float("nan")), "recommendedThreshold"),
    (lambda m: m.update(recommendedThreshold=True), "recommendedThreshold"),
    (lambda m: m.update(language="Korean"), "language"),
    (lambda m: m.update(source="javascript:alert(1)"), "https"),
    (lambda m: m.update(contributor="@octocat"), "GitHub name"),
    (lambda m: m.update(contributor="a](https://example.com)"), "GitHub name"),
    (lambda m: m.update(contributor=None), "GitHub name"),
    (lambda m: m.update(extra=1), "don't belong"),
    (lambda m: m.pop("license"), "missing license"),
    (lambda m: m["license"].update(id="Mine"), "license.id"),
    (lambda m: m["license"].update(nonCommercial=False), "must be exactly"),
    (lambda m: m["file"].update(sha256="0" * 64), "does not match"),
    (lambda m: m["file"].update(url="https://example.com/x.onnx"), "don't belong"),
])
def test_refuses_a_bad_manifest(folder, change, message):
    put(folder, network(), change)
    refused(folder, message)


@pytest.mark.parametrize("row, message", [
    ({"people": 1, "said": 5, "heard": 6}, "heard"),
    ({"people": 0, "said": 5, "heard": 5}, "people"),
    ({"people": 1, "said": 5, "heard": 4.5}, "heard"),
])
def test_refuses_impossible_test_results(folder, row, message):
    row = {"threshold": 0.5, "device": "phone", "place": "home", **row}
    put(folder, network(), tests={"schemaVersion": 1, "madeWith": "x", "realVoices": [row], "everydaySound": []})
    refused(folder, message)


def test_refuses_other_files_links_and_taken_names(folder):
    (folder / "voice.wav").write_bytes(b"")
    refused(folder, "Not allowed: voice.wav")
    (folder / "voice.wav").unlink()
    (folder / "hey_test.onnx").rename(folder.parent.parent / "real.onnx")
    (folder / "hey_test.onnx").symlink_to(folder.parent.parent / "real.onnx")
    refused(folder, "links")
    shutil.move(folder, folder.with_name("alexa"))
    refused(folder.with_name("alexa"), "taken")


def test_refuses_the_same_field_twice(folder):
    path = folder / "hey_test.json"
    path.write_text(path.read_text().replace('{"schemaVersion": 1', '{"schemaVersion": 2, "schemaVersion": 1', 1))
    refused(folder, "same field twice")


def external():
    tensor = TensorProto(name="w", data_type=F, dims=[1536, 1], data_location=TensorProto.EXTERNAL)
    tensor.external_data.add(key="location", value="../../../../etc/passwd")
    return network(tensors=[tensor])


def hidden_loop():
    """A Loop inside a branch of an If."""
    done = helper.make_tensor_value_info("done", TensorProto.BOOL, [])
    body = helper.make_graph([helper.make_node("Identity", ["go"], ["done"])], "body", [
        helper.make_tensor_value_info("i", TensorProto.INT64, []), helper.make_tensor_value_info("go", TensorProto.BOOL, []),
    ], [done])
    score = helper.make_tensor_value_info("s", F, [1, 1])
    fine = helper.make_node("Constant", [], ["s"], value=numpy_helper.from_array(np.zeros((1, 1), np.float32)))
    looping = helper.make_graph([helper.make_node("Loop", ["", "yes"], [], body=body), fine], "a", [], [score])
    return network(nodes=[helper.make_node("If", ["yes"], ["score"], then_branch=looping, else_branch=helper.make_graph([fine], "b", [], [score]))],
                   tensors=[numpy_helper.from_array(np.array(True), "yes")])


def huge_memory():
    side = numpy_helper.from_array(np.zeros((40_000, 1), np.float32), "a")
    other = numpy_helper.from_array(np.zeros((1, 40_000), np.float32), "b")
    return network(tensors=[side, other], nodes=[
        helper.make_node("Add", ["a", "b"], ["big"]),
        helper.make_node("ReduceMax", ["x"], ["top"]),
        helper.make_node("Add", ["big", "top"], ["more"]),
        helper.make_node("ReduceMax", ["more"], ["score"], keepdims=0),
    ], out=())


@pytest.mark.parametrize("model, message", [
    (lambda: b"not a model", "not a valid ONNX file"),
    (external, "not a valid ONNX file|another file"),
    (hidden_loop, "Loop"),
    (huge_memory, "too much memory|takes"),
    (lambda: network(producer_name="/Users/someone/project"), "folder on your computer"),
    (lambda: network(doc_string="made by a@example.org"), "email"),
    (lambda: network(frames=300), "fixed N from 1 to 256"),
    (lambda: network(nodes=[helper.make_node("Flatten", ["x"], ["f"]), helper.make_node("MatMul", ["f", "w"], ["score"])]), "from 0 to 1"),
    (lambda: network(nodes=[helper.make_node("Sigmoid", ["x"], ["score"])], tensors=[], out=(1, 16, 96)), "single score"),
    (lambda: network() + b"\0" * rules.MAX_MODEL_BYTES, "limit"),
])
def test_refuses_a_bad_model(folder, model, message):
    put(folder, model())
    refused(folder, message)


def result(folder, **change):
    manifest = json.loads((folder / "hey_test.json").read_text())
    value = {
        "schemaVersion": 1, "test": rules.TEST_VERSION, "sha256": manifest["file"]["sha256"], "threshold": 0.5, "clips": 200,
        "quiet": 0.95, "noisy": 0.8, "falseAlarms": 0, "speechHours": 3.1, "speechLanguages": ["en"], **change,
    }
    rules.RESULTS.mkdir(exist_ok=True)
    (rules.RESULTS / "hey_test.json").write_text(json.dumps(value))
    return value


@pytest.mark.parametrize("change, expected", [
    ({}, "good"),
    ({"noisy": 0.7}, "fair"),
    ({"falseAlarms": 3}, "fair"),
    ({"falseAlarms": 4}, "experimental"),
    ({"quiet": 0.6}, "experimental"),
    ({"quiet": None, "noisy": None}, "unmeasured"),
])
def test_grades(folder, change, expected):
    assert rules.grade(result(folder, **change)) == expected


def commit(root):
    for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *args], cwd=root, check=True)


def test_publishes_only_what_was_measured_and_good_enough(folder):
    rules.README.write_text(f"top\n{publish.START}\n{publish.END}\nbottom\n")
    commit(rules.ROOT)

    def listed():
        publish.main()
        return json.loads(rules.INDEX.read_text())["words"]

    assert listed() == []
    result(folder)
    [word] = listed()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=rules.ROOT, capture_output=True, text=True).stdout.strip()
    assert word["file"]["url"].endswith(f"/{head}/models/hey_test/hey_test.onnx")
    assert word["quality"]["grade"] == "good" and word["quality"]["realVoices"] is None
    page = rules.README.read_text()
    assert page.startswith("top\n") and page.endswith("\nbottom\n") and "Not tested" in page
    result(folder, quiet=0.4)
    assert listed() == []
    result(folder, sha256="0" * 64)
    assert listed() == []
    result(folder, quiet="<script>")
    assert listed() == []


def test_addresses_also_work_when_the_collection_is_a_folder_of_another_repository(folder, monkeypatch):
    top = rules.ROOT
    monkeypatch.setattr(rules, "ROOT", top / "community")
    moved = top / "community" / "models" / "hey_test"
    shutil.move(folder.parent, moved.parent)
    commit(top)
    assert publish.address(moved / "hey_test.onnx").endswith("/community/models/hey_test/hey_test.onnx")
