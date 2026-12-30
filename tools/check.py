"""Checks the files in models/ without needing any test audio.

    python tools/check.py               every model
    python tools/check.py hey_claude    one model
"""

import argparse
import re
import resource
import subprocess
import sys
from pathlib import Path

import rules
from rules import Problem, need

MAX_FRAMES = 256
# Enough for the usual wake word networks. Operators that repeat work or make their output as large
# as they like are left out, since these files run all day on other people's phones.
OPERATORS = set("""
Abs Add And AveragePool BatchNormalization Cast Clip Concat Constant Conv Div Dropout Elu Equal Erf Exp Flatten GRU
Gather Gelu Gemm GlobalAveragePool GlobalMaxPool Greater GreaterOrEqual HardSigmoid HardSwish Identity If LSTM
LayerNormalization LeakyRelu Less LessOrEqual Log LogSoftmax MatMul Max MaxPool Min Mul Neg Not Or PRelu Pow
Reciprocal ReduceL2 ReduceMax ReduceMean ReduceMin ReduceSum Relu Reshape Selu Shape Sigmoid Slice Softmax Softplus
Split Sqrt Squeeze Sub Tanh Transpose Unsqueeze Where
""".split())


def check_file(path: Path) -> None:
    """Looks inside the .onnx file without running it."""
    import onnx

    try:
        model = onnx.load_model_from_string(path.read_bytes())
        # Passing bytes rather than a path keeps the checker from opening other files.
        onnx.checker.check_model(path.read_bytes())
    except Exception as error:
        raise Problem(f"{path.name} is not a valid ONNX file: {str(error).splitlines()[0]}") from None
    need(not model.functions, f"{path.name} defines its own functions, which is not allowed")
    need(all(o.domain in ("", "ai.onnx") for o in model.opset_import), f"{path.name} needs operators from outside standard ONNX")
    for where, value in strings(model):
        rules.no_private(value, f"{path.name} ({where})")
    for tensor in messages(model, onnx.TensorProto):
        need(tensor.data_location != onnx.TensorProto.EXTERNAL and not tensor.external_data,
             f"{path.name} keeps its weights in another file. Export it as a single file")
    used = {node.op_type for node in messages(model, onnx.NodeProto)}
    need(used <= OPERATORS, f"{path.name} uses operators that are not allowed here: {', '.join(sorted(used - OPERATORS))}")


def messages(message, kind):
    """Every [kind] inside [message], at any depth, so that branches of an If are not missed."""
    if isinstance(message, kind):
        yield message
    for field, value in message.ListFields():
        if field.message_type:
            for item in value if field.is_repeated else [value]:
                yield from messages(item, kind)


def strings(message):
    """Every piece of text inside [message], such as notes that an exporter left behind."""
    for field, value in message.ListFields():
        items = value if field.is_repeated else [value]
        if field.message_type:
            for item in items:
                yield from strings(item)
        else:
            for item in items:
                if isinstance(item, bytes) and field.name in ("s", "strings", "string_data"):
                    item = item.decode("utf-8", "replace")
                if isinstance(item, str):
                    yield field.name, item


def run_model(path: Path) -> None:
    """Runs the model on made-up input. Called in a separate process with limits on time and memory."""
    import time

    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    try:
        opened = ort.InferenceSession(path.read_bytes(), options, providers=["CPUExecutionProvider"])
    except Exception as error:
        raise Problem(f"ONNX Runtime {ort.__version__}, which the apps use, can't open it: {str(error).splitlines()[0]}") from None
    entry, out = opened.get_inputs(), opened.get_outputs()
    need(len(entry) == 1 and len(out) == 1, "it must have one input and one output")
    shape = entry[0].shape
    need(entry[0].type == "tensor(float)" and len(shape) == 3 and shape[0] == 1 and shape[2] == 96
         and type(shape[1]) is int and 1 <= shape[1] <= MAX_FRAMES,
         f"the input must be float32 [1, N, 96] with a fixed N from 1 to {MAX_FRAMES}, but is {entry[0].type} {shape}")
    need(out[0].type == "tensor(float)", f"the output must be float32, but is {out[0].type}")

    rng = np.random.default_rng(0)
    inputs = [np.full(shape, value, np.float32) for value in (0, 1, -1, 1000, -1000)]
    inputs += [rng.normal(0, scale, shape).astype(np.float32) for scale in (1, 10, 50) for _ in range(40)]
    scores, started = [], time.perf_counter()
    for value in inputs:
        result = opened.run(None, {entry[0].name: value})[0]
        need(result.size == 1, f"the output must be a single score, but has {result.size} values")
        scores.append(result.item())
    each = (time.perf_counter() - started) / len(inputs) * 1000
    need(all(0 <= score <= 1 for score in scores), "the output must always be from 0 to 1. Does the model end in a sigmoid?")
    need(each < 5, f"it takes {each:.1f} ms for each 80 ms of sound. The limit is 5 ms")
    need(all(opened.run(None, {entry[0].name: v})[0].item() == s for v, s in zip(inputs[:20], scores)), "it gives different scores for the same input")


def _limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def check_model(folder: Path) -> None:
    rules.read_folder(folder)
    path = folder / f"{folder.name}.onnx"
    check_file(path)
    try:
        done = subprocess.run([sys.executable, __file__, "--run", str(path)], capture_output=True, text=True, timeout=90,
                              preexec_fn=_limits)
    except subprocess.TimeoutExpired:
        raise Problem(f"{path.name} takes too long to run") from None
    if done.returncode:
        reason = re.findall(r"^PROBLEM (.+)$", done.stdout, re.M)
        raise Problem(f"{path.name}: {reason[-1] if reason else 'it crashed or used too much memory when it was run'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", help="folders in models/ (default: all)")
    parser.add_argument("--run", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        try:
            run_model(args.run)
        except Problem as problem:
            print(f"PROBLEM {problem}")
            return 1
        return 0

    failed = False
    for folder in [rules.MODELS / model_id for model_id in args.ids] or rules.model_folders():
        try:
            check_model(folder)
            print(f"ok      {folder.name}")
        except (Problem, OSError) as problem:
            failed = True
            print(f"FAILED  {folder.name}: {problem}")
    return failed


if __name__ == "__main__":
    sys.exit(main())
