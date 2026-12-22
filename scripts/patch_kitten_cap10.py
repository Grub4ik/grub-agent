"""Create a separate Kitten Mini ONNX graph with a 10-frame start-token cap."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

CAP = 10

def create_capped_graph(source, destination):
    model = onnx.load(source)
    onnx.checker.check_model(model, full_check=True)
    graph = model.graph
    rounds = [node for node in graph.node if node.op_type == "Round"]
    assert len(rounds) == 1 and rounds[0].output[0] == "/Round_output_0"
    clips = [node for node in graph.node if node.op_type == "Clip" and node.input[0] == rounds[0].output[0]]
    assert len(clips) == 1
    clip = clips[0]
    duration = clip.output[0]
    consumers = [node for node in graph.node if duration in node.input]
    assert consumers and any(node.op_type == "Cast" and "durations" in node.output for node in consumers)
    prefix = "grub_startcap/"
    assert not any(name.startswith(prefix) for node in graph.node for name in node.output)
    zero, one, end, limit = [prefix + name for name in ("zero", "one", "end", "limit")]
    for name, dtype, value in [
        (zero, TensorProto.INT64, 0), (one, TensorProto.INT64, 1),
        (end, TensorProto.INT64, np.iinfo(np.int64).max), (limit, TensorProto.FLOAT, CAP),
    ]:
        graph.initializer.append(helper.make_tensor(name, dtype, [1], [value]))
    start, capped, rest, adjusted = [prefix + name for name in ("start", "capped", "rest", "durations")]
    nodes = [
        helper.make_node("Slice", [duration, zero, one, zero], [start], name=prefix + "first_frame"),
        helper.make_node("Min", [start, limit], [capped], name=prefix + "cap"),
        helper.make_node("Slice", [duration, one, end, zero], [rest], name=prefix + "other_tokens"),
        helper.make_node("Concat", [capped, rest], [adjusted], name=prefix + "join", axis=0),
    ]
    for node in consumers:
        for index, name in enumerate(node.input):
            if name == duration:
                node.input[index] = adjusted
    offset = list(graph.node).index(clip) + 1
    for index, node in enumerate(nodes, offset):
        graph.node.insert(index, node)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)
    onnx.checker.check_model(str(destination), full_check=True)
    return [node.name for node in consumers]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Destination already exists. Choose a new file.")
    create_capped_graph(args.source, args.destination)
    print(args.destination)
