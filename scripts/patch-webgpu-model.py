"""Replace the two decoder ConvTranspose nodes that WebGPU mishandles with the
equivalent Conv subgraphs from the split fp32 decoder. Everything else -- in
particular the STFT -- stays as in the original Kokoro v1.0 graph.

Requires: python3 -m pip install onnx
"""
import copy
import sys

import onnx

original, donor, output = sys.argv[1:4]
base = onnx.load(original)
gift = onnx.load(donor)

names = {i.name for i in base.graph.initializer}
nodes = []
grafted = 0
for node in base.graph.node:
    if (
        node.op_type == "ConvTranspose"
        and node.name.startswith("/decoder/decoder/generator/ups.")
    ):
        prefix = node.name + "/cvt/"
        graft = [copy.deepcopy(n) for n in gift.graph.node if n.name.startswith(prefix)]
        if len(graft) != 7:
            sys.exit(f"expected 7 graft nodes for {node.name}, found {len(graft)}")
        nodes.extend(graft)
        grafted += 1
        continue
    nodes.append(node)

if grafted != 2:
    sys.exit(f"expected to replace 2 ConvTranspose nodes, replaced {grafted}")

extra = [
    copy.deepcopy(i)
    for i in gift.graph.initializer
    if "/ConvTranspose/cvt/" in i.name and i.name not in names
]
graph = onnx.helper.make_graph(
    nodes, base.graph.name, list(base.graph.input), list(base.graph.output),
    initializer=list(base.graph.initializer) + extra,
    value_info=list(base.graph.value_info),
)
model = onnx.helper.make_model(
    graph, opset_imports=list(base.opset_import), ir_version=base.ir_version)
onnx.checker.check_model(model, full_check=False)
onnx.save(model, output)
print(f"wrote {output}: {len(nodes)} nodes, {len(extra)} grafted initializers")
