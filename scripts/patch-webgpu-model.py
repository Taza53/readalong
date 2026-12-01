"""Build the WebGPU decoder from the original Kokoro v1.0 graph.

The original graph's two wide-stride ConvTranspose nodes are replaced with the
equivalent Conv subgraphs from the split fp32 decoder; the split decoder's
STFT replacement is never used because it adds a 9.6 kHz hum. The encoder is
left in enc.onnx and runs on CPU, where it is faster than on WebGPU.

Requires: python3 -m pip install onnx
"""
import copy
import sys

import onnx
from onnx import helper

original, donor, output = sys.argv[1:4]
base = onnx.load(original)
gift = onnx.load(donor)
ENC = ['/encoder/MatMul_1_output_0', '/encoder/Reshape_output_0', '/encoder/Reshape_1_output_0']

# Extract the decoder subgraph, promoting its encoder inputs and style.
by_out = {o: n for n in base.graph.node for o in n.output}
init = {i.name: i for i in base.graph.initializer}
vi = {v.name: v for v in base.graph.value_info}
orig_in = {i.name: i for i in base.graph.input}
seen, nodes, stack = set(), [], ['waveform']
while stack:
    name = stack.pop()
    n = by_out.get(name)
    if n is None or id(n) in seen:
        continue
    seen.add(id(n))
    nodes.append(n)
    stack.extend(i for i in n.input if i and i not in init and i not in ENC)
order, marked = [], set()


def visit(n):
    if id(n) in marked:
        return
    marked.add(id(n))
    for i in n.input:
        p = by_out.get(i)
        if p is not None and id(p) in seen:
            visit(p)
    order.append(n)


for n in nodes:
    visit(n)
used = {i for n in order for i in n.input if i in ENC or i in orig_in}
ins = []
for name in sorted(used):
    s = orig_in.get(name) or vi[name]
    ins.append(helper.make_tensor_value_info(
        name, s.type.tensor_type.elem_type,
        [d.dim_value or d.dim_param for d in s.type.tensor_type.shape.dim]))

# Graft the WebGPU-safe Conv subgraphs onto the original decoder nodes.
grafted = 0
patched = []
for n in order:
    if n.op_type == 'ConvTranspose' and n.name.startswith('/decoder/decoder/generator/ups.'):
        part = [copy.deepcopy(x) for x in gift.graph.node
                if x.name.startswith(n.name + '/cvt/')]
        if len(part) != 7:
            sys.exit(f'expected 7 graft nodes for {n.name}, found {len(part)}')
        patched.extend(part)
        grafted += 1
    else:
        patched.append(n)
if grafted != 2:
    sys.exit(f'expected to replace 2 ConvTranspose nodes, replaced {grafted}')

donor_init = {i.name for i in gift.graph.initializer}
extra = [copy.deepcopy(i) for i in gift.graph.initializer
         if '/ConvTranspose/cvt/' in i.name and i.name not in init]
keep = [i for i in init.values() if any(i.name in n.input for n in patched)]
g = helper.make_graph(patched, 'dec', ins,
                      [o for o in base.graph.output if o.name == 'waveform'],
                      initializer=keep + extra)
m = helper.make_model(g, opset_imports=[helper.make_opsetid(d.domain, d.version)
                                        for d in base.opset_import])
m.ir_version = base.ir_version
onnx.checker.check_model(m, full_check=False)
onnx.save(m, output)
print(f'wrote {output}: {len(patched)} nodes, {grafted} Conv nodes grafted, '
      f'{len(extra)} grafted initializers (donor nodes: {len(donor_init)})')
