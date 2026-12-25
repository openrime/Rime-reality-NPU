"""Extract dispatch cases, never infer operator support from comments or marketing."""
import ast
import hashlib
import json
from pathlib import Path

GUIDE = 'docs/compiler.md'


class Diagnostic(ValueError):
    def __init__(self, **fields):
        self.report = dict(error='preflight', guide=GUIDE,
                           remedy='Add a lowering and regression, or split at this node on the host.',
                           **fields)
        super().__init__(json.dumps(self.report))


def branches(tree, function, selector):
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    result = set()
    for n in ast.walk(func):
        if not (isinstance(n, ast.Compare) and isinstance(n.left, ast.Name)
                and n.left.id == selector and len(n.ops) == 1
                and isinstance(n.ops[0], (ast.Eq, ast.In))):
            continue
        for item in ast.walk(n.comparators[0]):
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                result.add(item.value)
    return sorted(result)


def extract():
    files = [Path(__file__).with_name(lang + '.py') for lang in ('onnx', 'torch')]
    onnx, torch = [ast.parse(f.read_bytes()) for f in files]
    return dict(onnx=branches(onnx, 'import_onnx_to_frontend', 'kind'),
                fold=branches(onnx, '_fold_constant_node', 'kind'),
                torch=branches(torch, 'import_torch_module', 'tgt'),
                sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def matrix():
    cases = extract()
    text = """# Operator support matrix

Regenerate with `opennpu op-matrix`. These are explicit dispatch cases, including aliases,
pattern matches and conditional branches. A match is necessary for the corresponding
frontend path. Shapes, attributes, constant status, canonicalization, memory, instruction
selection and the binary verifier can still reject the graph.

"""
    for key, title in [('onnx', 'ONNX import'), ('fold', 'ONNX constant and shape folding'),
                       ('torch', 'PyTorch export targets')]:
        text += f'## {title} ({len(cases[key])})\n\n'
        text += ', '.join(f'`{op}`' for op in cases[key]) + '.\n\n'
    text += """## Standalone operations

* Static KV heads support `repeat_interleave` on a leading axis and `expand` on
  leading singleton axes. ONNX `Tile` supports the corresponding singleton form.
* `sqrt`, `rsqrt`, `reciprocal`, `abs`, `erf`, scalar and tensor `div`, and
  `pow` with integers 1 through 16, 0.5, -0.5 and -1 run on the VPU. Use finite inputs,
  nonnegative square roots, positive inverse roots and nonzero denominators.
  The erf kernel uses an odd cubic followed by tanh.
* Leading-axis `flip` and `roll` can share a row permutation when they preserve
  the trailing feature axis. Packed images support spatial axes.
* Batch-one `Conv1d` uses NCT input and output. `GlobalAveragePool` and
  `mean(dim=(2,3))` reduce the two spatial dimensions of a batch-one NCHW image.

## Numerical and layout boundaries

* `bf16` selects BF16 matrix operands and FP32 accumulation. FP32 elementwise paths also exist.
* `int8` sets `v9_precision=int8` (eligible W8A8 matrix operations).
* `w4g32` sets `weight_quant=w4_g32` for eligible constant projections with groups of 32.
  Inspect the stage precision, record histogram and image before attributing a speedup.
  The task's legacy numeric contract string alone cannot prove quantization.
* Supply bounded, static shapes and tensor outputs. Live patching uses FP32 or BF16
  slots with explicit matrix, NCT, NCHW or trailing-feature layout rules. Weights are
  initializers. Only identity casts, Identity and inference Dropout can be aliases.
  TopK, split, normalization, convolution, attention and pooling have attribute,
  shape or fusion restrictions. Constant folding cases require foldable arguments.
  The generic fallback node constructors are excluded. Control flow, custom domains
  and arbitrary dynamic shapes have no general lowering.
* An unsupported PyTorch target can still decompose via ONNX. No automatic host
  arithmetic fallback is inserted. Symbolic verification checks binary memory access and ordering.

## Source SHA-256

"""
    return text + ''.join(f'* `{name}`  `{sha}`\n' for name, sha in cases['sha256'].items())


def preflight(model):
    cases = extract()
    supported = set(cases['onnx']) | set(cases['fold'])
    bad = []
    constants = {t.name for t in model.graph.initializer}
    for i, node in enumerate(model.graph.node):
        constant = all(x in constants for x in node.input if x)
        if node.domain not in ('', 'ai.onnx') or node.op_type not in supported or (
                node.op_type not in cases['onnx'] and not constant and node.op_type not in ('Shape','Size')):
            bad.append(dict(index=i, node=node.name or f'node_{i}', op=node.op_type, domain=node.domain))
        if constant or node.op_type in ('Shape', 'Size'):
            constants.update(node.output)
    if bad:
        raise Diagnostic(frontend='onnx', unsupported=bad, supported=sorted(supported),
                         constant_only=sorted(set(cases['fold']) - set(cases['onnx'])))
