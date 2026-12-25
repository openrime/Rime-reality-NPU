"""Import statically shaped FP32 ONNX graphs into the shared OpenNPU Graph IR."""

from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from opennpu.ir.graph_ir import (
    ACTIVATION_PROFILE, ADD_PROFILE, CAST_PROFILE, GELU_ERF_PROFILE, LAYERNORM_PROFILE, MATMUL_PROFILE,
    MUL_PROFILE, S2_ORDERED_TARGET, Graph, Op, RowSoftmaxOp, Tensor, UnsupportedGraph, compile_graph,
)
from opennpu.frontend.modern_onnx import bf16_rne


NUMERIC_CONTRACT = 'opennpu.onnx.fp32-bf16-rne.v1'


def _static_shapes(graph):
    shapes = {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        tensor = value.type.tensor_type
        if tensor.elem_type != TensorProto.FLOAT or not tensor.HasField('shape'):
            continue
        if all(dim.HasField('dim_value') and dim.dim_value > 0 for dim in tensor.shape.dim):
            shapes[value.name] = tuple(dim.dim_value for dim in tensor.shape.dim)
    return shapes


def import_onnx_graph(path, inputs, *, numeric_contract):
    """Bind FP32 inputs and lower each supported ONNX node to OpenNPU semantics.

    The caller opts into BF16 RNE at every MatMul/Gemm operand. Matrix
    products accumulate via separate FP32 operations in eight K stripes.
    Other operations use their declared OpenNPU profiles and keep FP32 outputs.
    """
    if numeric_contract != NUMERIC_CONTRACT:
        raise ValueError(f'Explicit numeric contract required: {NUMERIC_CONTRACT}')
    model = onnx.load(Path(path), load_external_data=False)
    onnx.checker.check_model(model)
    if model.functions or any(node.domain for node in model.graph.node):
        raise UnsupportedGraph('Expected standard ONNX nodes without local functions')
    version = next(item.version for item in model.opset_import if item.domain == '')
    if any(t.external_data or t.data_location == TensorProto.EXTERNAL for t in model.graph.initializer):
        raise UnsupportedGraph('Expected inline ONNX initializers')
    model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
    graph = model.graph
    shapes = _static_shapes(graph)
    outputs = tuple(item.name for item in graph.output)
    required = set(outputs)
    nodes = []
    for node in reversed(graph.node):
        if required.intersection(node.output):
            nodes.append(node)
            required.update(name for name in node.input if name)
    consumers = Counter(name for node in nodes for name in node.input if name)
    consumers.update(outputs)
    sigmoids = {node.output[0]: node.input[0] for node in nodes
                if node.op_type == 'Sigmoid' and not node.attribute
                and len(node.output) == len(node.input) == 1}
    silu = {}
    fused_sigmoids = set()
    for node in nodes:
        if (node.op_type != 'Mul' or node.attribute or len(node.input) != 2
                or len(node.output) != 1):
            continue
        a, b = node.input
        for source, sigmoid in ((a,b),(b,a)):
            if sigmoids.get(sigmoid) == source and consumers[sigmoid] == 1:
                silu[node.output[0]] = source
                fused_sigmoids.add(sigmoid)
                break
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    names = set(constants) | set(shapes) | {name for node in graph.node for name in node.output}
    runtime = {item.name for item in graph.input} - constants.keys()
    if set(inputs) != runtime:
        raise ValueError('NPZ keys must exactly match non-initializer ONNX inputs')
    graph_inputs, weights, ops = {}, {}, []
    bindings, narrow, matrix_weights = {}, {}, {}
    types = {}

    for name in sorted(runtime & required):
        data = np.asarray(inputs[name])
        if data.dtype != np.float32 or len(data.shape) != 2 or data.shape != shapes.get(name):
            raise UnsupportedGraph(f'{name}: expected statically shaped rank-2 FP32 input')
        graph_inputs[name] = types[name] = Tensor(name, data.shape, 'fp32')
        bindings[name] = data.astype('<f4',copy=False).tobytes()

    def fresh(label):
        name = label
        index = 0
        while name in names:
            index += 1
            name = f'{label}_{index}'
        names.add(name)
        return name

    def static_operand(name):
        data = constants.get(name)
        if data is None or data.dtype != np.float32:
            raise UnsupportedGraph(f'{name}: expected an FP32 initializer')
        return data

    def fp32_operand(name):
        if name in types:
            return types[name]
        data = static_operand(name)
        if data.ndim == 1:
            data = data.reshape(1,-1)
        if data.ndim != 2:
            raise UnsupportedGraph(f'{name}: expected a rank-1 or rank-2 initializer')
        graph_inputs[name] = types[name] = Tensor(name, data.shape, 'fp32')
        bindings[name] = data.astype('<f4',copy=False).tobytes()
        return types[name]

    def bf16_input(name):
        if name not in narrow:
            live = fp32_operand(name)
            encoded = fresh(f'{name}__bf16')
            tensor = Tensor(encoded, live.shape, 'bf16')
            ops.append(Op('cast',(name,),tensor,CAST_PROFILE))
            narrow[name] = encoded
        return narrow[name]

    def matrix_weight(name, transposed):
        key = name, transposed
        if key not in matrix_weights:
            data = static_operand(name)
            if data.ndim != 2:
                raise UnsupportedGraph(f'{name}: expected a static rank-2 matrix weight')
            data = data if transposed else data.T
            encoded = fresh(f'{name}__matrix_bf16')
            weights[encoded] = Tensor(encoded, data.shape, 'bf16')
            bindings[encoded] = bf16_rne(data).astype('<u2',copy=False).tobytes()
            matrix_weights[key] = encoded
        return matrix_weights[key]

    def operation(kind, args, out, shape, profile, **attrs):
        tensor = Tensor(out,shape,'fp32')
        ops.append(Op(kind,tuple(args),tensor,profile,**attrs))
        types[out] = tensor

    for node in reversed(nodes):
        kind = node.op_type
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        out = node.output[0]
        if out in fused_sigmoids:
            continue
        if kind == 'Constant' and set(attrs) == {'value'}:
            constants[out] = numpy_helper.to_array(attrs['value'])
            continue
        args = tuple(node.input)
        if args and not args[-1]:
            args = args[:-1]
        dims = shapes.get(out)
        if len(node.output) != 1 or dims is None or len(dims) != 2:
            raise UnsupportedGraph(f'{out}: {kind} requires one static rank-2 FP32 output')
        if kind in ('MatMul','Gemm'):
            transposed = attrs.get('transB',0)
            if (len(args) not in ((2,3) if kind == 'Gemm' else (2,)) or
                    set(attrs) - ({'transA','transB','alpha','beta'} if kind == 'Gemm' else set()) or
                    attrs.get('transA',0) or transposed not in (0,1) or
                    attrs.get('alpha',1.0) != 1.0 or attrs.get('beta',1.0) != 1.0):
                raise UnsupportedGraph(f'{out}: unsupported {kind} attributes')
            a, b = args[:2]
            left, right = bf16_input(a), matrix_weight(b,bool(transposed))
            product = out if len(args) == 2 else fresh(f'{out}__product')
            operation('matmul',(left,right),product,dims,MATMUL_PROFILE)
            if len(args) == 3:
                bias = fp32_operand(args[2])
                operation('add',(product,bias.name),out,dims,ADD_PROFILE)
        elif out in silu:
            source = fp32_operand(silu[out])
            if source.shape != dims:
                raise UnsupportedGraph(f'{out}: SiLU expects a shape preserving FP32 operand')
            operation('silu',(source.name,),out,dims,ACTIVATION_PROFILE)
        elif kind in ('Add','Mul') and not attrs:
            values = tuple(fp32_operand(name) for name in args)
            if values[0].shape != dims and values[1].shape == dims:
                values = values[::-1]
            operation(kind.lower(),(v.name for v in values),out,dims,
                      ADD_PROFILE if kind == 'Add' else MUL_PROFILE)
        elif kind == 'Gelu' and set(attrs) <= {'approximate'}:
            fp32_operand(args[0])
            approximation = attrs.get('approximate',b'none')
            if approximation == b'tanh':
                operation('gelu_tanh',args,out,dims,ACTIVATION_PROFILE)
            elif approximation == b'none':
                operation('gelu_erf',args,out,dims,GELU_ERF_PROFILE)
            else:
                raise UnsupportedGraph(f'{out}: unsupported ONNX Gelu approximation')
        elif kind == 'LayerNormalization' and set(attrs) <= {'axis','epsilon','stash_type'}:
            if len(args) not in (2,3) or attrs.get('axis',-1) not in (-1,1) or attrs.get('stash_type',1) != 1:
                raise UnsupportedGraph(f'{out}: LayerNormalization requires FP32 over the final axis')
            if len(args) == 2:
                bias = fresh(f'{out}__zero_bias')
                constants[bias] = np.zeros(dims[1],dtype='<f4')
                args = (*args,bias)
            for name in args:
                fp32_operand(name)
            eps = np.float32(attrs.get('epsilon',1e-5))
            operation('layernorm',args,out,dims,LAYERNORM_PROFILE,epsilon_bits=int(eps.view('<u4')))
        elif kind == 'Softmax' and set(attrs) <= {'axis'}:
            axis = attrs.get('axis', -1 if version >= 13 else 1)
            if len(args) != 1 or axis not in (-1, 1) or fp32_operand(args[0]).shape != dims:
                raise UnsupportedGraph(f'{out}: Softmax requires the final axis of a static matrix')
            types[out] = Tensor(out,dims,'fp32')
            ops.append(RowSoftmaxOp(args,types[out],dims[1]))
        else:
            raise UnsupportedGraph(f'{out}: unsupported ONNX operator or attributes for {kind}')

    uses = Counter(name for op in ops for name in op.inputs)
    defined = {op.output.name for op in ops}
    if not outputs or any(name not in defined for name in outputs):
        raise UnsupportedGraph('Expected computed ONNX outputs')
    live_inputs = tuple(value for name,value in graph_inputs.items() if uses[name] or name in outputs)
    bindings = {tensor.name: bindings[tensor.name] for tensor in (*live_inputs, *weights.values())}
    return Graph(live_inputs,tuple(weights.values()),tuple(ops),outputs[0],outputs[1:]), bindings


def compile_onnx_graph(path, inputs, *, numeric_contract, target=S2_ORDERED_TARGET, **options):
    graph, bindings = import_onnx_graph(path, inputs, numeric_contract=numeric_contract)
    return compile_graph(graph,bindings,target=target,**options)
