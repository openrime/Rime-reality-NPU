"""Static ONNX Linear/Bias/GELU graph to verified common command capability.

Quantization is explicit in the input contract. Transposing static parameters is
compilation, while dynamic operands are transported in their original layout.
"""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper,numpy_helper
from opennpu.lowering.linear_bias_activation_codegen import compile_execution,CAPABILITY,LINEAR_PROFILE,ACTIVATION_PROFILE


def bf16_rne(values):
    values=np.asarray(values,dtype='<f4');bits=values.view('<u4')
    return np.where((bits&0x7fffffff)>0x7f800000,0x7fc0,
        ((bits+0x7fff+((bits>>16)&1))>>16)).astype(np.uint16)


def compile_modern_onnx(model_path,input_npz,*,numeric_contract,n_tile=128):
    expected_contract=dict(linear_profile=LINEAR_PROFILE,activation_profile=ACTIVATION_PROFILE,
                           input_storage='BF16_RNE_from_FP32',weight_storage='BF16_RNE_from_FP32',bias_storage='FP32')
    if numeric_contract!=expected_contract:
        raise ValueError('Explicit BF16 conversion and FP32 bias/profile contract required')
    model=onnx.load(Path(model_path),load_external_data=False);onnx.checker.check_model(model)
    graph=model.graph
    if model.functions or any(n.domain for n in graph.node)or len(graph.input)!=1 or len(graph.output)!=1:
        raise ValueError('One runtime input/output and standard nodes required')
    x,y=graph.input[0],graph.output[0]
    if any(t.type.tensor_type.elem_type!=onnx.TensorProto.FLOAT for t in [x,y]):
        raise ValueError('FP32 graph endpoints required; lowering quantization separately declared')
    def shape(value):
        dims=value.type.tensor_type.shape.dim
        if any(not d.HasField('dim_value')or d.dim_value<=0 for d in dims):raise ValueError('Static positive shapes required')
        return tuple(d.dim_value for d in dims)
    xs=shape(x);ys=shape(y)
    if len(xs)!=2 or len(ys)!=2:raise ValueError('Rank2 Linear graph required')
    if any(t.external_data or t.data_type!=onnx.TensorProto.FLOAT for t in graph.initializer):
        raise ValueError('Inline FP32 static parameters required')
    initializers={t.name:np.array(numpy_helper.to_array(t),copy=True)for t in graph.initializer}
    nodes=list(graph.node);used=set();weight_key=None;bias_key=None
    if len(nodes)==3 and [n.op_type for n in nodes]==['MatMul','Add','Gelu']:
        mm,add,activation=nodes
        if len(mm.input)!=2 or mm.input[0]!=x.name or mm.input[1]not in initializers or len(mm.output)!=1:
            raise ValueError('MatMul runtimeA/staticB only')
        if len(add.input)!=2 or len(add.output)!=1:raise ValueError('Malformed biasAdd')
        if add.input[0]==mm.output[0]and add.input[1]in initializers:bias_key=add.input[1]
        elif add.input[1]==mm.output[0]and add.input[0]in initializers:bias_key=add.input[0]
        else:raise ValueError('Bias must consume MatMul and a static vector')
        if list(activation.input)!=[add.output[0]]or list(activation.output)!=[y.name]:
            raise ValueError('GELU must complete Linear/bias chain')
        if mm.attribute or add.attribute:raise ValueError('Unexpected MatMul/Add attributes')
        weight_key=mm.input[1];weight=initializers[weight_key].T.copy();bias=initializers[bias_key]
    elif len(nodes)==2 and [n.op_type for n in nodes]==['Gemm','Gelu']:
        gemm,activation=nodes
        attrs={a.name:helper.get_attribute_value(a)for a in gemm.attribute}
        if len(attrs)!=len(gemm.attribute)or set(attrs)-{'alpha','beta','transA','transB'}:
            raise ValueError('Unknown or duplicate Gemm attributes')
        if attrs.get('alpha',1.0)!=1.0 or attrs.get('beta',1.0)!=1.0 or attrs.get('transA',0)!=0 or attrs.get('transB',0)not in(0,1):
            raise ValueError('Gemm requires alpha=beta=1 and untransposed runtimeA')
        if len(gemm.input)!=3 or gemm.input[0]!=x.name or len(gemm.output)!=1 or any(k not in initializers for k in gemm.input[1:]):
            raise ValueError('Gemm requires static weight/bias')
        if list(activation.input)!=[gemm.output[0]]or list(activation.output)!=[y.name]:raise ValueError('Gelu must follow Gemm')
        weight_key,bias_key=gemm.input[1:];weight=initializers[weight_key]
        if not attrs.get('transB',0):weight=weight.T
        weight=weight.copy();bias=initializers[bias_key]
    else:
        raise ValueError('Supported semantic subgraph is MatMul/Add/Gelu or Gemm/Gelu')
    attrs={a.name:helper.get_attribute_value(a)for a in activation.attribute}
    if attrs!={'approximate':b'tanh'}:raise ValueError('Explicit Gelu approximate=tanh required')
    if weight.ndim!=2 or bias.shape!=(weight.shape[0],)or xs[1]!=weight.shape[1]or ys!=(xs[0],weight.shape[0]):
        raise ValueError('Static weight/bias/output shapes disagree')
    if {weight_key,bias_key}!=set(initializers):raise ValueError('Unused static parameters outside selected graph')
    with np.load(input_npz,allow_pickle=False)as data:
        if set(data.files)!={x.name}:raise ValueError('Only runtime graph input may be supplied')
        values=data[x.name]
    if values.dtype!=np.float32 or values.shape!=xs:raise ValueError('Input NPZ shape/dtype mismatch')
    ir=dict(schema='opennpu.linear-bias-activation-ir.v1',hardware_capability=CAPABILITY,
            linear_profile=LINEAR_PROFILE,activation_profile=ACTIVATION_PROFILE,input='A',weight='W',bias='bias',mode=2,
            input_boundary='ONNXexternalFP32input explicitlyquantizedBF16RNE; runtimeintermediatesbyRTL')
    external=dict(A=bf16_rne(values),W=bf16_rne(weight),bias=np.asarray(bias,dtype='<f4').view('<u4'))
    package=compile_execution(ir,external,n_tile=n_tile)
    package.manifest['frontend']=dict(format='ONNX',semantic_nodes=[n.op_type for n in nodes],
        input_name=x.name,output_name=y.name,input_shape=xs,output_shape=ys,
        numeric_contract=expected_contract,FP32_original_bitexact=False,
        no_numeric_reference_evaluated=True,static_weight_transpose_only=True)
    return package
