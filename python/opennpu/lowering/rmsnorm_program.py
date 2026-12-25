"""Typed BF16 RMSNorm operator IR -> aligned SRAM descriptors/static images.

The compiler consumes external BF16 bit patterns and static gamma only. Passive
expected outputs are separate from initial SRAM, never injected at runtime.
"""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from opennpu.lowering.rmsnorm import rmsnorm_bf16, rmsnorm_wide_length

MAGIC=0x4e315231  # N1R1
PROFILE='opennpu.rmsnorm.bf16-tree8-context6-q30nr2.v1'
WIDE_TARGET = 'opennpu.op3.rmsnorm-wide4096.experimental.v1'
POST_GAMMA_TARGET = 'opennpu.op3.rmsnorm-post-gamma.experimental.v1'


def sram_rmsnorm_descriptor(*, source, gamma, destination, source_stride, destination_stride,
                            rows, length, epsilon, gamma_identity, capacity, tag=0,
                            target=None):
    """Build a Common25 op3 command that loads gamma before reading the rows."""
    if target not in (None, WIDE_TARGET, POST_GAMMA_TARGET):
        raise ValueError('Unknown RMSNorm target capability')
    fields = (source, gamma, destination, source_stride, destination_stride,
              rows, length, epsilon, gamma_identity, capacity, tag)
    if any(type(value) is not int or not 0 <= value < 1 << 32 for value in fields):
        raise ValueError('RMSNorm fields must fit unsigned 32-bit words')
    if not 1 <= rows <= 65535 or tag > 65535:
        raise ValueError('RMSNorm row count or tag exceeds the descriptor width')
    if not (rmsnorm_wide_length(length) if target == WIDE_TARGET else 1 <= length <= 1024):
        raise ValueError('RMSNorm length is outside the selected target capability')
    if not 0 < epsilon < 0x7f800000:
        raise ValueError('RMSNorm epsilon must be positive finite FP32')
    if any(value % 16 for value in (source, gamma, destination, source_stride, destination_stride)):
        raise ValueError('RMSNorm addresses and strides must be 16-byte aligned')
    row_bytes = align16(2 * length)
    if min(source_stride, destination_stride) < row_bytes:
        raise ValueError('RMSNorm row strides must cover the full bus beat span')
    source_end = source + (rows - 1) * source_stride + row_bytes
    destination_end = destination + (rows - 1) * destination_stride + row_bytes
    gamma_end = gamma + row_bytes
    if max(source_end, destination_end, gamma_end) > capacity:
        raise ValueError('RMSNorm buffers exceed declared SRAM capacity')
    exact_in_place = (source, source_stride) == (destination, destination_stride)
    if ((source < destination_end and destination < source_end and not exact_in_place)
            or (gamma < destination_end and destination < gamma_end)):
        raise ValueError('RMSNorm destination overlaps a live source or gamma buffer')
    flags = 1 | (2 if target == POST_GAMMA_TARGET else 0)
    return [0x4e315331, 1, 3, tag, source, gamma, destination, source_stride,
            destination_stride, rows, length, epsilon, gamma_identity, flags, 1, 0]


def align16(value):return (value+15)//16*16


def decode_rmsnorm_descriptor(words):
    """Public static-command driver mapping; no activation arithmetic."""
    if len(words)!=16 or any(type(value) is not int or not 0<=value<1<<32 for value in words):
        raise ValueError('N1R1 descriptor requires16uint32words')
    if words[:2]!=[MAGIC,1] or any(words[13:]):
        raise ValueError('Unknown N1R1 magic/version or nonzero reservedwords')
    if words[7]>65535 or words[8]>2047 or words[11] not in (0,1) or words[12]>65535:
        raise ValueError('N1R1 field exceeds physical command width')
    return dict(zip(('x_base','gamma_base','y_base','x_stride','y_stride','rows','length','epsilon',
                     'gamma_identity','load_gamma','tag'),words[2:13]))


def validate_rmsnorm_ir(ir):
    if ir.get('schema')!='opennpu.rmsnorm-operator-ir.v1' or ir.get('op')!='RMSNorm':
        raise ValueError('Expected explicit typed RMSNorm operator IR')
    if ir.get('numeric_profile')!=PROFILE:
        raise ValueError('RMSNorm requires exact declared arithmetic profile')
    for name in ('input','gamma','output'):
        tensor=ir[name]
        if tensor.get('dtype')!='bf16_bits_u16':raise ValueError('v1 tensors carry exact BF16 encodings inuint16')
    shape=ir['input']['shape']
    if len(shape)!=2 or any(type(v) is not int for v in shape):raise ValueError('v1 input needs static[rows,length]')
    rows,length=shape
    if not 1<=rows<=65535 or not 1<=length<=1024:raise ValueError('RMSNorm shape outside runtimeABI')
    if ir['gamma']['shape']!=[length] or ir['output']['shape']!=shape:raise ValueError('gamma/output shape mismatch')
    if ir.get('axis')!=-1:raise ValueError('Only explicit last-axis RMSNorm supported')
    epsilon=ir.get('epsilon_fp32_bits')
    if type(epsilon) is not int or not 0<epsilon<0x7f800000:raise ValueError('positive finite FP32 epsilon required')
    identity=ir.get('gamma_identity')
    if type(identity) is not int or not 0<=identity<1<<32:raise ValueError('gamma identity must be uint32')
    return rows,length,epsilon,identity


def compile_rmsnorm_ir(ir_path,input_npz,gamma_npz,*,input_key='x',gamma_key='gamma',tag=1,
                       scratchpad_bytes=32768,load_gamma=True):
    ir_path=Path(ir_path);ir=json.loads(ir_path.read_text());rows,length,epsilon,identity=validate_rmsnorm_ir(ir)
    if type(tag) is not int or not 0<=tag<=65535:raise ValueError('tag must fit16bits')
    with np.load(input_npz,allow_pickle=False) as inputs:
        x=inputs[input_key]
        if x.dtype!=np.dtype('uint16') or list(x.shape)!=[rows,length]:raise ValueError('input must be exactuint16[rows,length] BF16 codes')
        x=x.copy()
    with np.load(gamma_npz,allow_pickle=False) as weights:
        gamma=weights[gamma_key]
        if gamma.dtype!=np.dtype('uint16') or list(gamma.shape)!=[length]:raise ValueError('gamma must be exactuint16[length] BF16 codes')
        gamma=gamma.copy()
    stride=align16(length*2);gamma_base=16;x_base=align16(gamma_base+length*2)+16;y_base=align16(x_base+rows*stride)+16
    peak=y_base+rows*stride
    if peak>scratchpad_bytes or peak>1<<32:raise ValueError('operator image exceeds SRAM capacity, tiling not implemented')
    # Payload is placed only for external input and static gamma. Output and
    # all padding are left as guard bytes until hardware writes active lanes.
    initial=bytearray([0xa5])*peak
    initial[gamma_base:gamma_base+length*2]=gamma.astype('<u2').tobytes()
    expected=bytearray(initial)
    expected_payload=[]
    for row in range(rows):
        initial[x_base+row*stride:x_base+row*stride+length*2]=x[row].astype('<u2').tobytes()
    expected[:]=initial
    for row in range(rows):
        result,_=rmsnorm_bf16(tuple(map(int,x[row])),tuple(map(int,gamma)),epsilon_bits=epsilon)
        payload=b''.join(struct.pack('<H',value) for value in result)
        expected[y_base+row*stride:y_base+row*stride+length*2]=payload;expected_payload.append(payload)
    descriptor=[MAGIC,1,x_base,gamma_base,y_base,stride,stride,rows,length,epsilon,identity,int(load_gamma),tag,0,0,0]
    decode_rmsnorm_descriptor(descriptor)
    program=dict(schema='opennpu.rmsnorm-program.v1',status='PASS_STATIC_COMPILE_NOT_RTL',
        semantic_IR=ir['schema'],operator='RMSNorm',numeric_profile=PROFILE,numeric_contract=PROFILE,
        shape=[rows,length],axis=-1,input_dtype='bf16_bits_u16',gamma_dtype='bf16_bits_u16',output_dtype='bf16_bits_u16',
        abi=dict(magic=MAGIC,version=1,descriptor_bytes=64,tag=tag),
        addresses=dict(x_base=x_base,gamma_base=gamma_base,y_base=y_base,x_stride=stride,y_stride=stride),
        gamma=dict(identity=identity,load=bool(load_gamma),sha256=hashlib.sha256(gamma.astype('<u2').tobytes()).hexdigest(),
                   residency='Software must keep staticgamma immutable across reuse and change identity/reload after writes; reset invalidates hardware cache'),
        capacity=dict(scratchpad_bytes=scratchpad_bytes,peak_bytes=peak),
        passive_output_sha256=hashlib.sha256(b''.join(expected_payload)).hexdigest(),
        expected_output_in_initial_memory=False,runtime_CPU_intermediates=False,
        source=dict(IR=str(ir_path.resolve()),input_npz=str(Path(input_npz).resolve()),gamma_npz=str(Path(gamma_npz).resolve())),
        limitations=['Explicit typed operator only, not arbitrary ONNX or full-model lowering',
                     'Aligned row-strided BF16 SRAM layout; no arbitrary gather/transpose or AXI wrapper yet',
                     'Expected output is passive numerical reference, separate from initialSRAM'])
    return program,descriptor,bytes(initial),bytes(expected)


def write_rmsnorm_program(out,result,sources=()):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    program,descriptor,initial,expected=result
    (out/'program.json').write_text(json.dumps(program,indent=2)+'\n')
    (out/'descriptors.hex').write_text(''.join(f'{value:08x}\n' for value in descriptor))
    for name,image in (('initial-sram.hex',initial),('expected-sram.hex',expected)):
        (out/name).write_text(''.join(f'{int.from_bytes(image[start:start+16],"little"):032x}\n' for start in range(0,len(image),16)))
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    receipt=dict(status='PASS_STATIC_N1R1_COMPILE_NOT_RTL',artifacts={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in out.iterdir()},
                 sources={str(Path(p).resolve()):digest(p) for p in sources},runtime_intermediates_in_initial_memory=False,
                 numeric_profile=PROFILE,shape=program['shape'])
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt
