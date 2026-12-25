"""Public typed Softmax SRAM descriptor/API; passive expected memory only."""
from opennpu.lowering.softmax import softmax_row_fp32
from opennpu.isa.numeric import fp32_to_bf16_bits,fp32_mul_bits

MAGIC=0x4e315331
OPCODE=7
PROFILE='opennpu.fp32.softmax-serial-max-exp-leftsum-rne-recip-mul.v1'


def align16(value):return (value+15)//16*16


def softmax_descriptor(*,rows,length,input_base,output_base,input_stride,output_stride,
                       output_bf16=False,mask_enabled=False,mask_base=0,mask_stride=0,
                       scale_fp32=0x3f800000,tag=1,capacity=32768):
    values=(rows,length,input_base,output_base,input_stride,output_stride,mask_base,mask_stride,scale_fp32,tag)
    if any(type(v) is not int or not 0<=v<1<<32 for v in values) or tag>65535:
        raise ValueError('Unsigned physical fields and16bit tag required')
    if type(output_bf16) is not bool or type(mask_enabled) is not bool:
        raise ValueError('Explicit output precision and mask mode required')
    if not 1<=rows<=65535 or not 1<=length<=128:
        raise ValueError('Runtime shape requires rows1..65535,length1..128; empty command rejected')
    if scale_fp32>>31 or not 1<=(scale_fp32>>23)<255:
        raise ValueError('Score scale must be positive normal finite FP32')
    xsize=align16(length*4);ysize=align16(length*(2 if output_bf16 else 4));msize=align16(length)
    views=[(input_base,input_stride,xsize),(output_base,output_stride,ysize)]
    if mask_enabled:views.append((mask_base,mask_stride,msize))
    if any(base%16 or stride%16 or stride<size for base,stride,size in views):
        raise ValueError('16byte aligned bases/strides and nonoverlapping rows required')
    spans=[(base,base+(rows-1)*stride+size) for base,stride,size in views]
    if any(end>capacity for base,end in spans):raise ValueError('Physical SRAM range exceeded')
    ystart,yend=spans[1]
    if any(ystart<end and base<yend for base,end in [spans[0]]+spans[2:]):
        raise ValueError('Output bounding span must not overlap score or enabled mask span')
    return [MAGIC,1,OPCODE,tag,rows,length,input_base,output_base,input_stride,output_stride,
            mask_base,mask_stride,int(output_bf16)|int(mask_enabled)<<1,1,scale_fp32,0]


def decode_softmax_descriptor(words,*,capacity=32768):
    if len(words)!=16 or any(type(v) is not int or not 0<=v<1<<32 for v in words):
        raise ValueError('Softmax descriptor needs16uint32 words')
    if words[:3]!=[MAGIC,1,OPCODE] or words[12]&~3 or words[13]!=1 or words[15]!=0:
        raise ValueError('Unknown magic/version/opcode/profile, flags or reserved fields')
    fields=dict(rows=words[4],length=words[5],input_base=words[6],output_base=words[7],
        input_stride=words[8],output_stride=words[9],mask_base=words[10],mask_stride=words[11],
        output_bf16=bool(words[12]&1),mask_enabled=bool(words[12]&2),scale_fp32=words[14],tag=words[3])
    if softmax_descriptor(**fields,capacity=capacity)!=words:raise ValueError('Descriptor mismatch')
    return fields


def compile_softmax_ir(ir,external,*,capacity=32768,tag=1):
    import numpy as np
    if ir.get('schema')!='opennpu.softmax-operator-ir.v1' or ir.get('op')!='Softmax' or ir.get('axis')!=-1 or ir.get('numeric_profile')!=PROFILE:
        raise ValueError('Explicit last-axis typed Softmax IR with frozen numerical profile required')
    source,target=ir['input'],ir['output'];shape=source.get('shape',[])
    if len(shape)!=2 or any(type(n) is not int for n in shape) or target.get('shape')!=shape:
        raise ValueError('Matching static [rows,length] score/output shapes required')
    rows,length=shape
    if source.get('dtype')!='fp32_bits_u32' or target.get('dtype') not in ('fp32_bits_u32','bf16_bits_u16'):
        raise ValueError('Input FP32 scores and explicit FP32/BF16 output dtype required')
    scores=np.asarray(external[source['name']])
    if scores.dtype!=np.uint32 or list(scores.shape)!=shape:raise ValueError('Raw FP32 score bit tensor required')
    mask_ir=ir.get('mask');mask_enabled=mask_ir is not None
    if mask_enabled:
        if mask_ir.get('dtype')!='uint8_active' or mask_ir.get('shape')!=shape:raise ValueError('Shape-matched byte active mask required')
        masks=np.asarray(external[mask_ir['name']])
        if masks.dtype!=np.uint8 or list(masks.shape)!=shape:raise ValueError('Byte active mask tensor required')
    else:masks=np.ones(shape,dtype=np.uint8)
    output_bf16=target['dtype']=='bf16_bits_u16'
    scale=ir.get('score_scale_fp32_bits',0x3f800000)
    xstride=align16(length*4);ystride=align16(length*(2 if output_bf16 else 4));mstride=align16(length)
    xbase=16;mbase=align16(xbase+rows*xstride)+16 if mask_enabled else 0
    ybase=align16((mbase+rows*mstride) if mask_enabled else (xbase+rows*xstride))+16
    descriptor=softmax_descriptor(rows=rows,length=length,input_base=xbase,output_base=ybase,
        input_stride=xstride,output_stride=ystride,mask_base=mbase,mask_stride=mstride if mask_enabled else 0,
        output_bf16=output_bf16,mask_enabled=mask_enabled,scale_fp32=scale,tag=tag,capacity=capacity)
    initial=bytearray((i*37+0xa5)&255 for i in range(capacity))
    for r in range(rows):
        initial[xbase+r*xstride:xbase+r*xstride+length*4]=scores[r].astype('<u4').tobytes()
        if mask_enabled:initial[mbase+r*mstride:mbase+r*mstride+length]=masks[r].tobytes()
    expected=bytearray(initial)
    for r in range(rows):
        values=softmax_row_fp32((fp32_mul_bits(int(v),scale) for v in scores[r]),map(bool,masks[r]))
        if output_bf16:values=[fp32_to_bf16_bits(v) for v in values]
        width=2 if output_bf16 else 4
        expected[ybase+r*ystride:ybase+r*ystride+length*width]=b''.join(v.to_bytes(width,'little') for v in values)
    program=dict(schema='opennpu.softmax-program.v1',numeric_profile=PROFILE,shape=shape,input_dtype=source['dtype'],output_dtype=target['dtype'],
        descriptor_format='N1S1 version1 opcode7 profile1',fields=decode_softmax_descriptor(descriptor,capacity=capacity),
        capacity_bytes=capacity,expected_output_in_initial_memory=False,runtime_CPU_intermediates=False,
        scope='Typed standalone external score task; a graph caller must feed real hardware QK results using the descriptor API')
    return program,descriptor,bytes(initial),bytes(expected)
