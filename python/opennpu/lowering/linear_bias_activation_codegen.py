"""Production codegen for the validated shared Linear/Bias/Activation target.

Only serialize supplied graph inputs and static parameters. This module imports
no numerical evaluator, generates no output reference, and reads no model
checkpoint implicitly. The research checker remains a separate optional tool.
"""
from dataclasses import dataclass
import hashlib
from opennpu.lowering.binary_broadcast import BinaryBroadcast
from opennpu.isa.program_store import StoreProgram

CAPABILITY='opennpu.program.vector13.activation14.cursor-store.v1'
LINEAR_PROFILE='opennpu.bf16-fp32.kstripe8-balanced.nonfma.rne.v1'
ACTIVATION_PROFILE='opennpu.activation.fp32-stable-logistic-expq24-reciprne.nonfma.v1'


def align(n,a=16):return (n+a-1)//a*a


@dataclass(frozen=True)
class ExecutionPackage:
    manifest: dict
    program: tuple
    outer: tuple
    initial_DDR: bytes


def compile_execution(ir,external,*,capacity=1<<20,DDR_bytes=8<<20,n_tile=128):
    import numpy as np
    if (ir.get('schema')!='opennpu.linear-bias-activation-ir.v1' or
        ir.get('hardware_capability')!=CAPABILITY or ir.get('linear_profile')!=LINEAR_PROFILE or
            ir.get('activation_profile')!=ACTIVATION_PROFILE):
        raise ValueError('Explicit graph/capability/numeric profiles required')
    A,W,bias=[np.asarray(external[ir[k]])for k in ['input','weight','bias']]
    if A.dtype!=np.uint16 or W.dtype!=np.uint16 or bias.dtype!=np.uint32:
        raise ValueError('A/W rawBF16 and bias rawFP32 required')
    if A.ndim!=2 or W.ndim!=2 or bias.shape!=(W.shape[0],)or A.shape[1]!=W.shape[1]:
        raise ValueError('A[M,K], W[N,K], bias[N] required')
    M,K=A.shape;N=W.shape[0];mode=ir.get('mode')
    if (not 1<=M<=16 or not 1<=K<=16384 or not N or type(n_tile)is not int or
        n_tile<16 or n_tile%16 or M*n_tile>12288 or type(mode)is not int or mode not in(0,1,2)):
        raise ValueError('Finite graph shape/tile/mode unsupported')
    if any(type(n)is not int or n<=0 or n>=1<<32 for n in [capacity,DDR_bytes])or capacity%64 or DDR_bytes%16:
        raise ValueError('Explicit aligned bounded physical memories required')
    astride=align(K*2);bstride=align(n_tile*2,32);cstride=align(n_tile*4)
    abase=0x10000;bbase=align(abase+M*astride,64);biasbase=align(bbase+K*bstride,64)
    rawbase=align(biasbase+n_tile*4,64);biasedbase=align(rawbase+M*cstride,64)
    activatedbase=align(biasedbase+M*cstride,64);peak=activatedbase+M*cstride
    if peak>capacity:raise ValueError('Tile lifetimes exceed shared SRAM')
    output_base=0x600000;output_stride=align(N*4);epilogue=0x7f0000
    if output_base+M*output_stride>epilogue or epilogue+16>DDR_bytes:
        raise ValueError('Output/epilogue exceed declared DDR or overlap')
    pattern=bytes((i*19+0x63)&255 for i in range(256))
    initial=bytearray((pattern*((DDR_bytes+255)//256))[:DDR_bytes]);cursor=0x10000
    commands=[];loads=[];stages=[];writes=[]

    def emit(d,stage,count=0):
        d[3]=len(commands)+1;commands.append(tuple(d));stages.append(stage);writes.append(count)

    def load(data,destination,kind):
        nonlocal cursor
        if len(data)%16 or cursor+len(data)>output_base:raise ValueError('Invalid input/static arena span')
        initial[cursor:cursor+len(data)]=data
        emit([0x4e314431,1,4,0,cursor,destination,len(data)]+[0]*9,kind)
        loads.append(dict(DDR=cursor,SRAM=destination,bytes=len(data),kind=kind));cursor=align(cursor+len(data),64)
    image=bytearray(M*astride)
    for row in range(M):image[row*astride:row*astride+K*2]=A[row].astype('<u2').tobytes()
    load(image,abase,'external_input')
    for column in range(0,N,n_tile):
        width=min(n_tile,N-column);image=bytearray(K*bstride)
        for k in range(K):image[k*bstride:k*bstride+width*2]=W[column:column+width,k].astype('<u2').tobytes()
        load(image,bbase,'static_weight')
        image=bytearray(align(width*4));image[:width*4]=bias[column:column+width].astype('<u4').tobytes()
        load(image,biasbase,'static_bias')
        emit([0x4e315331,1,2,0,M,width,K,abase,bbase,rawbase,astride,bstride,cstride,2,0,0],'Linear',M*width*4)
        plan=BinaryBroadcast(M,width,rawbase,biasbase,biasedbase,cstride,0,cstride,capacity=capacity)
        d=plan.descriptor();d[:3]=[0x4e315331,1,13];d[15]=1;emit(d,'row_bias',M*width*4)
        emit([0x4e315331,1,14,0,M,width,biasedbase,activatedbase,cstride,cstride,mode,0,0,0,0,1],
             'activation',M*width*4)
        emit(StoreProgram(activatedbase,output_base+column*4,width*4,M,
                          cstride if M>1 else 0,output_stride if M>1 else 0).words(capacity),'strided_output')
    emit([0x4e315331,1,9,0,0,0,0,1,1]+[0]*7,'fence')
    if len(commands)>256:raise ValueError('Program requires paging beyond256commands')
    outer=(0x4e315032,2,0,epilogue,0,activatedbase,16,len(commands),0x7010,1,*([0]*6))
    manifest=dict(schema='opennpu.linear-bias-activation-codegen.v1',hardware_capability=CAPABILITY,
        semantic_subgraph=['Linear','row_broadcast_bias','activation'],shape=dict(M=M,N=N,K=K),n_tile=n_tile,
        linear_profile=LINEAR_PROFILE,activation_profile=ACTIVATION_PROFILE,mode=mode,
        source_boundary=ir.get('input_boundary','externalBF16Linearoperand; producer notincluded'),
        commands=len(commands),command_stages=stages,command_write_bytes=writes,loads=loads,
        SRAM=dict(capacity=capacity,peak_end=peak,A=abase,B=bbase,bias=biasbase,raw=rawbase,biased=biasedbase,
                  activated=activatedbase,A_stride=astride,B_stride=bstride,C_stride=cstride),
        DDR=dict(capacity=DDR_bytes,input_end=cursor,output=output_base,output_stride=output_stride,epilogue=epilogue),
        initial_SHA256=hashlib.sha256(initial).hexdigest(),MACs=M*N*K,
        no_numeric_reference_evaluated=True,output_reference_included=False,runtime_CPU_intermediates=False,
        validated_hardware_scope='See separate actualRTLreceipt; newshapes need execution evidence')
    return ExecutionPackage(manifest,tuple(commands),outer,bytes(initial))
