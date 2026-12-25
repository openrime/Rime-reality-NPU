"""Vectorized passive oracle for frozen BF16/FP32 kstripe8/non-FMA profile.

Every K step performs a separate NumPy float32 multiply and float32 add over
M x N. Eight stripes and the balanced three-level tree match the independent
integer oracle. NaN is canonicalized after EACH operation. No matmul/BLAS/FMA,
model execution, compiler lowering or RTL replacement is performed here.
Host arithmetic must satisfy RNE and gradual underflow; probes reject otherwise.
"""
import numpy as np
PROFILE='opennpu.bf16-fp32.kstripe8-balanced.nonfma.rne.v1'
CANONICAL_NAN=np.uint32(0x7fc00000)

def _canonicalize(value):
    value=np.asarray(value,dtype=np.float32)
    bits=value.view(np.uint32)
    np.copyto(bits,CANONICAL_NAN,where=(bits&np.uint32(0x7fffffff))>np.uint32(0x7f800000))
    return value

def check_host_fp32():
    """Read-only arithmetic probes; never modify rounding/FTZ process settings."""
    probes=[('add',0x3f800000,0x33800000,0x3f800000),
      ('add',0x3f800001,0x33800000,0x3f800002),
      ('add',0x00800000,0x807fffff,0x00000001),
      ('mul',0x00800000,0x3f000000,0x00400000),
      ('mul',0x00000001,0x3f800000,0x00000001),
      ('mul',0x00000001,0x3f000000,0x00000000),
      ('mul',0x80000001,0x3f000000,0x80000000),
      ('add',0x80000000,0x80000000,0x80000000),
      ('add',0x3f800000,0xbf800000,0x00000000)]
    with np.errstate(all='ignore'):
        for op,a,b,expected in probes:
            x=np.asarray([a],np.uint32).view(np.float32);y=np.asarray([b],np.uint32).view(np.float32)
            value=(np.add if op=='add' else np.multiply)(x,y,dtype=np.float32)
            if int(value.view(np.uint32)[0])!=expected:raise RuntimeError('HostFP32 does not satisfy frozen RNE/gradual/signedzero contract: '+op)
    return {'RNE':True,'gradual_underflow':True,'signed_zero':True,'probe_count':len(probes)}

def fp32_binary_bits(a,b,*,operation):
    """Vectorized independently rounded FP32 operation with canonical NaNs."""
    check_host_fp32()
    a=np.asarray(a);b=np.asarray(b)
    if a.dtype!=np.uint32 or b.dtype!=np.uint32:raise ValueError('Unsigned32 FP32 bit arrays required')
    if operation not in ('add','mul'):raise ValueError('operation must be add or mul')
    with np.errstate(all='ignore'):
        result=(np.add if operation=='add' else np.multiply)(a.view(np.float32),b.view(np.float32),dtype=np.float32)
    return _canonicalize(result).view(np.uint32)

def striped_matmul(A,W):
    """A[M,K] and W[N,K] unsigned16 BF16 bits -> C[M,N] unsigned32 bits.

    K is traversed in increasing order; partial[k%8]=round(product+partial).
    No hidden casts of floating arrays or integer narrowing are accepted.
    Memory is O(8*M*N + (M+N)*K), not O(M*N*K).
    """
    check_host_fp32()
    A=np.asarray(A);W=np.asarray(W)
    if A.dtype!=np.uint16 or W.dtype!=np.uint16 or A.ndim!=2 or W.ndim!=2:raise ValueError('A[M,K]/W[N,K] unsigned16 BF16 encodings required')
    if A.shape[1]!=W.shape[1]:raise ValueError('K mismatch')
    M,K=A.shape;N=W.shape[0]
    af=(A.astype(np.uint32)<<16).view(np.float32);wf=(W.astype(np.uint32)<<16).view(np.float32)
    partial=np.zeros((8,M,N),dtype=np.float32);product=np.empty((M,N),dtype=np.float32)
    with np.errstate(all='ignore'):
        for k in range(K):
            np.multiply(af[:,k,None],wf[None,:,k],out=product)
            _canonicalize(product)
            np.add(product,partial[k%8],out=partial[k%8])
            _canonicalize(partial[k%8])
        for width in (4,2,1):
            # Copy avoids overlapping array ufunc writes and keeps tree operands.
            reduced=np.add(partial[:2*width:2],partial[1:2*width:2],dtype=np.float32)
            _canonicalize(reduced);partial[:width]=reduced
    return partial[0].view(np.uint32).copy()

def striped_dot(a,b):
    """Scalar convenience adapter. Prefer striped_matmul for useful throughput."""
    a=list(a);b=list(b)
    if any(type(x) is not int or not 0<=x<65536 for x in a+b):raise ValueError('BF16 unsigned16 bit encoding required')
    return int(striped_matmul(np.asarray(a,np.uint16)[None,:],np.asarray(b,np.uint16)[None,:])[0,0])
