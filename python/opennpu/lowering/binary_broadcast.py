"""Typed row broadcast Add/Mul, with independently specified FP32 operations."""
from dataclasses import dataclass
import hashlib
import struct

CAPABILITY = 'opennpu.binary.rowbroadcast.addmul.bf16-fp32.v1'
PROFILE = 'opennpu.binary.fp32-rne-canonicalnan.explicitcast.v1'


@dataclass(frozen=True)
class BinaryBroadcast:
    rows: int
    columns: int
    a_base: int
    b_base: int
    c_base: int
    a_stride: int
    b_stride: int
    c_stride: int
    a_fp32: bool = True
    b_fp32: bool = True
    c_fp32: bool = True
    multiply: bool = False
    tag: int = 1
    capacity: int = 1 << 20

    def validate(self):
        ints = (self.rows,self.columns,self.a_base,self.b_base,self.c_base,
                self.a_stride,self.b_stride,self.c_stride,self.tag,self.capacity)
        if any(type(v) is not int or not 0 <= v < 1 << 32 for v in ints):
            raise ValueError('Explicit unsigned physical fields required')
        if any(type(v) is not bool for v in (self.a_fp32,self.b_fp32,self.c_fp32,self.multiply)):
            raise ValueError('Explicit dtype and operation flags required')
        if self.rows*self.columns == 0 or self.rows*self.columns >= 1 << 32 or self.tag > 65535:
            raise ValueError('Positive bounded elements and 16bit tag required')
        if self.capacity % 64 or not self.capacity:
            raise ValueError('Whole four-bank capacity required')
        views=[]
        for base,stride,fp in [(self.a_base,self.a_stride,self.a_fp32),
                               (self.b_base,self.b_stride,self.b_fp32),
                               (self.c_base,self.c_stride,self.c_fp32)]:
            size=(self.columns*(4 if fp else 2)+15)//16*16
            if base % 16 or stride % 16 or (self.rows>1 and stride and stride<size):
                raise ValueError('Aligned nonoverlapping input rows required')
            end=base+(self.rows-1)*stride+size
            if end>self.capacity:
                raise ValueError('Full last-row span exceeds SRAM')
            views.append((base,end,size))
        if self.rows>1 and self.c_stride<views[2][2]:
            raise ValueError('Output rows cannot broadcast')
        for base,end,_ in views[:2]:
            if self.c_base<end and base<views[2][1]:
                raise ValueError('Out-of-place output spans required')
        return self

    def descriptor(self):
        self.validate()
        flags=int(self.a_fp32)|(int(self.b_fp32)<<1)|(int(self.c_fp32)<<2)|(int(self.multiply)<<3)
        return [0x4E314231,1,1,self.tag,self.rows,self.columns,self.a_base,self.b_base,
                self.c_base,self.a_stride,self.b_stride,self.c_stride,flags,0,0,0]


def compile_binary(spec, a_codes, b_codes):
    if spec.get('hardware_capability')!=CAPABILITY or spec.get('numeric_profile')!=PROFILE:
        raise ValueError('Explicit hardware capability and numeric profile required')
    plan=BinaryBroadcast(**spec['parameters']).validate()
    import numpy as np
    arrays=[]
    for values,fp,stride in [(a_codes,plan.a_fp32,plan.a_stride),(b_codes,plan.b_fp32,plan.b_stride)]:
        array=np.asarray(values)
        shape=(1 if stride==0 else plan.rows,plan.columns)
        if array.dtype!=np.dtype('uint32' if fp else 'uint16') or array.shape!=shape:
            raise ValueError('Input bit tensor must match physical rows and explicit dtype')
        arrays.append(array)
    image=bytearray((i*37+0xA5)&255 for i in range(plan.capacity))
    occupied={}
    for array,base,stride,width in [(arrays[0],plan.a_base,plan.a_stride,4 if plan.a_fp32 else 2),
                                    (arrays[1],plan.b_base,plan.b_stride,4 if plan.b_fp32 else 2)]:
        for row in range(len(array)):
            raw=array[row].astype('<u4' if width==4 else '<u2').tobytes()
            at=base+row*stride
            for k,v in enumerate(raw):
                if at+k in occupied and occupied[at+k]!=v:raise ValueError('Aliased input values disagree')
                occupied[at+k]=v
            image[at:at+len(raw)]=raw
    # Passive bit-exact oracle; not an execution memory operand.
    from opennpu.isa.numeric import fp32_add_bits,fp32_mul_bits,fp32_to_bf16_bits
    function=fp32_mul_bits if plan.multiply else fp32_add_bits
    expected=image.copy();out=np.empty((plan.rows,plan.columns),dtype='uint32' if plan.c_fp32 else 'uint16')
    for row in range(plan.rows):
        for col in range(plan.columns):
            a=int(arrays[0][0 if plan.a_stride==0 else row,col]);b=int(arrays[1][0 if plan.b_stride==0 else row,col])
            if not plan.a_fp32:a<<=16
            if not plan.b_fp32:b<<=16
            value=function(a,b)
            if not plan.c_fp32:value=fp32_to_bf16_bits(value)
            out[row,col]=value
        raw=out[row].astype('<u4' if plan.c_fp32 else '<u2').tobytes();at=plan.c_base+row*plan.c_stride
        expected[at:at+len(raw)]=raw
    counts=dict(A=plan.rows*((plan.columns*(4 if plan.a_fp32 else 2)+15)//16),
                B=plan.rows*((plan.columns*(4 if plan.b_fp32 else 2)+15)//16),
                W=plan.rows*((plan.columns*(4 if plan.c_fp32 else 2)+15)//16),
                elements=plan.rows*plan.columns,rows=plan.rows)
    info=dict(hardware_capability=CAPABILITY,numeric_profile=PROFILE,parameters=spec['parameters'],
              predicted_counts=counts,CPU_expanded_broadcast=False,runtime_CPU_intermediates=False,
              passive_reference_only=True,output_SHA256=hashlib.sha256(out.tobytes()).hexdigest())
    return info,struct.pack('<16I',*plan.descriptor()),bytes(image),bytes(expected),out
