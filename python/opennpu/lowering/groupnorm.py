"""Production shape/stream contract only. No activation oracle imports."""
from dataclasses import dataclass
import struct

PROFILE='opennpu.groupnorm.originalx-3pass.fp32-tree8-context6-centered-nr2-channel-affine.v1'
MAGIC=0x4e314731

def reciprocal_rne(length):
    if type(length)is not int or not 1<=length<=131072:raise ValueError('length1..131072')
    exponent=-(length-1).bit_length();numerator=1<<(23-exponent);q,r=divmod(numerator,length)
    q+=2*r>length or(2*r==length and q&1)
    if q==1<<24:q>>=1;exponent+=1
    return((exponent+127)<<23)|(q&0x7fffff)

@dataclass(frozen=True)
class GroupNormStreamConfig:
    channels:int
    spatial:int
    length:int
    epsilon:int=0x358637bd
    tag:int=1

    def validate(self):
        if any(type(v)is not int or not 0<=v<1<<32 for v in vars(self).values()):raise ValueError('u32fields')
        if not 1<=self.channels<=64 or not self.spatial or not 1<=self.length<=131072 or self.channels*self.spatial!=self.length:raise ValueError('bounded_Cg_HW_L')
        if self.tag>65535 or not 0<self.epsilon<0x7f800000:raise ValueError('tag16positivefiniteepsilon')
        return self

    def words(self):
        self.validate();return[MAGIC,1,self.channels,self.spatial,self.length,self.epsilon,reciprocal_rne(self.length),self.tag]+[0]*8
    def to_bytes(self):return struct.pack('<16I',*self.words())

    @classmethod
    def from_bytes(cls,data):
        if len(data)!=64:raise ValueError('64Bnativeconfig')
        w=struct.unpack('<16I',data)
        if w[:2]!=(MAGIC,1)or any(w[8:]):raise ValueError('headerreserved')
        value=cls(w[2],w[3],w[4],w[5],w[7]).validate()
        if w[6]!=reciprocal_rne(value.length):raise ValueError('typedRNEreciprocal')
        return value
