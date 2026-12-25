"""Candidate raw-row SRAM->DDR callback, N1D1/v1/op5/profile1."""
from dataclasses import dataclass
import struct
@dataclass(frozen=True)
class StoreProgram:
    source:int
    destination:int
    row_bytes:int
    rows:int=1
    source_stride:int=0
    destination_stride:int=0
    tag:int=1
    def validate(self,capacity=1<<20):
        values=(self.source,self.destination,self.row_bytes,self.rows,self.source_stride,self.destination_stride,self.tag)
        if any(type(x) is not int or not 0<=x<1<<32 for x in values) or self.tag>65535:raise ValueError('unsigned32fields/tag16')
        if not self.rows or not self.row_bytes or (self.source|self.destination)&15:raise ValueError('nonempty16Balignedrowbase')
        padded=(self.row_bytes+15)&~15
        if self.rows==1:
            if self.source_stride or self.destination_stride:raise ValueError('canonical single-row strides0')
        elif (self.source_stride|self.destination_stride)&15 or min(self.source_stride,self.destination_stride)<padded:raise ValueError('nonoverlappingalignedrowstrides')
        if self.source+(self.rows-1)*self.source_stride+padded>capacity or self.destination+(self.rows-1)*self.destination_stride+padded>1<<32:raise ValueError('lastrowfullbusspan')
        return self
    def words(self,capacity=1<<20):
        self.validate(capacity)
        return [0x4e314431,1,5,self.tag,self.source,self.destination,self.row_bytes,self.rows,self.source_stride,self.destination_stride,1]+[0]*5
    def to_bytes(self,capacity=1<<20):return struct.pack('<16I',*self.words(capacity))
    @classmethod
    def from_bytes(cls,data,capacity=1<<20):
        if len(data)!=64:raise ValueError('64Bdescriptor')
        w=struct.unpack('<16I',data)
        if w[:3]!=(0x4e314431,1,5) or w[10]!=1 or any(w[11:]):raise ValueError('candidate5profile1header')
        return cls(w[4],w[5],w[6],w[7],w[8],w[9],w[3]).validate(capacity)
