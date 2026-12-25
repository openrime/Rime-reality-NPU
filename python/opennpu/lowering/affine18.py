"""Public compact64B affine descriptor, bit-only production API.

No tensor/reference/oracle import. Frozen standalone96B API is unchanged.
"""
from dataclasses import dataclass
import math
import struct

CAPABILITY='opennpu.layout.affine18.compact-u16extent.bytes124.profile1.v1'
MAGIC=0x4e315331

@dataclass(frozen=True)
class Affine18:
 shape:tuple
 strides:tuple
 element_bytes:int
 source:int
 destination:int
 capacity:int=1<<20
 tag:int=1

 @property
 def elements(self):return math.prod(self.shape)
 @property
 def source_bytes(self):return sum((n-1)*s for n,s in zip(self.shape,self.strides))+self.element_bytes
 @property
 def output_bytes(self):return self.elements*self.element_bytes
 @property
 def source_end(self):return self.source+self.source_bytes
 @property
 def output_end(self):return self.destination+(self.output_bytes+15)//16*16

 def validate(self):
  if not 1<=len(self.shape)<=6 or len(self.shape)!=len(self.strides):raise ValueError('rank1..6 and matching strides')
  if any(type(v)is not int or not 1<=v<=65535 for v in self.shape):raise ValueError('Explicit unsigned16 extent1..65535; no truncation')
  if any(type(v)is not int or not 0<=v<1<<32 for v in(*self.strides,self.source,self.destination,self.capacity,self.tag))or self.tag>65535:raise ValueError('Unsigned32 fields/tag16')
  if type(self.element_bytes)is not int or self.element_bytes not in(1,2,4)or not self.capacity or self.capacity%64:raise ValueError('elementbytes1/2/4 and fourbank wholebeats')
  if self.source%self.element_bytes or self.destination%16 or any(s%self.element_bytes for s in self.strides):raise ValueError('Element source/strides and16Bdestination alignment')
  if self.source_end>self.capacity or self.output_end>self.capacity:raise ValueError('Full source/padded output span')
  if self.source//16*16<self.output_end and self.destination<(self.source_end+15)//16*16:raise ValueError('Outofplace physical bounding spans')
  return self

 def words(self):
  self.validate();pad=6-len(self.shape);ext=(1,)*pad+tuple(self.shape);stride=(0,)*pad+tuple(self.strides)
  packed=[ext[i]|ext[i+1]<<16 for i in(0,2,4)]
  log={1:0,2:1,4:2}[self.element_bytes];control=1<<16|log<<3|len(self.shape)
  return[MAGIC,1,18,self.tag,self.source,self.destination,*packed,*stride,control]

 def to_bytes(self):return struct.pack('<16I',*self.words())

 def native_words(self):
  """Exact zero-extension bridge to original N1Y1 descriptor, no new semantics."""
  self.validate();pad=6-len(self.shape)
  return[0x4e315931,1,1,self.tag,len(self.shape),self.element_bytes,self.source,self.destination,*([1]*pad),*self.shape,*([0]*pad),*self.strides,0,0,0,0]

 @classmethod
 def from_words(cls,words,*,capacity=1<<20):
  if len(words)!=16 or any(type(v)is not int or not 0<=v<1<<32 for v in words):raise ValueError('16uint32 descriptor')
  w=words;c=w[15];rank=c&7;log=(c>>3)&3
  if w[:3]!=[MAGIC,1,18]or w[3]>65535 or c>>16!=1 or c&0xffe0 or not 1<=rank<=6 or log>2:raise ValueError('op18/profile1 canonicalheader/control')
  ext=tuple((w[6+i//2]>>(16*(i%2)))&65535 for i in range(6));strides=tuple(w[9:15]);pad=6-rank
  if ext[:pad]!=(1,)*pad or strides[:pad]!=(0,)*pad:raise ValueError('Canonical inactive leadingdims')
  plan=cls(ext[pad:],strides[pad:],1<<log,w[4],w[5],capacity,w[3]).validate()
  if plan.words()!=w:raise ValueError('Canonical encoding roundtrip')
  return plan

 @classmethod
 def from_bytes(cls,data,*,capacity=1<<20):
  if type(data)is not bytes or len(data)!=64:raise ValueError('64B descriptor')
  return cls.from_words(list(struct.unpack('<16I',data)),capacity=capacity)
