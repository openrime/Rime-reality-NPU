"""Lossless BF16 LOAD encoding, version 1. All words and beats are little endian.

Each 128-word packet begins with eight base exponent bytes, followed by eight
zero bytes. Groups in increasing word order carry either 32 original bytes
(header byte FF), or 16 sign/fraction bytes and eight low-even/high-odd delta
nibbles (base exponent 0..240). Zero-pad each packet to 16 bytes. The ordinary
LOAD remains available for any descriptor, including short tails.
"""
from dataclasses import dataclass



@dataclass(frozen=True)
class Transport:
    mode: str
    blocks: int
    wire: bytes


def encode_packets(data):
    import numpy as np
    if not data or len(data) % 256:
        raise ValueError('framed transport requires whole 128-word packets')
    words = np.frombuffer(data, dtype='<u2').reshape(-1, 8, 16)
    exponents = (words >> 7) & 255
    bases = np.minimum(exponents.min(axis=2), 240)
    compact = exponents.max(axis=2) - bases <= 15
    headers = np.where(compact, bases, 255).astype('u1')
    signs = ((words >> 8) & 128 | (words & 127)).astype('u1')
    delta = exponents - bases[:, :, None]
    nibbles = ((delta[:, :, 1::2] << 4) | delta[:, :, ::2]).astype('u1')
    wire = bytearray()
    for i, head in enumerate(headers):
        wire.extend(head.tobytes())
        wire.extend(bytes(8))
        for g, base in enumerate(head):
            if base == 255:
                wire.extend(words[i, g].tobytes())
            else:
                wire.extend(signs[i, g].tobytes())
                wire.extend(nibbles[i, g].tobytes())
        wire.extend(bytes(-len(wire) % 16))
    return bytes(wire)


def pack_load(data):
    """Select the ordinary LOAD unless the complete descriptor saves bytes."""
    if len(data) % 2:
        raise ValueError('BF16 payload must contain complete words')
    raw = bytes(data)
    if raw and len(raw) % 256 == 0:
        wire = encode_packets(raw)
        if len(wire) < len(raw):
            return Transport('bf16-packet-v1', len(raw) // 256, wire)
    return Transport('ordinary-load', 0, raw)

# Only the source address relocates. The destination is always an SRAM address.
MAGIC = 0x31465042
FEATURE_BIT = 4
DPB1_EXTENSION = 0x31425044
DPB1_FEATURE_BIT = 1 << 28
WIDE_LOAD = 'opennpu.op4.bpf1-dpb1.aw15.v1'
DPB1_MAX_PACKETS_PER_LANE = 4096


def load_wire_bytes(words, *, target=None):
    """Validate one ordinary or BPF1 descriptor and return its DDR extent."""
    if target not in (None, WIDE_LOAD):
        raise ValueError('Unknown LOAD target capability')
    capacity = 2 << 20 if target == WIDE_LOAD else 1 << 20
    if len(words)!=16 or tuple(words[:3])!=(0x4e314431,1,4) or words[3]>>16:
        raise ValueError('invalid LOAD descriptor header')
    source, dst, expanded = words[4:7]
    if (source|dst|expanded)&15 or source < 0 or dst < 0 or expanded <= 0 or dst+expanded>capacity:
        raise ValueError('invalid SRAM LOAD alignment or range')
    if any(words[7:]):
        wire=words[7]
        if (words[8]!=MAGIC or any(words[9:]) or expanded%256 or
                not 0<wire<expanded or wire%16 or wire<208*(expanded//256)):
            raise ValueError('invalid BPF1 descriptor')
    else:
        wire=expanded
    if source+wire>1<<32:
        raise ValueError('LOAD outside 32-bit DDR')
    return wire


def load_transport(words, *, target=None):
    """Return wire bytes and the optional split as (left bytes, left packets)."""
    if len(words) != 16 or words[9] != DPB1_EXTENSION:
        return load_wire_bytes(words, target=target), None
    wire = load_wire_bytes(tuple(words[:9]) + (0,)*7, target=target)
    left, packets = words[10:12]
    total_packets = words[6] // 256
    if (words[8] != MAGIC or any(words[12:]) or left % 16 or
            not 0 < packets < total_packets or not 0 < left < wire or
            left < 208*packets or wire-left < 208*(total_packets-packets)):
        raise ValueError('invalid DPB1 packet split geometry')
    if max(packets, total_packets-packets) > DPB1_MAX_PACKETS_PER_LANE:
        raise ValueError('DPB1 lane exceeds the 4096-packet limit')
    return wire, (left, packets)


def encode_descriptor(words, address, code, *, target=None):
    result=list(words)
    if any(words[7:]) or words[2]!=4:
        raise ValueError('expected ordinary LOAD')
    if code.mode=='bf16-packet-v1':
        if words[6]!=code.blocks*256:
            raise ValueError('block geometry differs from destination extent')
        result[4],result[7],result[8]=address,len(code.wire),MAGIC
    if load_wire_bytes(result, target=target)!=len(code.wire):
        raise ValueError('descriptor length differs from packed stream')
    return tuple(result)


def unpack_packets(wire, blocks):
    """Parse the encoded byte stream independently of the encoder's metadata."""
    import numpy as np
    if not blocks or len(wire)%16:
        raise ValueError('incomplete BPF1 descriptor')
    cursor=0
    offsets=[]
    for _ in range(blocks):
        if cursor+16>len(wire):
            raise ValueError('truncated packet header')
        bases=wire[cursor:cursor+8]
        if wire[cursor+8:cursor+16]!=bytes(8) or any(240<b<255 for b in bases):
            raise ValueError('invalid packet header')
        offsets.append(cursor)
        n=256-8*sum(b!=255 for b in bases)
        end=cursor+16+n
        cursor=(end+15)&~15
        if cursor>len(wire) or any(wire[end:cursor]):
            raise ValueError('truncated packet or nonzero padding')
    if cursor!=len(wire):
        raise ValueError('unused bytes following final packet')
    data=np.frombuffer(wire,dtype='u1')
    header=np.array(offsets,dtype=np.int64)[:,None]
    bases=data[header+np.arange(8)]
    width=np.where(bases==255,32,24)
    group=header+16+np.cumsum(width,axis=1)-width
    result=np.empty((blocks,8,16),dtype='<u2')
    pos=np.arange(16)
    for raw in (False,True):
        choose=(bases==255)==raw
        starts=group[choose,None]
        if raw:
            lo=data[starts+2*pos].astype('<u2')
            result[choose]=lo | (data[starts+2*pos+1].astype('<u2')<<8)
        else:
            sf=data[starts+pos].astype('<u2')
            delta=(data[starts+16+pos//2]>>(4*(pos%2)))&15
            result[choose]=((sf&128)<<8)|((bases[choose,None]+delta)<<7)|(sf&127)
    return result.tobytes()
