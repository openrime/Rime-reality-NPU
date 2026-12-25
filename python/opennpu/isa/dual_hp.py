"""Lower a validated BPF1 LOAD into two ordered, independently decodable packet spans."""
from dataclasses import dataclass

from opennpu.isa.preflight import validate_payload
from opennpu.lowering.lossless_weight_load import (
    DPB1_EXTENSION as EXTENSION, DPB1_FEATURE_BIT as FEATURE, DPB1_MAX_PACKETS_PER_LANE,
    MAGIC, load_wire_bytes,
)


@dataclass(frozen=True)
class Stream:
    source: int
    wire_bytes: int
    destination: int
    blocks: int


def split_load(words, packed, *, target=None):
    length = load_wire_bytes(words, target=target)
    if words[8] != MAGIC or len(packed) != length or words[6] < 512:
        raise ValueError('Dual BPF1 requires at least two whole packets and the exact wire payload')
    blocks = words[6] // 256
    validate_payload(packed, blocks)
    # This scan follows variable packet lengths. Each subgroup is 24 or 32 bytes.
    offsets = [0]
    for _ in range(blocks):
        start = offsets[-1]
        raw_groups = packed[start:start + 8].count(255)
        offsets.append((start + 16 + 8*24 + 8*raw_groups + 15) & ~15)
    # Balance the wire bytes only within the cuts that both hardware lanes accept.
    first_cut = max(1, blocks - DPB1_MAX_PACKETS_PER_LANE)
    last_cut = min(blocks - 1, DPB1_MAX_PACKETS_PER_LANE)
    cut = min(range(first_cut, last_cut + 1), key=lambda n: abs(length - 2*offsets[n]))
    split = offsets[cut]
    if words[4] + length > 1<<32:
        raise ValueError('Source extends beyond the AXI address aperture')
    lanes = (Stream(words[4], split, words[5], cut),
             Stream(words[4]+split, length-split, words[5]+256*cut, blocks-cut))
    for lane in lanes:
        begin = lane.source-words[4]
        validate_payload(packed[begin:begin+lane.wire_bytes], lane.blocks)
    return lanes

def dual_descriptor(words, packed, *, target=None):
    # Word 4 is the only relocatable address. Word 10 is a byte count.
    left, _ = split_load(words, packed, target=target)
    return tuple([*words[:9], EXTENSION, left.wire_bytes, left.blocks, 0, 0, 0, 0])
