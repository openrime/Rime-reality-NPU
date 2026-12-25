"""Keep private Q/K/V in SRAM from projection through full vision attention.

The lowering matches the baked 1024-token, D64, M32 public descriptor family,
including both supported epilogues. Pass a region whose intermediate DDR
tensors have no users beyond this head and are not externally observable.
"""
from dataclasses import dataclass

from opennpu.lowering.affine18 import Affine18
from opennpu.lowering.matrix_b_pair_layout import pack_b_pairs

ROWS = 1024
BLOCK = 32
DIM = 64
ROW_BYTES = DIM * 2
TILE_BYTES = BLOCK * ROW_BYTES
HEAD_BYTES = ROWS * ROW_BYTES
KVQ = (0xa2000, 0, 0xe0000)  # Q, unscaled K and V, respectively.
SCALE = 0x82000
FP32_PROB = 0x82000  # Shares the dead scale staging space, after K scaling.


def check(condition, message):
    if not condition:
        raise ValueError(message)


def edits(words, **fields):
    result = list(words)
    for field, value in fields.items():
        result[int(field[1:])] = value
    return tuple(result)


def ops(words):
    return tuple(w[2] for w in words)


@dataclass(frozen=True)
class Head:
    projection: tuple
    attention: tuple
    qkv_ddr: tuple
    fused: tuple

    @property
    def baseline(self):
        return self.projection + self.attention

    @property
    def removed_write_bytes(self):
        return sum(w[6] for w in self.projection if w[2] == 5)

    @property
    def removed_read_bytes(self):
        return self.removed_write_bytes


@dataclass(frozen=True)
class PairedBMatmul:
    """A matrix IR instruction which requires the paired-panel reader."""
    words: tuple

    @property
    def first_bank_row(self):
        return self.words[8] // 64

    @property
    def pair_stride_rows(self):
        return self.words[5] // 16

    @property
    def pairs(self):
        return self.words[6] // 2


def pair_vision_value(query_blocks, *, value_stream=False):
    """Prefer a paired V panel when the measured vision layout cost amortizes.

    This profile is for the shared OP2 provider at a 2:1 matrix/shell clock
    ratio and the 32-query, 1024-key, 64-wide shape in this lowering.
    One- and four-block public replays fit 49,185 setup cycles and 11,274
    cycles saved per block. A fifth block verified the crossover. With the
    streaming layout producer, identical one- and four-block replays put
    setup at 8,217 cycles including the additional descriptor.
    """
    return query_blocks * 11274 > (8217 if value_stream else 49185)


def plan_paired_b_head(head, *, value_stream=False):
    """Carry the two-K consumer contract through the private visual head.

    PairedBMatmul nodes must be lowered onto a target with the paired reader.
    Ordinary op2 keeps its current row-major B contract.
    """
    k_scaled, k_packed, v_packed = 0x60000, 0x40000, 0x20000
    result = []
    qk = av = 0
    pair_value = pair_vision_value(ROWS // BLOCK,value_stream=value_stream)
    ready = False
    for words in head.fused:
        if not ready and words[2] == 18 and words[4:6] == (k_scaled, k_packed):
            old = Affine18.from_words(list(words))
            check((old.shape, old.strides, old.element_bytes) == ((DIM, ROWS), (2, ROW_BYTES), 2),
                  'Expected the private scaled-key transpose')
            result.append(tuple(pack_b_pairs(
                k=DIM, n=ROWS, source=k_scaled, destination=k_packed, k_stride=2, n_stride=ROW_BYTES,
            ).words()))
            if pair_value:
                result.append(tuple(pack_b_pairs(
                    k=ROWS, n=DIM, source=KVQ[2], destination=v_packed, k_stride=ROW_BYTES, n_stride=2,
                ).words()))
            ready = True
        elif ready and words[2] == 2:
            if words[4:7] == (BLOCK, ROWS, DIM) and words[8] == k_packed:
                qk += 1
            elif words[4:7] == (BLOCK, DIM, ROWS) and words[8] == KVQ[2]:
                av += 1
                if not pair_value:
                    result.append(words)
                    continue
                words = edits(words, w8=v_packed)
            else:
                raise ValueError('Unexpected matrix consumer after visual B layout')
            result.append(PairedBMatmul(words))
        else:
            result.append(words)
    check(ready and qk == av == ROWS // BLOCK, 'Incomplete paired visual head')
    return tuple(result)


def lower_head(projection, attention, *, private):
    """Reorder one head after liveness analysis, returning unsupported shapes as errors."""
    check(private, 'Q/K/V must be private to this head')
    projection, attention = tuple(map(tuple, projection)), tuple(map(tuple, attention))
    check(ops(projection[:2]) == (4,4) and projection[0][5:7] == (0x3c000,0x48000)
          and projection[1][5:7] == (0x86000,0x300), 'Projection setup differs')
    check(ops(attention[:5]) == (4,4,4,13,18),
          'Expected shared-K BF16 attention schedule')
    q_load = attention[5][4]
    k_load, v_load, scale_load = attention[:3]
    qkv_ddr = q_load,k_load[4],v_load[4]
    check((k_load[5:7],v_load[5:7],scale_load[5:7]) ==
          ((0,HEAD_BYTES),(0x20000,HEAD_BYTES),(0xe0000,4096)), 'Attention loads differ')
    check(attention[3][4:13] == (64,1024,0,0xe0000,0x60000,2048,0,2048,10),
          'Key BF16 scaling differs')
    transpose = Affine18.from_words(list(attention[4]))
    check((transpose.source,transpose.destination,transpose.shape,transpose.strides,transpose.element_bytes) ==
          (0x60000,0x40000,(DIM,ROWS),(2,ROW_BYTES),2), 'Key transpose differs')

    kept = list(projection[:2])
    pos = 2
    for row in range(0,ROWS,BLOCK):
        load, gemm, bias = projection[pos:pos+3]
        check(ops((load,gemm,bias)) == (4,2,13) and load[5:7]==(0x30000,49152) and
              gemm[4:14] == (BLOCK,3*DIM,768,0x30000,0x3c000,0x88000,1536,384,768,2),
              'Projection operands or SRAM liveness differ')
        kept.extend((load,gemm))
        if bias[5] == 3*DIM:
            check(bias[4:13] == (BLOCK,3*DIM,0x88000,0x86000,0x90000,768,0,384,3),
                  'Unexpected interleaved QKV bias epilogue')
            kept.append(bias)
            pos += 3
            data_op = 18
        else:
            pos += 2
            data_op = 13

        for branch,(resident,external) in enumerate(zip(KVQ,qkv_ddr,strict=True)):
            producer, store = projection[pos:pos+2]
            check(ops((producer,store)) == (data_op,5) and store[4:11] ==
                  (0x94000,external+row*ROW_BYTES,TILE_BYTES,1,0,0,1),
                  'Projection must write precisely the attention input')
            if data_op == 13:
                check(producer[4:13] == (BLOCK,DIM,0x88000+branch*256,0x86000+branch*256,0x94000,768,0,128,3),
                      'Unexpected planar QKV bias epilogue')
                dest_field = 'w8'
            else:
                affine = Affine18.from_words(list(producer))
                check((affine.source,affine.destination,affine.shape,affine.strides,affine.element_bytes) ==
                      (0x90000+branch*ROW_BYTES,0x94000,(BLOCK,DIM),(3*ROW_BYTES,2),2),
                      'Unexpected interleaved QKV split')
                dest_field = 'w5'
            kept.append(edits(producer,**{dest_field:resident+row*ROW_BYTES}))
            pos += 2
    check(pos == len(projection), 'Unused projection instructions')
    kept += [edits(scale_load,w5=SCALE),edits(attention[3],w7=SCALE),attention[4]]
    pos = 5
    for row in range(0,ROWS,BLOCK):
        load, score, softmax = attention[pos:pos+3]
        pos += 3
        check(ops((load,score,softmax)) == (4,2,15) and
              load[4:7] == (q_load+row*ROW_BYTES,0x60000,TILE_BYTES) and
              score[4:14] == (BLOCK,ROWS,DIM,0x60000,0x40000,0x62000,128,2048,4096,2),
              'Attention query and score shape differ')
        kept.append(edits(score,w7=KVQ[0]+row*ROW_BYTES))
        if softmax[7]==0xa2000:
            probability_cast = attention[pos]
            pos += 1
            check(softmax[4:15] == (BLOCK,ROWS,0x62000,0xa2000,0,4096,4096,0,0,0,0) and
                  probability_cast[2:9] == (9,probability_cast[3],BLOCK*ROWS,0xa2000,0xc2000,1,1),
                  'Unexpected FP32 probability handoff')
            kept += [edits(softmax,w7=FP32_PROB),edits(probability_cast,w5=FP32_PROB)]
        else:
            check(softmax[4:15] == (BLOCK,ROWS,0x62000,0xc2000,0,4096,2048,0,0,1,0),
                  'Unexpected BF16 probability handoff')
            kept.append(softmax)
        value, cast, out = attention[pos:pos+3]
        pos += 3
        check(ops((value,cast,out)) == (2,9,5) and
              value[4:14] == (BLOCK,DIM,ROWS,0xc2000,0x20000,0xd2000,2048,128,256,2) and
              cast[4:9] == (BLOCK*DIM,0xd2000,0xd4000,1,1) and
              out[4]==0xd4000 and out[6:11] == (128,BLOCK,128,1536,1),
              'Attention shape, rounding, or SRAM liveness differs')
        kept.extend((edits(value,w8=KVQ[2]),cast,out))
    check(pos == len(attention), 'Unused attention instructions')
    # The tile emitter never clears SRAM on a page boundary. The largest
    # active byte is the last V byte. A caller must choose the 1 MiB target.
    return Head(projection,attention,qkv_ddr,tuple(kept))
