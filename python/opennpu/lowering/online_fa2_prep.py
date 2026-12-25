"""Descriptor for the directed online Attention probability producer."""

from dataclasses import replace

from opennpu.scheduler.engine_graph import Span
from opennpu.isa.commands import softmax_rows
from opennpu.lowering.online_fa2 import NEG_INF, TILE_KEYS


def raw_weights(name, *, group, length, scores, weights, score_stride,
                weight_stride, prior_max, mask=None, mask_stride=0):
    """Produce one row of BF16 exp(score-max(prior_max, tile_max)).

    The prior maximum is an immediate in this experimental descriptor. It
    proves the weight/PE contract without declaring cross-tile residency.
    """
    if not 1 <= length <= TILE_KEYS or not 0 <= prior_max <= 0xffffffff:
        raise ValueError('Invalid online weight tile or maximum')
    if prior_max != NEG_INF and (prior_max & 0x7f800000) == 0x7f800000:
        raise ValueError('Expected a finite prior maximum or negative infinity')
    base = softmax_rows(name,group=group,rows=1,length=length,scores=scores,
                        prob=weights,score_stride=score_stride,prob_stride=weight_stride,
                        mask=mask,mask_stride=mask_stride)
    return replace(base,payload=(base.payload[0],base.payload[1]|128,*base.payload[2:],prior_max))


def resident_weights(name, *, state, initialize=False, accumulate=False, finalize=False, rows=1, **operands):
    """Fetch and replace one aligned state word in the same X group."""
    base = raw_weights(name,prior_max=NEG_INF,**operands)
    if not 1<=rows<=8 or state < 0 or state % 16 or (finalize and not accumulate):
        raise ValueError('Online statistics require one aligned SRAM word')
    if rows>1:
        base = softmax_rows(name,group=operands['group'],rows=rows,length=operands['length'],
            scores=operands['scores'],prob=operands['weights'],score_stride=operands['score_stride'],
            prob_stride=operands['weight_stride'],mask=operands.get('mask'),mask_stride=operands.get('mask_stride',0))
        base = replace(base,payload=(base.payload[0],base.payload[1]|128,*base.payload[2:]))
    lease = Span(operands['group'],state,state+32*(rows-1)+16)
    write = Span(lease.space,lease.start,lease.end+16*int(finalize))
    if any(v.start < write.end and write.start < v.end for v in (*base.reads,*base.writes)):
        raise ValueError('Online state overlaps a weight, score or mask row')
    return replace(base,payload=(base.payload[0],base.payload[1]|256,*base.payload[2:10],
                                 state,int(initialize)|(int(accumulate)<<1)|(int(finalize)<<2)),
                   reads=base.reads if initialize else (*base.reads,lease),
                   writes=(*base.writes,write))
