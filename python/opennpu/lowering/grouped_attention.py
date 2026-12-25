"""Plan paired QK, exact Softmax and AV over independently leased query slots."""

from dataclasses import dataclass

from opennpu.isa.commands import broadcast_bias, paired_projection, softmax_rows
from opennpu.lowering.matmul import align


@dataclass(frozen=True)
class QuerySlot:
    group: str
    query: int
    scores: int
    probabilities_fp32: int
    probabilities: int
    context: int
    identity: int


@dataclass(frozen=True)
class ScoreScale:
    """FP32 broadcast multiplier and disjoint destination for scaled logits."""

    multiplier: int
    result: int


@dataclass(frozen=True)
class ScoreBias:
    """Per-query FP32 additive bias, evaluated after an explicit score scale."""

    operand: int
    result: int


def half_split_rope(name, *, group, rows, width, source, cosine, sine, negative_sine,
                    direct, cross_low, cross_high, result, stride, source_stride=None):
    """Lower [-x_hi, x_lo] rotation, rounding each product and the sum to BF16.

    All arguments are byte addresses. The two cross products occupy compact
    independent planes so conservative pitched-span checks do not alias them.
    The last two operations write separate halves of the same output rows.
    """
    if width < 16 or width % 16:
        raise ValueError('Half-split RoPE needs two separately aligned BF16 halves')
    half = width // 2
    full_bytes, half_bytes = 2 * width, width
    if stride < full_bytes or stride % 16:
        raise ValueError('Half-split RoPE needs an aligned source/table stride')
    source_stride = stride if source_stride is None else source_stride

    def binary(suffix, columns, a, b, c, a_pitch, b_pitch, c_pitch, *, mul=False):
        return broadcast_bias(f'{name}_{suffix}',group=group,rows=rows,columns=columns,
                              a=a,bias=b,c=c,a_stride=a_pitch,b_stride=b_pitch,c_stride=c_pitch,
                              bf16=True,a_bf16=True,b_bf16=True,multiply=mul)

    return (
        binary('direct',width,source,cosine,direct,source_stride,stride,full_bytes,mul=True),
        binary('cross_low',half,source+half_bytes,negative_sine,cross_low,
               source_stride,stride,half_bytes,mul=True),
        binary('cross_high',half,source,sine+half_bytes,cross_high,
               source_stride,stride,half_bytes,mul=True),
        binary('result_low',half,direct,cross_low,result,full_bytes,half_bytes,full_bytes),
        binary('result_high',half,direct+half_bytes,cross_high,result+half_bytes,
               full_bytes,half_bytes,full_bytes),
    )


def attention_stripe(name, slot, *, rows, columns, head_width, key, value, weight_group,
                     scale_shift, mask=None, mask_stride=0, context_group=None, context_stride=None,
                     direct_probability=False, score_scale=None, value_group=None, ordered_sum=False,
                     max_keys=1024, score_bias=None):
    """Keep the FP32 Softmax profile before round-to-BF16 and paired AV.

    The caller owns the Q input and immutable paired K/V extents. It must
    initialize the BF16 probability tail when AV K rounds up. The score
    and probability rows share the same logical number of keys.
    """
    if max_keys not in (1024, 1152) or not 1 <= columns <= max_keys:
        raise ValueError('Invalid grouped attention key count')
    score_columns = (columns+15) & ~15
    reduction = (columns+31) & ~31
    score_stride = 4*score_columns
    probability_stride = 2*reduction
    x = slot.group
    # K for the paired reader and N for writeback have different alignments.
    # The binding pass must materialize these zero tails; the logical width
    # remains the input to the score scale and the external context view.
    qk_depth = align(head_width, 32)
    av_width = align(head_width, 16)
    qk = paired_projection(f'{name}_qk',m=rows,n=score_columns,k=qk_depth,
                           a_group=x,b_group=weight_group,c_group=x,
                           a=slot.query,b=key,c=slot.scores,c_stride=score_stride)
    scales = ()
    scores = slot.scores
    if score_scale is not None:
        if scale_shift:
            raise ValueError('Choose exactly one Attention scaling operation')
        scores = score_scale.result
        scales = (broadcast_bias(f'{name}_scale',group=x,rows=rows,columns=columns,
                                 a=slot.scores,bias=score_scale.multiplier,c=scores,
                                 a_stride=score_stride,c_stride=score_stride,bf16=False,multiply=True),)
    adds = ()
    if score_bias is not None:
        if scale_shift:
            raise ValueError('Additive score bias requires a scale before the addition')
        adds = (broadcast_bias(f'{name}_score_bias',group=x,rows=rows,columns=columns,
                              a=scores,bias=score_bias.operand,c=score_bias.result,
                              a_stride=score_stride,b_stride=score_stride,c_stride=score_stride,
                              bf16=False),)
        scores = score_bias.result
    softmax = softmax_rows(f'{name}_softmax',group=x,rows=rows,length=columns,
                           scores=scores,
                           prob=slot.probabilities if direct_probability else slot.probabilities_fp32,
                           bf16=direct_probability, score_stride=score_stride,
                           prob_stride=probability_stride if direct_probability else score_stride,shift=scale_shift,
                           mask=mask,mask_stride=mask_stride,ordered_sum=ordered_sum,max_keys=max_keys)
    av = paired_projection(f'{name}_av',m=rows,n=av_width,k=reduction,
                           a_group=x,b_group=value_group or weight_group,c_group=context_group or x,
                           a=slot.probabilities,b=value,c=slot.context,
                           c_stride=context_stride or 2*av_width,bf16=True)
    if direct_probability:
        # The BF16 writer owns the touched final word. The caller still owns
        # zero initialization of untouched AV padding and FP32 observability.
        return qk,*scales,*adds,softmax,av
    rounding = broadcast_bias(f'{name}_probability_cast',group=x,rows=rows,columns=columns,
                              a=slot.probabilities_fp32,bias=slot.identity,c=slot.probabilities,
                              a_stride=score_stride,c_stride=probability_stride,bf16=True,multiply=True)
    return qk,*scales,*adds,softmax,rounding,av


def interleave_stripes(stripes):
    """Put the next independent QK in front of AV while COMP processes P."""
    stream = []
    for first in range(0,len(stripes),2):
        pair = stripes[first:first+2]
        if len(pair)==2 and pair[0][1].reads[0].space==pair[1][1].reads[0].space:
            raise ValueError('Concurrent query stripes need independent X groups')
        for stripe in pair:
            stream.extend(stripe[:-1])
        for stripe in pair:
            stream.append(stripe[-1])
    return stream
