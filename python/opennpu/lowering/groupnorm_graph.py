"""Grouped OP19 lowering for the channel-first streaming GroupNorm profile."""

from dataclasses import dataclass
import struct
from typing import TYPE_CHECKING

from opennpu.scheduler.engine_graph import CAPACITY, Engine, Span, TileCommand
from opennpu.ir.storage import DDRValue
from opennpu.isa.commands import broadcast_bias, dma_rows, dma_transfer
from opennpu.lowering.matmul import align
from opennpu.lowering.groupnorm import GroupNormStreamConfig, PROFILE, reciprocal_rne

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class StreamGroupNormOp:
    """Normalize channel-first rows containing all spatial elements."""

    inputs: tuple[str, str, str]
    output: 'Tensor'
    groups: int
    epsilon_bits: int
    profile: str = PROFILE


def geometry(op, source, gamma, beta):
    if (op.profile != PROFILE or source.dtype != 'fp32' or len(source.shape) != 2
            or op.output.shape != source.shape or op.output.dtype not in ('fp32', 'bf16')):
        raise ValueError('Streaming GroupNorm needs channel-first FP32 input')
    channels, spatial = source.shape
    if (type(op.groups) is not int or not 1 <= op.groups <= channels or channels % op.groups
            or gamma.dtype != 'fp32' or beta.dtype != 'fp32'
            or gamma.shape != (1, channels) or beta.shape != gamma.shape):
        raise ValueError('Streaming GroupNorm needs one FP32 affine value per channel')
    if source.row_bytes % 16 or op.output.row_bytes % 16:
        raise ValueError('Streaming GroupNorm needs aligned spatial rows')
    return GroupNormStreamConfig(channels // op.groups, spatial,
                                 channels // op.groups * spatial, op.epsilon_bits).validate()


def lower_stream_groupnorm(op, config, source, affine, output, *, storage, overlap):
    """Execute one complete channel group at a time without changing its tree."""
    channels, spatial, length = config.channels, config.spatial, config.length
    input_bytes, param_bytes = 4 * length, align(4 * channels, 16)
    gamma, beta = input_bytes, input_bytes + param_bytes
    result = input_bytes + 2 * param_bytes
    cast = op.output.dtype == 'bf16'
    unit = result + input_bytes
    rounded = unit + 4 * spatial
    need = rounded + 2 * length if cast else result + input_bytes
    if need > min(CAPACITY['X0'], CAPACITY['X1']):
        raise ValueError('A complete GroupNorm group exceeds the X bank capacity')
    unit_ddr = storage.place(struct.pack('<I', 0x3f800000) * spatial) if cast else None

    packed_affine = []
    for raw in affine:
        if not isinstance(raw, (bytes, bytearray, memoryview)) or len(raw) != 4 * channels * op.groups:
            raise ValueError('Streaming GroupNorm affine requires packed constant channel values')
        packed_affine.append(storage.place(b''.join(
            bytes(raw[start:start+4*channels]).ljust(param_bytes, b'\0')
            for start in range(0, len(raw), 4*channels)
        )))

    for index in range(op.groups):
        first = index * channels
        group = f'X{index % 2 if overlap else 0}'
        tag = f'{op.output.name}.{index}'
        yield dma_rows(tag+'.input', group=group, sram=0, ddr=source.address+first*source.pitch,
                       rows=channels, row_bytes=4*spatial, sram_pitch=4*spatial, ddr_pitch=source.pitch)
        for name, ddr, sram in zip(('gamma', 'beta'), packed_affine, (gamma, beta), strict=True):
            yield dma_transfer(tag+'.'+name, group=group, sram=sram,
                               ddr=ddr+index*param_bytes, size=param_bytes)
        payload = (19, int(group == 'X1'), channels, spatial, 0, gamma, result, beta,
                   length, config.epsilon, reciprocal_rne(length))
        reads = (Span(group, 0, input_bytes), Span(group, gamma, gamma+param_bytes),
                 Span(group, beta, beta+param_bytes))
        yield TileCommand(tag+'.normalize', Engine.COMP, payload, reads,
                          (Span(group, result, result+input_bytes),))
        local = result
        if cast:
            yield dma_transfer(tag+'.unit', group=group, sram=unit, ddr=unit_ddr, size=4*spatial)
            # Exact multiply by one retains signed zero prior to BF16 RNE.
            yield broadcast_bias(tag+'.cast', group=group, rows=channels, columns=spatial,
                                 a=result, bias=unit, c=rounded, a_stride=4*spatial,
                                 c_stride=2*spatial, bf16=True, multiply=True)
            local = rounded
        yield dma_rows(tag+'.output', group=group, sram=local, ddr=output.address+first*output.pitch,
                       rows=channels, row_bytes=output.row_bytes, sram_pitch=output.row_bytes,
                       ddr_pitch=output.pitch, store=True)
