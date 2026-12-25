"""Lower token-major adjacent-pair RoPE with shared FP32 coefficient rows."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from opennpu.lowering.adjacent_rope import AdjacentRoPE, PROFILE, RowView
from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import adjacent_rope, dma_rows, rmsnorm_rows

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class AdjacentRoPEOp:
    """Rotate every head with the same cosine and sine table per active row."""

    inputs: tuple[str, str, str]
    output: 'Tensor'
    head_width: int
    prefix_rows: int = 0
    profile: str = PROFILE
    # Static tables use the default lowering unless a hardware profile is bound.
    static_profile: str | None = None
    static_pairs: tuple[bytes, bytes] | None = None


def _transfer(name, value, start, rows, group, sram, *, store=False):
    return dma_rows(name, group=group, sram=sram, ddr=value.address + start * value.pitch,
                    rows=rows, row_bytes=value.row_bytes, sram_pitch=value.row_bytes,
                    ddr_pitch=value.pitch, store=store)


def _rotate_tile(op, cosine, sine, *, tag, group, start, count, prefix, pitch, source, result):
    active = count - prefix
    head_bytes = 2 * op.head_width
    cos_base = result + count * pitch
    sin_base = cos_base + active * head_bytes
    table_start = start + prefix - op.prefix_rows
    coefficients = op.static_pairs
    if coefficients is not None:
        from opennpu.lowering.templates import adjacent_commands
        from opennpu.scheduler.engine_graph import Span
        from dataclasses import replace
        if op.prefix_rows or prefix or cosine.arena is not sine.arena:
            raise ValueError('Static rotation requires complete coefficient tables in the same arena')
        pairs = []
        for operand, raw in zip((cosine, sine), coefficients):
            if operand.pitch != head_bytes or operand.rows * head_bytes != len(raw):
                raise ValueError('noncompact coefficient view')
            offset = operand.address + table_start*head_bytes
            value = raw[table_start*head_bytes:(table_start+count)*head_bytes]
            if value != bytes(operand.arena.image[offset:offset+len(value)]):
                raise ValueError('coefficient placement disagrees with graph')
            pairs.append(value)
        # Pin the entire source, destination and any high gamma row. One
        # table DMA serves every head. Never reclaim an inter-head hole.
        end0 = result + (count-1)*pitch + head_bytes
        live = [Span(group,0,result)] if result else []
        if end0 < cos_base:
            live.append(Span(group,end0,cos_base))
        if source:
            live.append(Span(group,CAPACITY[group]-head_bytes,CAPACITY[group]))
        cmds = adjacent_commands(tag, cosine.arena, rows=count, cols=op.head_width,
                                 x=source, y=result, group=group, layout='adjacent',
                                 static=True, hw_profile=op.static_profile,
                                 x_pitch=pitch, y_pitch=pitch,
                                 reserved=live, cosine=pairs[0], sine=pairs[1])
        for c in cmds:
            if c.payload[0] == 4:
                yield c
                continue
            for lane in range(0, pitch, head_bytes):
                def adjust(r):
                    return Span(group,r.start+lane,r.end+lane)
                p = list(c.payload)
                p[4] += lane
                p[5] += lane
                yield replace(c, name=f'{c.name}.head{lane//head_bytes}',payload=tuple(p),
                              reads=(adjust(c.reads[0]),*c.reads[1:]),
                              writes=(adjust(c.writes[0]),))
        return
    yield _transfer(tag + '.cos', cosine, table_start, active, group, cos_base)
    yield _transfer(tag + '.sin', sine, table_start, active, group, sin_base)
    for head, lane in enumerate(range(0, pitch, head_bytes)):
        yield adjacent_rope(f'{tag}.head{head}', group=group, operation=AdjacentRoPE(
            RowView('bf16', count, op.head_width, source + lane, pitch),
            RowView('bf16', count, op.head_width, result + lane, pitch),
            RowView('fp32', active, op.head_width // 2, cos_base, head_bytes),
            RowView('fp32', active, op.head_width // 2, sin_base, head_bytes),
            prefix_rows=prefix, numeric_profile=op.profile,
        ))


def lower_resident_rms_rope(op, source, gamma, cosine, sine, output, *, epsilon_bits,
                            post_gamma, exact_newton, max_length, max_tile_rows, overlap):
    """Keep the OP3 output in a tile lease until OP11 and its store retire."""
    head_bytes = 2 * op.head_width
    pitch = source.row_bytes
    heads = pitch // head_bytes
    tile_rows = min(max_tile_rows, CAPACITY['X0'] // (3 * pitch + 2 * head_bytes),
                    65535 // heads)
    if not tile_rows:
        raise ValueError('RMSNorm and RoPE scratch cannot fit one token row')
    tile_rows = min(tile_rows, source.rows)
    gamma_at = CAPACITY['X0'] - head_bytes
    if tile_rows * (3 * pitch + 2 * head_bytes) > gamma_at:
        tile_rows -= 1
    if not tile_rows:
        raise ValueError('RMSNorm and RoPE scratch leaves no gamma space')
    for tile, start in enumerate(range(0, source.rows, tile_rows)):
        count = min(tile_rows, source.rows - start)
        prefix = min(count, max(0, op.prefix_rows - start))
        group = f'X{tile % 2 if overlap else 0}'
        tag = f'{op.output.name}.{start}'
        norm_at = count * pitch
        yield _transfer(tag + '.input', source, start, count, group, 0)
        yield _transfer(tag + '.gamma', gamma, 0, 1, group, gamma_at)
        yield rmsnorm_rows(tag + '.norm', group=group, rows=count * heads, length=op.head_width,
                           x=0, gamma=gamma_at, y=norm_at, x_stride=head_bytes, y_stride=head_bytes,
                           epsilon_bits=epsilon_bits, post_gamma=post_gamma, max_length=max_length,
                           exact_newton=exact_newton)
        result = norm_at
        if count > prefix:
            result += count * pitch
            yield from _rotate_tile(op, cosine, sine, tag=tag, group=group, start=start, count=count,
                                    prefix=prefix, pitch=pitch, source=norm_at, result=result)
        yield _transfer(tag + '.output', output, start, count, group, result, store=True)


def lower_adjacent_rope(op, source, cosine, sine, output, *, max_tile_rows, overlap):
    """Emit OP11 and DMA commands from checked DDR views."""
    head_bytes = 2 * op.head_width
    rows = source.rows
    pitch = source.row_bytes
    tile_rows = min(max_tile_rows, CAPACITY['X0'] // (2 * (pitch + head_bytes)))
    if not tile_rows:
        raise ValueError('Adjacent RoPE cannot place one token row in the X bank')

    for tile, start in enumerate(range(0, rows, tile_rows)):
        count = min(tile_rows, rows - start)
        prefix = min(count, max(0, op.prefix_rows - start))
        active = count - prefix
        group = f'X{tile % 2 if overlap else 0}'
        tag = f'{op.output.name}.{start}'
        yield _transfer(tag + '.input', source, start, count, group, 0)
        result = 0
        if active:
            result = count * pitch
            yield from _rotate_tile(op, cosine, sine, tag=tag, group=group, start=start, count=count,
                                    prefix=prefix, pitch=pitch, source=0, result=result)
        yield _transfer(tag + '.output', output, start, count, group, result, store=True)
