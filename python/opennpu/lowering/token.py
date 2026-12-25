"""Lower token selection and embedding consumers on the grouped core."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.isa.commands import dma_indexed_row, dma_rows, dma_transfer, grouped_top1, rmsnorm_rows
from opennpu.lowering.matmul import align

if TYPE_CHECKING:
    from opennpu.ir.graph_ir import Tensor


@dataclass(frozen=True)
class TokenEmbeddingOp:
    """Gather BF16 rows by unsigned device IDs in input order."""

    inputs: tuple[str, str]
    output: 'Tensor'


@dataclass(frozen=True)
class TokenTop1Op:
    """Reduce one floating-point row to its U32 index using grouped OP12.

    Inputs are logits and a four-U32 seed word. The physical result word
    also contains the selected FP32 score and the final two seed words.
    """

    inputs: tuple[str, str]
    output: 'Tensor'


def lower_embedding_gather(arena, *, ids, table, embedding, page_limit):
    count, width = ids.rows, table.row_bytes
    arena.require(ids, count, 16)
    arena.require(table, table.rows, width)
    arena.require(embedding, count, width)
    if ids.pitch != 16 or embedding.overlaps(ids) or embedding.overlaps(table):
        raise ValueError('Embedding needs compact ID words and a separate result')
    rows_per_page = min(page_limit - 2, CAPACITY['X0'] // 16, CAPACITY['X1'] // width)
    if rows_per_page < 1:
        raise ValueError('Embedding needs room for an ID load, gather and store')
    for first in range(0, count, rows_per_page):
        rows = min(rows_per_page, count - first)
        commands = [dma_transfer('indices', group='X0', sram=0,
                                 ddr=ids.address + 16 * first, size=16 * rows)]
        commands.extend(
            dma_indexed_row(f'gather.{row}', index_group='X0', index=16 * row, group='X1',
                            sram=width * row, table=table.address, rows=table.rows,
                            row_stride=table.pitch, row_bytes=width)
            for row in range(rows))
        commands.append(dma_rows('embedding', group='X1', sram=0,
                                 ddr=embedding.address + first * embedding.pitch,
                                 rows=rows, row_bytes=width, sram_pitch=width,
                                 ddr_pitch=embedding.pitch, store=True))
        yield tuple(commands)


def lower_token_top1(arena, *, logits, count, dtype, seed, token):
    if dtype not in ('bf16','fp32') or type(count) is not int or count < 1:
        raise ValueError('Invalid token projection contract')
    size = align(count*(4 if dtype=='fp32' else 2),16)
    for value, rows, width in ((logits, 1, size), (seed, 1, 16), (token, 1, 16)):
        arena.require(value, rows, width)
    if token.overlaps(logits) or token.overlaps(seed):
        raise ValueError('Token writeback overlaps a live input')
    slot = size+48
    return (
        dma_transfer('logits',group='X0',sram=0,ddr=logits.address,size=size),
        dma_transfer('guard',group='X0',sram=slot,ddr=seed.address,size=16),
        grouped_top1('top1',group='X0',count=count,input_base=0,output_base=slot,dtype=dtype),
        dma_transfer('token',group='X0',sram=slot,ddr=token.address,size=16,store=True),
    )


def lower_token_embedding(arena, *, logits, count, dtype, table, seed, token, embedding):
    """Form one COMP-to-DMA dependency through the live SRAM token index."""
    arena.require(table, table.rows, table.row_bytes)
    arena.require(embedding, 1, table.row_bytes)
    if token.overlaps(table) or any(embedding.overlaps(value) for value in (logits, seed, table, token)):
        raise ValueError('Token and embedding writeback overlaps a live input or result')
    *top1, write_token = lower_token_top1(arena, logits=logits, count=count, dtype=dtype, seed=seed, token=token)
    return (
        *top1,
        dma_indexed_row('gather',index_group='X0',index=write_token.payload[3],group='X1',sram=64,
                        table=table.address,rows=table.rows,row_stride=table.pitch,row_bytes=table.row_bytes),
        write_token,
        dma_transfer('embedding',group='X1',sram=64,ddr=embedding.address,size=table.row_bytes,store=True),
    )


def embedding_rmsnorm_bands(count, width, *, split_groups, export_embedding, page_limit):
    half = (count + 1) // 2 if split_groups else count
    bands = [(0, half, 'X1', 0)]
    if half < count:
        bands.append((half, count - half, 'X0', align(16 * count, 64)))
    overhead = 4 if export_embedding else 3
    if (count + 1 + overhead * len(bands) > page_limit
            or any(base + (2 * rows + 1) * width > CAPACITY[group] for _, rows, group, base in bands)):
        return ()
    return tuple(bands)


def lower_embedding_rmsnorm(arena, *, ids, table, gamma, embedding, normalized, epsilon_bits,
                            max_width=1024, split_groups=False, page_limit=256):
    """Keep gathered BF16 rows in SRAM through RMSNorm and export live outputs."""
    count, width = ids.rows, table.row_bytes
    outputs = (('normalized', normalized),)
    if embedding is not None:
        outputs = (('embedding', embedding), *outputs)
    for value, rows, row_bytes in ((ids, count, 16), (table, table.rows, width), (gamma, 1, width),
                                  *((view, count, width) for _, view in outputs)):
        arena.require(value, rows, row_bytes)
    bands = embedding_rmsnorm_bands(count, width, split_groups=split_groups,
                                   export_embedding=embedding is not None, page_limit=page_limit)
    if (ids.pitch != 16 or not bands
            or embedding is not None and embedding.overlaps(normalized)
            or any(out.overlaps(source) for _, out in outputs for source in (ids, table, gamma))):
        raise ValueError('Embedding and RMSNorm must fit one page with separate output views')
    commands = [dma_transfer('indices', group='X0', sram=0, ddr=ids.address, size=16 * count)]
    stores = []
    for first, rows, group, base in bands:
        gamma_slot = base + rows * width
        norm_slot = gamma_slot + width
        commands.extend(
            dma_indexed_row(f'gather.{first + row}', index_group='X0', index=16 * (first + row),
                            group=group, sram=base + width * row, table=table.address,
                            rows=table.rows, row_stride=table.pitch, row_bytes=width)
            for row in range(rows))
        commands.append(dma_transfer(f'{group}.gamma', group=group, sram=gamma_slot,
                                     ddr=gamma.address, size=width))
        norm = rmsnorm_rows(f'{group}.norm', group=group, rows=rows, length=width // 2,
                            x=base, gamma=gamma_slot, y=norm_slot, x_stride=width, y_stride=width,
                            epsilon_bits=epsilon_bits, max_length=max_width)
        commands.append(norm)
        for name, out in outputs:
            slot = base if name == 'embedding' else norm_slot
            store = dma_rows(f'{group}.{name}', group=group, sram=slot,
                             ddr=out.address + first * out.pitch, rows=rows,
                             row_bytes=width, sram_pitch=width, ddr_pitch=out.pitch, store=True)
            stores.append(replace(store, after=(norm.name,)))
    return (*commands, *stores)
