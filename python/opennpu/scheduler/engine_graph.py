"""Lower ordered tile IR into three independent OpenNPU command streams.

Reads and writes describe the physical byte spans, including padding that
hardware actually touches. SRAM banks in a group share one read lease and one
write lease. A command's completion must include its final writes and all
read responses, so a later owner can safely use the same region or port.
"""

from dataclasses import dataclass
from enum import IntEnum

from opennpu.lowering.matmul import TENSOR_BYTES, WEIGHT_BYTES


class Engine(IntEnum):
    PE = 0
    COMP = 1
    DMA = 2


CAPACITY = dict(W0=WEIGHT_BYTES, W1=WEIGHT_BYTES, X0=TENSOR_BYTES,
                X1=TENSOR_BYTES, DDR=1 << 64)
MAX_SEQUENCE = (1 << 16) - 1


@dataclass(frozen=True)
class Span:
    space: str
    start: int
    end: int

    def __post_init__(self):
        if self.space not in CAPACITY or not 0 <= self.start < self.end <= CAPACITY[self.space]:
            raise ValueError(f'Invalid physical tensor span: {self}')


@dataclass(frozen=True)
class TileCommand:
    name: str
    engine: Engine
    payload: tuple[int, ...]
    reads: tuple[Span, ...] = ()
    writes: tuple[Span, ...] = ()
    after: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueEntry:
    command: TileCommand
    sequence: int
    wait: tuple[int, int, int]
    read_groups: int
    write_groups: int


def _overlapping_sequence(intervals, span):
    return max((seq for start, end, seq in intervals
                if start < span.end and span.start < end), default=0)


def _remember(intervals, span, sequence):
    """Replace the last-use sequence over this range, preserving both tails."""
    updated = [(span.start, span.end, sequence)]
    for start, end, seq in intervals:
        if end <= span.start or span.end <= start:
            updated.append((start, end, seq))
            continue
        if start < span.start:
            updated.append((start, span.start, seq))
        if span.end < end:
            updated.append((span.end, end, seq))
    return updated


def lower_engine_graph(commands):
    """Return FIFO streams whose waits are per-engine retirement sequences.

    The input is a topological ordering with the intended order of all aliasing
    accesses. Deduce RAW, WAR and WAW from physical spans, and accept explicit
    ordering for state outside those spans. Every wait points backwards in
    this ordering. Waiting for the latest prior command of a given queue also
    waits for every earlier command of that queue.
    """
    queues = {engine: [] for engine in Engine}
    named = {}
    writes = {}
    accesses = {}
    port_owner = {}
    for command in commands:
        if not isinstance(command.engine, Engine) or not command.name or command.name in named:
            raise ValueError(f'Invalid or duplicate tile command: {command.name}')
        engine = command.engine
        sequence = len(queues[engine]) + 1
        if sequence > MAX_SEQUENCE:
            raise ValueError('An engine stream exceeds its retirement counter')
        wait = [0] * len(Engine)
        for predecessor in command.after:
            if predecessor not in named:
                raise ValueError(f'{command.name} has a missing or forward dependency: {predecessor}')
            prior_engine, prior_seq = named[predecessor]
            wait[prior_engine] = max(wait[prior_engine], prior_seq)

        directions = (command.reads, command.writes)
        ports = {(direction, span.space) for direction, spans in enumerate(directions)
                 for span in spans if span.space != 'DDR'}
        for other in Engine:
            if other == engine:
                continue
            for direction, group in ports:
                wait[other] = max(wait[other], port_owner.get((other, direction, group), 0))
            for span in command.reads:
                prior = _overlapping_sequence(writes.get((other, span.space), ()), span)
                wait[other] = max(wait[other], prior)
            for span in command.writes:
                prior = _overlapping_sequence(accesses.get((other, span.space), ()), span)
                wait[other] = max(wait[other], prior)

        wait[engine] = 0
        masks = [sum(1 << i for i, group in enumerate(('W0', 'W1', 'X0', 'X1'))
                     if (direction, group) in ports) for direction in range(2)]
        queues[engine].append(QueueEntry(command, sequence, tuple(wait), *masks))
        named[command.name] = engine, sequence
        for direction, group in ports:
            port_owner[engine, direction, group] = sequence
        for span in command.reads + command.writes:
            key = engine, span.space
            accesses[key] = _remember(accesses.get(key, ()), span, sequence)
        for span in command.writes:
            key = engine, span.space
            writes[key] = _remember(writes.get(key, ()), span, sequence)

    return {engine: tuple(entries) for engine, entries in queues.items()}
