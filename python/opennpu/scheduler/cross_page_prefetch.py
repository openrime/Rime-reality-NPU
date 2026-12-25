"""Schedule direct grouped DMA reads across two drained Cross-X pages."""

from dataclasses import replace

from opennpu.scheduler.engine_graph import Engine, lower_engine_graph
from opennpu.scheduler.geometry_order import estimate_banked
from opennpu.scheduler.tile_order import _evaluate, _intersects, screen_tile_order


CROSS_X_FROZEN_DMA_SERVICE = 'cross_x_four_slots_delay0'
SUPPORTED_OPS = {Engine.PE: {2}, Engine.COMP: {6, 13, 14, 15, 16, 18}, Engine.DMA: {4, 5}}
PAGE_LIMIT = 256


def _conflict(earlier, later):
    return (earlier.name in later.after or later.name in earlier.after
            or _intersects(earlier.writes, later.reads + later.writes)
            or _intersects(earlier.reads, later.writes))


def _local_page(commands):
    names = {command.name for command in commands}
    return tuple(replace(command, after=tuple(name for name in command.after if name in names))
                 for command in commands)


def _direct_read(command):
    if command.engine != Engine.DMA or command.payload[0] != 4:
        return False
    flags = command.payload[1]
    if flags & ~15 or len(command.payload) not in (5, 8):
        return False
    # OP4 supports direct raw, HP0, and DPB1 traffic under this service.
    if flags & 4 and (len(command.payload) != 8 or flags & 10):
        return False
    return (len(command.reads) == len(command.writes) == 1
            and command.reads[0].space == 'DDR' and command.writes[0].space != 'DDR')


def cross_page_service_cost(command):
    if command.payload[0] not in SUPPORTED_OPS[command.engine]:
        return None
    if command.engine == Engine.DMA:
        opcode, flags = command.payload[:2]
        if opcode == 4 and not _direct_read(command):
            return None
        if opcode == 5 and (flags & ~3 or len(command.payload) not in (5, 8)):
            return None
    return estimate_banked(command)


def _prove_pair(original, candidate):
    """Check all original hazards against encoded waits and page retirement."""
    old = {command.name: command for command in original}
    new = {command.name: command for page in candidate for command in page}
    if old.keys() != new.keys() or sum(map(len, candidate)) != len(original):
        raise ValueError('Prefetch changed the command set')
    if any(replace(command, after=old[name].after) != old[name] for name, command in new.items()):
        raise ValueError('Prefetch changed a command operand')
    bit = {name: 1 << i for i, name in enumerate(old)}
    retired = 0
    ancestors = {}
    for page in candidate:
        queues = lower_engine_graph(_local_page(page))
        entries = {lane: iter(queues[lane]) for lane in Engine}
        done = [[retired] for _ in Engine]
        for command in page:
            entry = next(entries[command.engine])
            deps = done[command.engine][-1]
            for lane, wait in zip(done, entry.wait, strict=True):
                deps |= lane[wait]
            ancestors[command.name] = deps
            done[command.engine].append(deps | bit[command.name])
        for lane in done:
            retired |= lane[-1]
    for i, consumer in enumerate(original):
        required = 0
        for producer in original[:i]:
            if _conflict(producer, consumer):
                required |= bit[producer.name]
        if ancestors[consumer.name] & required != required:
            raise ValueError('Prefetch lost an SRAM or DDR dependency')


def _projection_continues(first, second):
    """Match a PE projection that consumes a W load from the preceding full page."""
    if len(first) != PAGE_LIMIT or not 0 < len(second) < PAGE_LIMIT:
        return False
    if second[0].engine == Engine.DMA and second[0].payload[0] == 4:
        return False
    supported = {Engine.PE: (2,), Engine.COMP: (13,), Engine.DMA: (4, 5)}
    if any(cmd.payload[0] not in supported[cmd.engine] for cmd in (*first, *second)):
        return False
    first_pe = [cmd for cmd in first if cmd.engine == Engine.PE]
    second_pe = [cmd for cmd in second if cmd.engine == Engine.PE]
    if not first_pe or not second_pe or len({cmd.payload[3] for cmd in first_pe + second_pe}) != 1:
        return False
    weights = [span for span in second_pe[0].reads if span.space in ('W0', 'W1')]
    return any(_intersects(weights, cmd.writes) for cmd in first)


def _cut_projection_pair(first, second):
    original = []
    for index, page in enumerate((first, second)):
        names = {cmd.name: f'{index}.{cmd.name}' for cmd in page}
        if len(names) != len(page) or any(dep not in names for cmd in page for dep in cmd.after):
            return None
        original.extend(replace(cmd, name=names[cmd.name], after=tuple(names[dep] for dep in cmd.after))
                        for cmd in page)
    costs = {cmd.name: estimate_banked(cmd) for cmd in original}
    if any(cost is None or cost <= 0 for cost in costs.values()):
        return None

    split = len(first)
    initial = sum(_evaluate(_local_page(p), costs) for p in (original[:split], original[split:]))
    best_cost, best = initial, None
    # Keep both existing pages in the same descriptor extent. A 16-record grid
    # bounds compilation work; include the original cut to try local reordering.
    for cut in (*range(len(original) - PAGE_LIMIT, PAGE_LIMIT, 16), split):
        schedules = [screen_tile_order(_local_page(p), costs, trials=8)
                     for p in (original[:cut], original[cut:])]
        cost = sum(schedule[2] for schedule in schedules)
        if cost < best_cost:
            best_cost, best = cost, tuple(schedule[0] for schedule in schedules)
    if best is None or 100 * (initial - best_cost) < 2 * initial:
        return None
    _prove_pair(original, best)
    return best


def repage_projection_continuations(pages):
    """Rebalance nonoverlapping projection pairs at fixed page and record budgets."""
    result = None
    index = 0
    while index + 1 < len(pages):
        first, second = pages[index:index + 2]
        replacement = _cut_projection_pair(first, second) if _projection_continues(first, second) else None
        if replacement is None:
            index += 1
            continue
        if result is None:
            result = list(pages)
        result[index:index + 2] = replacement
        index += 2
    return pages if result is None else tuple(result)


def choose_cross_page_prefetch(pages, *, minimum_gain_percent=2):
    """Use geometry alone to move at most two ready reads per page boundary."""
    pages = tuple(pages)
    renamed = []
    original_names = {}
    costs = {}
    for index, page in enumerate(pages):
        labels = {command.name: f'{index}.{command.name}' for command in page}
        if len(labels) != len(page) or not 0 < len(page) <= PAGE_LIMIT:
            return pages, None
        local = []
        for command in page:
            cost = cross_page_service_cost(command)
            if cost is None or cost <= 0 or any(name not in labels for name in command.after):
                return pages, None
            name = labels[command.name]
            original_names[name] = command.name
            costs[name] = cost
            local.append(replace(command, name=name, after=tuple(labels[x] for x in command.after)))
        renamed.append(tuple(local))
    if len(renamed) < 2:
        return pages, None

    def evaluate(page):
        return _evaluate(_local_page(page), costs)

    before = sum(map(evaluate, renamed))
    selected = []
    for index in range(1, len(renamed)):
        left, right = renamed[index-1:index+1]
        if len(left) >= PAGE_LIMIT or len(right) <= 1:
            continue
        control = evaluate(left) + evaluate(right)
        best = control, left, right, ()
        for _ in range(2):
            score, previous, current, moves = best
            if len(previous) >= PAGE_LIMIT or len(current) <= 1:
                break
            for position, command in enumerate(current[:8]):
                if (not _direct_read(command) or command.after
                        or any(_conflict(earlier, command) for earlier in current[:position])):
                    continue
                earliest = max((i for i, earlier in enumerate(previous)
                                if _conflict(earlier, command)), default=-1) + 1
                tail = current[:position] + current[position+1:]
                tail_cost = evaluate(tail)
                for slot in range(earliest, len(previous)+1):
                    prefix = previous[:slot] + (command,) + previous[slot:]
                    candidate = evaluate(prefix) + tail_cost
                    if candidate < best[0]:
                        best = candidate, prefix, tail, (*moves, command.name)
            if best[0] == score:
                break
        score, prefix, tail, moves = best
        if moves:
            _prove_pair(left+right, (prefix, tail))
            renamed[index-1:index+1] = prefix, tail
            selected.append((index, moves, control-score))

    after = before - sum(gain for _, _, gain in selected)
    if not selected or 100*(before-after) < minimum_gain_percent*before:
        return pages, None
    # Keep names readable but allow the moved command to coexist with a
    # similarly named command from the preceding page.
    result = []
    for page in renamed:
        local = _local_page(page)
        names = {command.name: original_names[command.name] for command in local}
        if len(set(names.values())) < len(names):
            result.append(local)
        else:
            result.append(tuple(replace(command, name=names[command.name],
                                        after=tuple(names[x] for x in command.after))
                                for command in local))
    return tuple(result), dict(control_cycles=before, candidate_cycles=after, moves=tuple(selected))
