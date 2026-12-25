"""Screen physical tile orders with measured command service costs."""

import random

from opennpu.scheduler.engine_graph import Engine, lower_engine_graph


def _intersects(a, b):
    return any(x.space == y.space and x.start < y.end and y.start < x.end
               for x in a for y in b)


def _evaluate(order, costs):
    done = [[0] for _ in Engine]
    lanes = lower_engine_graph(order)
    entries = [iter(lanes[engine]) for engine in Engine]
    for cmd in order:
        entry = next(entries[cmd.engine])
        own = done[cmd.engine]
        start = max(own[-1], *(done[i][w] for i, w in enumerate(entry.wait)))
        own.append(start + costs[cmd.name])
    return max(lane[-1] for lane in done)


def screen_tile_order(commands, costs, *, trials=160):
    """Keep ordered physical hazards and search alternate FIFO/lease orders.

    The predicted cycle count assumes fixed command service durations. Engine
    traces must validate it before a candidate becomes a production schedule.
    """
    commands = tuple(commands)
    baseline = _evaluate(commands, costs)
    ids = {c.name: i for i, c in enumerate(commands)}
    if not 1 <= trials <= 1024 or any(costs[c.name] <= 0 for c in commands):
        raise ValueError('Expected positive measured costs and a bounded search')
    deps = [set() for _ in commands]
    succ = [[] for _ in commands]
    for j, b in enumerate(commands):
        deps[j].update(ids[name] for name in b.after)
        for i, a in enumerate(commands[:j]):
            if _intersects(a.writes, b.reads + b.writes) or _intersects(a.reads, b.writes):
                deps[j].add(i)
        for i in deps[j]:
            succ[i].append(j)
    rank = [0] * len(commands)
    for i in reversed(range(len(commands))):
        rank[i] = costs[commands[i].name] + max((rank[j] for j in succ[i]), default=0)

    rng = random.Random(18)
    best, old = baseline, commands
    for trial in range(trials):
        remaining = list(map(len, deps))
        ready = [i for i, count in enumerate(remaining) if not count]
        order = []
        scale = (0 if trial == 0 else (1 + trial % 9) * 100_000)
        while ready:
            i = max(ready, key=lambda x: (rank[x] + rng.random() * scale, -x))
            ready.remove(i)
            order.append(commands[i])
            for j in succ[i]:
                remaining[j] -= 1
                if remaining[j] == 0:
                    ready.append(j)
        candidate = _evaluate(order, costs)
        if candidate < best:
            old, best = tuple(order), candidate
    return old, baseline, best
