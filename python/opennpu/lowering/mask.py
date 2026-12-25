"""Static visibility geometry for the grouped Attention backend."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionVisibility:
    """Build mask tiles from model geometry, including shifted-window groups.

    Query i is at position query_origin+i and key j at key_origin+j.
    Optional group IDs distinguish disjoint regions after a window shift.
    Visibility combines these restrictions with the caller's explicit masks.
    """

    causal: bool = False
    left: int | None = None
    right: int | None = None
    query_origin: int = 0
    key_origin: int = 0
    query_groups: tuple[int, ...] | None = None
    key_groups: tuple[int, ...] | None = None

    def lower(self, queries: int, keys: int) -> bytes:
        if (type(queries) is not int or type(keys) is not int
                or not 1 <= queries <= 65528 or not 1 <= keys <= 1152
                or type(self.causal) is not bool
                or any(type(origin) is not int for origin in (self.query_origin, self.key_origin))
                or any(limit is not None and (type(limit) is not int or limit < 0)
                       for limit in (self.left, self.right))):
            raise ValueError('Invalid static attention visibility geometry')
        qgroups, kgroups = self.query_groups, self.key_groups
        if ((qgroups is None) != (kgroups is None)
                or qgroups is not None and (len(qgroups) != queries or len(kgroups) != keys
                    or any(type(group) is not int for groups in (qgroups, kgroups) for group in groups))):
            raise ValueError('Attention groups must cover all logical query and key positions')
        right = min(self.right, 0) if self.causal and self.right is not None else (0 if self.causal else self.right)
        out = bytearray(queries * keys)
        for i in range(queries):
            center = i + self.query_origin - self.key_origin
            begin = 0 if self.left is None else max(0, center-self.left)
            end = keys if right is None else min(keys, center+right+1)
            if begin >= end:
                continue
            offset = i * keys
            if qgroups is None:
                out[offset+begin:offset+end] = b'\x01' * (end-begin)
            else:
                out[offset+begin:offset+end] = bytes(qgroups[i] == kgroups[j] for j in range(begin,end))
        return bytes(out)


def lower_visibility(visibility, queries, keys, mask, masks):
    if visibility is None:
        return mask, masks
    common = visibility.lower(queries, keys)

    def intersect(explicit):
        if (not isinstance(explicit,(bytes,bytearray)) or len(explicit) != len(common)
                or any(bit not in (0,1) for bit in explicit)):
            raise ValueError('Explicit attention mask must have one 0/1 byte per logical score')
        return bytes(x & y for x,y in zip(common, explicit, strict=True))

    if masks is not None:
        if mask is not None:
            raise ValueError('Shared and per-head attention masks are mutually exclusive')
        return None, tuple(intersect(head) for head in masks)
    return (common if mask is None else intersect(mask)), None
