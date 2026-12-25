"""Select a supported grouped weight read without changing the SRAM layout."""

from dataclasses import dataclass

from opennpu.isa.dual_hp import split_load
from opennpu.isa.commands import dma_paired_weight, dma_transfer
from opennpu.lowering.lossless_weight_load import WIDE_LOAD, encode_descriptor, pack_load


@dataclass(frozen=True)
class WeightRoute:
    payload: bytes
    estimated_cycles: int
    left_bytes: int = 0
    left_packets: int = 0
    hp0: bool = False

    @property
    def mode(self):
        return 'dpb1' if self.left_packets else 'hp0' if self.hp0 else 'grouped_raw'

    def command(self, name, *, group, sram, ddr, expanded_bytes):
        if self.left_packets:
            return dma_paired_weight(name,group=group,sram=sram,ddr=ddr,expanded_bytes=expanded_bytes,
                                     wire_bytes=len(self.payload),left_bytes=self.left_bytes,
                                     left_packets=self.left_packets)
        return dma_transfer(name,group=group,sram=sram,ddr=ddr,size=expanded_bytes,hp0=self.hp0)


def choose_weight_route(raw, *, read_beats_per_cycle, dpb1_enabled, hp0_enabled=False):
    """Choose a weight route for the measured DDR return service.

    Raw HP0 and quad timed equally in the cold, shared one-beat control for
    transfers up to 2048 beats. For a tie in that range prefer HP0 to leave
    the other readers available. DPB1 must repay its decode cost in saved beats.
    """
    if not raw or len(raw) % 16 or read_beats_per_cycle not in (1, 2, 3, 4):
        raise ValueError('Invalid grouped weight size or service rate')
    beats = len(raw) // 16
    baseline = WeightRoute(raw, 32 + (beats + read_beats_per_cycle - 1) // read_beats_per_cycle,
                           hp0=hp0_enabled and read_beats_per_cycle==1 and beats<=2048)
    if not dpb1_enabled or read_beats_per_cycle > 2 or len(raw) < 512 or len(raw) % 256:
        return baseline
    packed = pack_load(raw)
    if packed.mode == 'ordinary-load':
        return baseline
    words = (0x4e314431, 1, 4, 0, 0, 0, len(raw), *([0]*9))
    desc = encode_descriptor(words, 0, packed, target=WIDE_LOAD)
    left, right = split_load(desc, packed.wire, target=WIDE_LOAD)
    if read_beats_per_cycle == 1:
        transfer = max(len(packed.wire)//16, 16*max(left.blocks, right.blocks))
    else:
        # Each decoder has one return port. Account for a slow side and
        # allow for packet headers and bank grants in addition to wire beats.
        shared_wire = (17*(len(packed.wire)//16) + 31)//32
        transfer = max(shared_wire, max(left.wire_bytes,right.wire_bytes)//16,
                       11*max(left.blocks,right.blocks))
    estimate = 64 + transfer
    if estimate >= baseline.estimated_cycles:
        return baseline
    return WeightRoute(packed.wire, estimate, left.wire_bytes, left.blocks)
