"""Check BPF1 headers and packet bounds without allocating expanded BF16 data."""
import struct

from opennpu.lowering.lossless_weight_load import DPB1_FEATURE_BIT, FEATURE_BIT, load_transport


def validate_payload(data, blocks):
    cursor = 0
    for _ in range(blocks):
        header = data[cursor:cursor + 16]
        if len(header) != 16 or any(header[8:]) or any(240 < x < 255 for x in header[:8]):
            raise ValueError('invalid BPF1 packet header')
        payload = 256 - 8 * (8 - header[:8].count(255))
        end = cursor + 16 + payload
        cursor = (end + 15) & ~15
        if cursor > len(data) or any(data[end:cursor]):
            raise ValueError('invalid BPF1 packet length or padding')
    if cursor != len(data):
        raise ValueError('BPF1 descriptor has trailing wire bytes')


def verify_image(file, table, base, image_bytes, hardware_features, *, target=None):
    packed = 0
    checked_payloads = set()
    for h in struct.iter_unpack('<32I', table):
        offset = h[2]-base
        length = 64*h[3]
        if not (1 <= h[3] <= 256 and offset >= 0 and offset+length <= image_bytes):
            raise ValueError('page program outside arena')
        file.seek(offset)
        program = file.read(length)
        for words in struct.iter_unpack('<16I', program):
            if words[:3] == (0x4e315331, 1, 2) and words[14] == 2:
                raise ValueError('Static B20 requires an experimental target outside this board ABI')
            if words[:3] == (0x4e315331, 1, 3) and words[10] > 1024:
                raise ValueError('Wide RMSNorm requires an experimental target outside this board ABI')
            if words[2] == 15:
                flags = words[13]
                if flags > 9 or (flags >> 1 and not hardware_features & 8):
                    raise ValueError('Softmax input scale is unsupported by this hardware')
            if words[2] != 4:
                continue
            wire, split = load_transport(words, target=target)
            offset = words[4]-base
            if offset < 0 or offset+wire > image_bytes:
                raise ValueError('LOAD wire extent outside relocated arena')
            if words[7]:
                if not hardware_features & FEATURE_BIT:
                    raise ValueError('packed LOAD requires BPF1 hardware')
                if split and not hardware_features & DPB1_FEATURE_BIT:
                    raise ValueError('DPB1 LOAD requires dual HP hardware')
                # The on-disk arena is immutable for this verification call.
                # Different commands can load the same weights into different SRAM banks.
                key = (offset, wire, words[6], split)
                if key not in checked_payloads:
                    file.seek(offset)
                    payload = file.read(wire)
                    blocks = words[6]//256
                    if split:
                        left, packets = split
                        validate_payload(payload[:left], packets)
                        validate_payload(payload[left:], blocks-packets)
                    else:
                        validate_payload(payload, blocks)
                    checked_payloads.add(key)
                packed += 1
    return packed
