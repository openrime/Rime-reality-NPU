"""Deployment profile and compatibility identifiers for OpenNPU Wire-ABI and 12nm/6nm ASIC targets."""
from .asic_profiles import ASIC_PROFILES, AsicHardwareProfile, get_asic_profile, is_asic_profile

# OpenNPU v1.0 Wire-ABI hardware constant (preserved 100% across FPGA & ASIC profiles)
OPENNPU_WIRE_MAGIC = 0x4E315047

DEFAULT_PROFILE = "opennpu_v1"
DEFAULT_ASIC_N12_PROFILE = "asic_n12_700m"
DEFAULT_ASIC_N6_PROFILE = "asic_n6_1ghz"
DEFAULT_RRNPU_N12_PROFILE = "rrnpu_n12_700m"
DEFAULT_RRNPU_N6_PROFILE = "rrnpu_n6_1ghz"

SHELL_HZ = 139_986_007
MATRIX_HZ = 2 * SHELL_HZ
ASIC_N12_HZ = 700_000_000
ASIC_N6_HZ = 1_000_000_000

PORT_COUNT = 6
ADDRESS_BITS = 40

# Earlier six-port manifests name the same hardware by generation and revision.
COMPAT_PROFILE = "n{}_v{}p{}".format(2, 10, 3)

SUPPORTED_PROFILES = frozenset({DEFAULT_PROFILE, *ASIC_PROFILES.keys()})


def normalize_profile(value):
    """Accept legacy compatible alias and registered 12nm/6nm ASIC profiles."""
    if value == COMPAT_PROFILE:
        return DEFAULT_PROFILE
    return value


__all__ = [
    "ADDRESS_BITS",
    "ASIC_N12_HZ",
    "ASIC_N6_HZ",
    "ASIC_PROFILES",
    "AsicHardwareProfile",
    "COMPAT_PROFILE",
    "DEFAULT_ASIC_N12_PROFILE",
    "DEFAULT_ASIC_N6_PROFILE",
    "DEFAULT_PROFILE",
    "DEFAULT_RRNPU_N12_PROFILE",
    "DEFAULT_RRNPU_N6_PROFILE",
    "MATRIX_HZ",
    "OPENNPU_WIRE_MAGIC",
    "PORT_COUNT",
    "SHELL_HZ",
    "SUPPORTED_PROFILES",
    "get_asic_profile",
    "is_asic_profile",
    "normalize_profile",
]
