"""Run a packaged OpenNPU image with the six-port core testbench."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def run(sim, fixture):
    task = json.loads((fixture / "task.json").read_text())
    image = (fixture / "image.bin").read_bytes()
    expected = (fixture / "expected_output.bin").read_bytes()
    for data, key in ((image, "image"), (expected, "expected")):
        if sha256(data).hexdigest() != task[key + "_sha256"]:
            raise ValueError(f"{fixture.name} {key} hash mismatch")
    base, size = task["output"], task["output_bytes"]
    if (not size or size != len(expected) or len(image) != task["image_bytes"]
            or (base | size | len(image)) % 16 or base < 0 or base + size > len(image)):
        raise ValueError(f"{fixture.name} invalid memory extent")

    with TemporaryDirectory(dir=sim.parent) as work:
        # Each line in the simulator is a little-endian 128-bit DDR word.
        with (Path(work) / "ddr.hex").open("w") as stream:
            for offset in range(0, len(image), 16):
                stream.write(image[offset:offset + 16][::-1].hex() + "\n")
        args = [
            str(sim), "+ddr=ddr.hex", "+text_capture=output.hex",
            f"+text_tag={task['task_tag']}", f"+text_table={task['table']:x}",
            f"+records={task['records']}", f"+pages={task['pages']}",
            f"+opennpu_program_bytes={task['program_bytes']}",
            "+opennpu_r_delay=16", "+opennpu_b_delay=12",
            f"+out0={base:x}", f"+bytes0={size}",
            "+out1=0", "+bytes1=0", "+out2=0", "+bytes2=0",
        ]
        log = subprocess.run(args, cwd=work, text=True, stdout=subprocess.PIPE, timeout=600)
        cycles = re.search(r"GROUPED_ATTN_PASS cycles=(\d+)", log.stdout)
        if log.returncode or not cycles or "irq_clear=1 capture=1" not in log.stdout:
            raise RuntimeError(f"{fixture.name} failed\n{log.stdout}")
        lines = (Path(work) / "output.hex").read_text().splitlines()
        if not lines or not lines[0].startswith("@") or int(lines[0][1:], 16) * 16 != base:
            raise ValueError(f"{fixture.name} incorrect capture address")
        actual = b"".join(bytes.fromhex(line)[::-1] for line in lines[1:])
        if actual != expected:
            raise ValueError(f"{fixture.name} output mismatch")
        print(f"{fixture.name} PASS cycles={cycles[1]} sha256={sha256(actual).hexdigest()}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Usage: opennpu_smoke.py SIM FIXTURE [FIXTURE ...]")
    for name in sys.argv[2:]:
        run(Path(sys.argv[1]).resolve(), Path(name))
