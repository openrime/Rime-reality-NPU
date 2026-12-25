"""Independent numerical capture. No compiler golden passed to Verilator."""
import hashlib
import json
from pathlib import Path
import subprocess
import os
import tempfile

from opennpu.bundle import output_stages
from opennpu.frontend.reference import NumericalMismatch, Reference


def capture(bundles, executable, observations=None, *, policy=Reference()):
    from opennpu.board.runtime import APPROVED_VERILATOR_ELFS, sha256_file
    executable = Path(executable).resolve()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError(f'Verilator simulator executable not found or not executable: {executable}')
    digest = sha256_file(executable)
    approved = (
        digest in APPROVED_VERILATOR_ELFS
        and APPROVED_VERILATOR_ELFS[digest]['profile'] == 'folded_imem256'
    )
    report = _compare(bundles, executable, digest, observations, policy)
    total_cycles = sum(row['cycles'] for rows in report['models'].values() for row in rows)
    report['approved_release_tb'] = approved
    report['total_cycles'] = total_cycles
    report['projected_hw_ms_at_140m'] = round(total_cycles / (139.986007 * 1000.0), 4)
    if observations is None and not report['passed']:
        raise NumericalMismatch('RTL capture', report)
    return report


def capture_development(bundles, executable, expected_sha256):
    """Explicit opt-in for local development only. Never alter the release allowlist."""
    from opennpu.board.runtime import sha256_file
    executable = Path(executable).resolve()
    if sha256_file(executable) != expected_sha256:
        raise ValueError('local testbench SHA-256 mismatch')
    report = _compare(bundles, executable, expected_sha256, None, Reference())
    if not report['passed']:
        raise NumericalMismatch('RTL capture', report)
    return dict(scope='development_only', approved=False, silicon_qualified=False, **report)


def _compare(bundles, executable, digest, observations, policy):
    from opennpu.board.runtime import (parse_verilator_stdout, parse_verilator_capture,
        pack_input_for_slot, unpack_output_bytes, sha256_file)
    result = {}
    for name, folder in bundles.items():
        doc=json.loads((folder/'bundle_manifest.json').read_text(encoding='utf-8'))
        outputs = output_stages(doc)
        captures={}
        references={}
        rows=[]
        for i, (path, entry) in enumerate(zip(doc['stages'], doc['bindings'], strict=True)):
            task=json.loads((folder/path).read_text(encoding='utf-8'))
            image=bytearray((folder/path).with_name('image.bin').read_bytes())
            if hashlib.sha256(image).hexdigest()!=task['image_sha256']:
                raise ValueError('image changed')
            for inp in task['inputs']:
                src=entry['sources'][inp['name']]
                if src:
                    for slot in inp.get('slots',[inp]):
                        payload=pack_input_for_slot(captures[src],inp['logical_shape'],slot)
                        compiled=pack_input_for_slot(references[src],inp['logical_shape'],slot)
                        if len(payload) != slot['bytes']:
                            raise ValueError('live edge does not fit slot')
                        for off in slot['addresses']:
                            if image[off:off+len(payload)] != compiled:
                                raise ValueError('compiler edge differs from original slot')
                            image[off:off+len(payload)]=payload
            executed = hashlib.sha256(image).hexdigest()
            with tempfile.TemporaryDirectory(prefix=".opennpu-capture-", dir=os.environ.get("TMPDIR") or Path.cwd()) as tmp:
                init=Path(tmp)/'initial.mem'
                raw=Path(tmp)/'capture.mem'
                image.extend(bytes(-len(image)%16))
                with init.open('w', encoding='utf-8') as out:
                    out.writelines(image[i:i+16][::-1].hex()+'\n' for i in range(0,len(image),16))
                cmd=[executable,f'+ddr={init}', f'+text_capture={raw}',
                     f"+text_tag={task['task_tag']}", f"+text_table={task['table']:x}",
                     f"+pages={task['pages']}", f"+records={task['records']}",
                     *([f"+opennpu_program_bytes={task['program_bytes']}"] if 'program_bytes' in task else []),
                     f"+out0={task['output']:x}",f"+bytes0={task['output_bytes']}",
                     '+out1=0','+bytes1=0','+out2=0','+bytes2=0','+opennpu_r_delay=16','+opennpu_b_delay=12']
                if sha256_file(executable) != digest:
                    raise RuntimeError('testbench identity changed')
                proc=subprocess.run(cmd,check=True,cwd=tmp,capture_output=True,encoding='utf-8',timeout=90)
                counts=parse_verilator_stdout(proc.stdout,proc.stderr,expected_tag=task['task_tag'],
                    expected_records=task['records'],expected_pages=task['pages'])
                data=parse_verilator_capture(raw,task['output'],task['output_bytes'])
            got=hashlib.sha256(data).hexdigest()
            ref=(folder/path).with_name('expected.bin').read_bytes()
            if hashlib.sha256(ref).hexdigest()!=task['expected_sha256']:
                raise ValueError('stale compiler reference')
            actual, expected = unpack_output_bytes(data, task), unpack_output_bytes(ref, task)
            metrics = policy.compare(actual, expected, exact=(data == ref))
            row = dict(stage=entry['stage_id'], image=task['image_sha256'], executed_image=executed,
                       output=got, bytes=len(data), expected=task['expected_sha256'],
                       cycles=counts['resolved_cycles'], **metrics)
            captures[entry['stage_id']]=actual
            references[entry['stage_id']]=expected
            for key in list(captures):
                if key not in outputs and not any(key in b['sources'].values() for b in doc['bindings'][i+1:]):
                    del captures[key], references[key]
            rows.append(row)
        if observations is not None:
            observations[name] = tuple(values[outputs[0]] if len(outputs) == 1 else
                                       tuple(values[key] for key in outputs)
                                       for values in (captures, references))
        result[name]=rows
    measurements = [row for rows in result.values() for row in rows]
    if not measurements:
        raise ValueError('No RTL measurements')
    return dict(tb=digest, delay_r=16, delay_b=12, models=result, ref_mode=policy.mode,
                all_exact=all(row['exact'] for row in measurements),
                passed=all(row['passed'] for row in measurements))
