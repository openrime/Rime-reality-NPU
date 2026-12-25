"""PyTorch `torch.export` frontend lowering into the shared OpenNPU FrontendGraph.

Produces a FrontendGraph consumed by `base_frontend_canonical.canonicalize_to_graph_ir`.
Never executes operators on the host CPU as a fallback; unknown ATen targets become
explicit FrontendNode ops that `canonicalize_to_graph_ir` surfaces as GapDiagnostics.
"""

from __future__ import annotations

import operator
from typing import Any
import numpy as np

from opennpu.frontend.canonical import FrontendGraph, FrontendNode, contraction, static_select
from opennpu.frontend.ops import Diagnostic


def _tensor_shape(node) -> tuple[int, ...]:
    val = node.meta.get('val')
    if val is None or not hasattr(val, 'shape'):
        raise ValueError(f'Exported FX node {node.name!r} lacks static tensor shape metadata')
    shape = []
    for d in val.shape:
        if not isinstance(d, int):
            raise ValueError(f'Dynamic symbolic dimension {d!r} on node {node.name!r} is unsupported')
        shape.append(int(d))
    return tuple(shape)


def _tensor_dtype(node) -> str:
    val = node.meta.get('val')
    if val is None or not hasattr(val, 'dtype'):
        return 'fp32'
    s = str(val.dtype)
    if 'bfloat16' in s:
        return 'bf16'
    return 'fp32'


def _arg_name(arg, scalar_collector) -> tuple[str | None, float | None]:
    import torch.fx as fx
    if isinstance(arg, fx.Node):
        return arg.name, None
    if isinstance(arg, (int, float)):
        return None, float(arg)
    return None, None


def import_torch_module(
    module,
    example_inputs: tuple[Any, ...],
    *,
    input_names: tuple[str, ...] | None = None,
    supported_targets: list[str] | None = None,
) -> tuple[FrontendGraph, dict[str, np.ndarray]]:
    """Export a PyTorch nn.Module via `torch.export.export` into FrontendGraph + numpy inputs."""
    import torch
    import torch.fx as fx

    # Preserve the caller's weights. Export low precision checkpoints with
    # FP32 examples before applying the requested device precision.
    if any(t.dtype in (torch.float16, torch.bfloat16)
           for t in (*module.parameters(), *module.buffers())):
        import copy
        module = copy.deepcopy(module).float()
        example_inputs = tuple(t.float() if t.is_floating_point() else t for t in example_inputs)
    module.eval()
    exported = torch.export.export(module, example_inputs)
    if supported_targets is not None:
        bad = [dict(node=n.name, op=str(n.target)) for n in exported.graph.nodes
               if n.op == 'call_function' and str(n.target) not in supported_targets]
        if bad:
            raise Diagnostic(frontend='torch', unsupported=bad, supported=supported_targets)
    sig = exported.graph_signature
    state_dict = exported.state_dict
    constants_dict = exported.constants

    param_map = dict(sig.inputs_to_parameters)
    buf_map = dict(sig.inputs_to_buffers)
    const_map = dict(sig.inputs_to_lifted_tensor_constants)

    constants: dict[str, np.ndarray] = {}
    inputs: dict[str, tuple[tuple[int, ...], str]] = {}
    runtime_inputs: dict[str, np.ndarray] = {}

    user_idx = 0
    user_input_nodes: list[str] = []

    for node in exported.graph.nodes:
        if node.op != 'placeholder':
            continue
        name = node.name
        if name in param_map:
            t = state_dict[param_map[name]].detach().cpu().float().numpy()
            constants[name] = np.ascontiguousarray(t, dtype='<f4')
        elif name in buf_map:
            key = buf_map[name]
            # Export stores nonpersistent buffers with lifted constants.
            buffer = state_dict[key] if key in state_dict else constants_dict[key]
            t = buffer.detach().cpu().float().numpy()
            constants[name] = np.ascontiguousarray(t, dtype='<f4')
        elif name in const_map:
            t = constants_dict[const_map[name]].detach().cpu().float().numpy()
            constants[name] = np.ascontiguousarray(t, dtype='<f4')
        else:
            shape = _tensor_shape(node)
            dtype = _tensor_dtype(node)
            inputs[name] = (shape, dtype)
            user_input_nodes.append(name)
            arr = example_inputs[user_idx].detach().cpu()
            if dtype == 'bf16':
                runtime_inputs[name] = np.ascontiguousarray(arr.view(torch.uint16).numpy(), dtype='<u2')
            else:
                runtime_inputs[name] = np.ascontiguousarray(arr.float().numpy(), dtype='<f4')
            user_idx += 1

    # Track conv2d input spatial HW from placeholders/nodes
    shapes: dict[str, tuple[int, ...]] = {
        **{k: v[0] for k, v in inputs.items()},
        **{k: tuple(v.shape) for k, v in constants.items()},
    }

    nodes: list[FrontendNode] = []
    outputs = ()
    # Track tuple-returning split/chunk nodes so subsequent `operator.getitem` expands cleanly to `slice`
    split_specs: dict[str, tuple[str, int, list[tuple[int, int]]]] = {}
    used_torch_names: set[str] = (
        set(inputs) | set(constants) | {nd.name for nd in exported.graph.nodes}
    )

    def _fresh_torch(stem: str) -> str:
        if stem not in used_torch_names and stem not in constants:
            used_torch_names.add(stem)
            return stem
        idx = 0
        while f'{stem}_{idx}' in used_torch_names or f'{stem}_{idx}' in constants:
            idx += 1
        nm = f'{stem}_{idx}'
        used_torch_names.add(nm)
        return nm

    for node in exported.graph.nodes:
        if node.op == 'placeholder':
            continue
        if node.op == 'output':
            outs = node.args[0]
            if isinstance(outs, fx.Node):
                outs = (outs,)
            if not outs or not all(isinstance(v, fx.Node) for v in outs):
                raise ValueError('Expected tensor outputs from exported PyTorch module')
            outputs = tuple(v.name for v in outs)
            continue
        if node.op != 'call_function':
            nodes.append(FrontendNode(f'fx.{node.op}', (), node.name, (), 'fp32'))
            continue

        tgt = str(node.target)
        out = node.name
        if tgt in ('aten.max.dim', 'aten.min.dim'):
            if any(u.target != operator.getitem or (u.args[1] != 0 and u.users) for u in node.users):
                raise ValueError('Only the values of max/min reductions are supported')
            continue
        if tgt == 'aten.topk.default':
            val = node.meta.get('val')
            if isinstance(val, (tuple, list)) and len(val) >= 1 and hasattr(val[0], 'shape'):
                t_shape = tuple(int(d) for d in val[0].shape)
                t_dtype = 'bf16' if 'bfloat16' in str(val[0].dtype) else 'fp32'
            else:
                raise ValueError(f'Exported FX topk node {node.name!r} lacks tuple shape metadata')
            shapes[out] = t_shape
            k_val = int(node.args[1])
            dim_val = int(node.args[2]) if len(node.args) >= 3 else -1
            largest = bool(node.args[3]) if len(node.args) >= 4 else True
            nodes.append(FrontendNode('topk', (node.args[0].name,), out, t_shape, t_dtype,
                                      attrs={'k': k_val, 'dim': dim_val, 'largest': largest}))
            continue
        if tgt == 'aten.unbind.int':
            # Each tuple user has its own static coordinate.
            continue
        if tgt in ('aten.split.Tensor', 'aten.split_with_sizes.default', 'aten.chunk.default'):
            src_n = node.args[0].name
            src_sh = shapes[src_n]
            dim_raw = int(node.args[2]) if len(node.args) >= 3 else 0
            dim = dim_raw % len(src_sh)
            total_d = src_sh[dim]
            if tgt == 'aten.split_with_sizes.default':
                sizes = [int(s) for s in node.args[1]]
            elif tgt == 'aten.chunk.default':
                chunks = int(node.args[1])
                sz = (total_d + chunks - 1) // chunks
                sizes = [min(sz, max(0, total_d - i * sz)) for i in range(chunks) if i * sz < total_d]
            else:
                sz = int(node.args[1])
                sizes = [min(sz, total_d - i) for i in range(0, total_d, sz)]
            ranges: list[tuple[int, int]] = []
            off = 0
            for sz in sizes:
                ranges.append((off, off + sz))
                off += sz
            split_specs[out] = (src_n, dim, ranges)
            continue

        if tgt in ('aten.max_pool2d_with_indices.default', 'aten.adaptive_max_pool2d.default'):
            v_meta = node.meta.get('val')
            if isinstance(v_meta, (tuple, list)) and v_meta and hasattr(v_meta[0], 'shape'):
                shape = tuple(int(d) for d in v_meta[0].shape)
                dtype = 'bf16' if 'bfloat16' in str(getattr(v_meta[0], 'dtype', '')) else 'fp32'
            else:
                shape = ()
                dtype = 'fp32'
        else:
            shape = _tensor_shape(node)
            dtype = _tensor_dtype(node)
        shapes[out] = shape

        if tgt == 'aten.linear.default':
            a_n = node.args[0].name
            w_n = node.args[1].name
            b_n = node.args[2].name if len(node.args) >= 3 and isinstance(node.args[2], fx.Node) else None
            inps = (a_n, w_n, b_n) if b_n is not None else (a_n, w_n)
            nodes.append(FrontendNode('linear', inps, out, shape, dtype, attrs={'transB': 1}))
        elif tgt in ('aten.matmul.default', 'aten.mm.default', 'aten.bmm.default'):
            nodes.append(FrontendNode('matmul', (node.args[0].name, node.args[1].name), out, shape, dtype,
                                      attrs={'transB': 0}))
        elif tgt in ('aten.add.Tensor', 'aten.sub.Tensor', 'aten.add.Scalar', 'aten.sub.Scalar',
                     'aten.rsub.Scalar', 'aten.rsub.Tensor'):
            op = tgt.split('.')[1]
            lhs, rhs = node.args[:2]
            # rsub(self, other, alpha) is other - alpha * self.
            if op == 'rsub':
                op, lhs, rhs = 'sub', rhs, lhs
            a0, s0 = _arg_name(lhs, constants)
            a1, s1 = _arg_name(rhs, constants)
            alpha = node.args[2] if len(node.args) > 2 else node.kwargs.get('alpha', 1)
            if type(alpha) not in (int, float) or not np.isfinite(float(alpha)):
                raise ValueError(f'{tgt} requires a finite constant alpha')
            if alpha != 1:
                if a1 is not None:
                    scaled = _fresh_torch(f'{out}_scaled_rhs')
                    shapes[scaled] = shapes[a1]
                    nodes.append(FrontendNode('mul', (a1,), scaled, shapes[scaled], _tensor_dtype(rhs),
                                              attrs={'scalar': float(alpha)}))
                    a1 = scaled
                elif s1 is not None:
                    s1 *= alpha
            if a0 is not None and a1 is not None:
                nodes.append(FrontendNode(op, (a0, a1), out, shape, dtype))
            elif a0 is not None and s1 is not None:
                nodes.append(FrontendNode('add', (a0,), out, shape, dtype, attrs={'scalar': s1 if op == 'add' else -s1}))
            elif s0 is not None and a1 is not None:
                nodes.append(FrontendNode('rsub' if op == 'sub' else 'add', (a1,), out, shape, dtype,
                                          attrs={'scalar': s0}))
            else:
                nodes.append(FrontendNode(tgt, (), out, shape, dtype))
        elif tgt == 'aten.neg.default':
            nodes.append(FrontendNode('mul', (node.args[0].name,), out, shape, dtype, attrs={'scalar': -1.0}))
        elif tgt == 'aten.mul.Tensor':
            a0, s0 = _arg_name(node.args[0], constants)
            a1, s1 = _arg_name(node.args[1], constants)
            if a0 is not None and a1 is not None:
                nodes.append(FrontendNode('mul', (a0, a1), out, shape, dtype))
            elif a0 is not None and s1 is not None:
                nodes.append(FrontendNode('mul', (a0,), out, shape, dtype, attrs={'scalar': s1}))
            elif a1 is not None and s0 is not None:
                nodes.append(FrontendNode('mul', (a1,), out, shape, dtype, attrs={'scalar': s0}))
            else:
                nodes.append(FrontendNode(tgt, (), out, shape, dtype))
        elif tgt == 'aten.div.Tensor':
            a0, s0 = _arg_name(node.args[0], constants)
            a1, s1 = _arg_name(node.args[1], constants)
            if a0 is not None and a1 is not None:
                nodes.append(FrontendNode('div', (a0, a1), out, shape, dtype))
            elif a0 is not None and s1 is not None:
                nodes.append(FrontendNode('div', (a0,), out, shape, dtype, attrs={'scalar': s1}))
            else:
                nodes.append(FrontendNode(tgt, (), out, shape, dtype))
        elif tgt == 'aten.pow.Tensor_Scalar':
            nodes.append(FrontendNode('pow', (node.args[0].name,), out, shape, dtype,
                                      attrs={'exponent': float(node.args[1])}))
        elif tgt in ('aten.sin.default', 'aten.cos.default', 'aten.round.default',
                     'aten.floor.default', 'aten.ceil.default'):
            nodes.append(FrontendNode(tgt.split('.')[1], (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.einsum.default':
            args = tuple(v.name for v in node.args[1])
            nodes.append(contraction(node.args[0], args, out, shape, shapes, constants))
        elif tgt == 'aten.embedding.default':
            w, ids = (v.name for v in node.args[:2])
            if ids not in constants or w not in constants:
                raise Diagnostic(frontend='torch', op=tgt, reason='Embedding requires static table and token IDs')
            idx = constants[ids].astype(np.int64)
            if np.any(idx < 0) or np.any(idx >= len(constants[w])):
                raise ValueError('Embedding index out of range')
            constants[out] = constants[w][idx]
        elif tgt in ('aten.var.dim', 'aten.std.dim', 'aten.var.correction', 'aten.std.correction'):
            dims = node.args[1] if len(node.args) > 1 else None
            if not dims:
                raise ValueError('Variance requires explicit reduction axes')
            correction = (int(node.args[2]) if tgt.endswith('.dim') and len(node.args) > 2
                          else node.kwargs.get('correction', 1))
            nodes.append(FrontendNode(tgt.split('.')[1], (node.args[0].name,), out, shape, dtype,
                                      attrs={'dims': dims, 'correction': correction}))
        elif tgt in ('aten.avg_pool1d.default', 'aten.max_pool1d.default'):
            x = node.args[0].name
            avg = tgt == 'aten.avg_pool1d.default'
            k = node.args[1][0]
            st = node.args[2][0] if len(node.args) > 2 and node.args[2] else k
            pad = node.args[3][0] if len(node.args) > 3 else 0
            dil = node.args[4][0] if not avg and len(node.args) > 4 else 1
            ceil_index = 4 if avg else 5
            if ((len(node.args) > ceil_index and node.args[ceil_index])
                    or (avg and pad and len(node.args) > 5 and not node.args[5])):
                raise ValueError('Pool1d requires floor mode and fixed window divisor')
            nodes.append(FrontendNode('avgpool1d' if avg else 'maxpool1d', (x,), out, shape, dtype,
                                      attrs=dict(input_hw=(shapes[x][2], 1), kernel=(k, 1), stride=(st, 1),
                                                 padding=(pad, 0, pad, 0), dilation=(dil, 1))))
        elif tgt == 'aten.conv_transpose2d.input':
            x, w = node.args[:2]
            args = (x.name, w.name)
            if len(node.args) > 2 and node.args[2] is not None:
                args += (node.args[2].name,)
            defaults = ((1, 1), (0, 0), (0, 0), 1, (1, 1))
            options = node.args[3:]
            stride, pad, extra, groups, dil = options + defaults[len(options):]
            nodes.append(FrontendNode('conv_transpose2d', args, out, shape, dtype, attrs=dict(
                stride=stride, padding=tuple(pad) * 2, extra=extra, groups=groups, dilation=dil)))
        elif tgt in ('aten.upsample_bilinear2d.vec', 'aten.upsample_bilinear2d.default'):
            scales = node.args[3] if tgt.endswith('.vec') and len(node.args) > 3 else node.args[3:]
            nodes.append(FrontendNode('bilinear', (node.args[0].name,), out, shape, dtype,
                                      attrs=dict(align_corners=node.args[2], scales=scales)))
        elif tgt in ('aten.mean.dim', 'aten.sum.dim_IntList'):
            x = node.args[0].name
            dims = node.args[1] if len(node.args) > 1 else None
            keepdim = bool(node.args[2]) if len(node.args) >= 3 else False
            nodes.append(FrontendNode(tgt.split('.')[1], (x,), out, shape, dtype,
                                      attrs={'dims': list(dims or range(len(shapes[x]))), 'keepdim': keepdim}))
        elif tgt in ('aten.abs.default', 'aten.reciprocal.default'):
            nodes.append(FrontendNode(tgt.split('.')[1], (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.repeat_interleave.self_int':
            dim = node.args[2] if len(node.args) > 2 else None
            if dim is None or dim % len(shape) == len(shape) - 1 or node.args[1] <= 0:
                raise ValueError('repeat_interleave requires a positive count on a leading axis')
            nodes.append(FrontendNode('repeat_interleave', (node.args[0].name,), out, shape, dtype,
                                      attrs={'dim': dim % len(shape), 'repeats': int(node.args[1])}))
        elif tgt == 'aten.rsqrt.default':
            nodes.append(FrontendNode('rsqrt', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.sqrt.default':
            nodes.append(FrontendNode('sqrt', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.tanh.default':
            nodes.append(FrontendNode('tanh', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.sigmoid.default':
            nodes.append(FrontendNode('sigmoid', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.silu.default':
            nodes.append(FrontendNode('silu', (node.args[0].name,), out, shape, dtype))
        elif tgt in ('aten.exp.default', 'aten.log.default', 'aten.log2.default', 'aten.log10.default',
                     'aten.log1p.default', 'aten.exp2.default', 'aten.expm1.default', 'aten.sign.default'):
            nodes.append(FrontendNode(tgt.split('.')[1], (node.args[0].name,), out, shape, dtype))
        elif tgt in ('aten.amax.default', 'aten.amin.default', 'aten.linalg_vector_norm.default'):
            args = node.args[1:]
            op = tgt.split('.')[1]
            if op == 'linalg_vector_norm':
                if not args or args[0] != 2 or node.kwargs.get('dtype') not in (None, torch.float32):
                    raise ValueError('Expected an L2 reduction')
                op, args = 'l2', args[1:]
            nodes.append(FrontendNode(op, (node.args[0].name,), out, shape, dtype, attrs={
                'dims': tuple(args[0] or ()) if args else (), 'keepdim': bool(args[1]) if len(args) > 1 else False}))
        elif tgt in ('aten.repeat.default', 'aten.tile.default'):
            nodes.append(FrontendNode('tile', (node.args[0].name,), out, shape, dtype,
                                      attrs={'repeats': tuple(node.args[1])}))
        elif tgt == 'aten.cumsum.default':
            if node.kwargs.get('dtype') not in (None, torch.float32):
                raise ValueError('cumsum requires floating point accumulation')
            nodes.append(FrontendNode('cumsum', (node.args[0].name,), out, shape, dtype,
                                      attrs={'dim': int(node.args[1])}))
        elif tgt == 'aten.log1p.default':
            nodes.append(FrontendNode('log1p', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.log2.default':
            nodes.append(FrontendNode('log2', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.softplus.default':
            beta_arg = node.args[1] if len(node.args) >= 2 and node.args[1] is not None else node.kwargs.get('beta', 1.0)
            thresh_arg = node.args[2] if len(node.args) >= 3 and node.args[2] is not None else node.kwargs.get('threshold', 20.0)
            beta = float(beta_arg) if beta_arg is not None else 1.0
            thresh = float(thresh_arg) if thresh_arg is not None else 20.0
            nodes.append(FrontendNode('softplus', (node.args[0].name,), out, shape, dtype,
                                      attrs={'beta': beta, 'threshold': thresh}))
        elif tgt == 'aten.relu.default':
            nodes.append(FrontendNode('relu', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.leaky_relu.default':
            slope_arg = node.args[1] if len(node.args) >= 2 and node.args[1] is not None else node.kwargs.get('negative_slope', 0.01)
            slope = float(slope_arg) if slope_arg is not None else 0.01
            nodes.append(FrontendNode('leaky_relu', (node.args[0].name,), out, shape, dtype,
                                      attrs={'negative_slope': slope}))
        elif tgt in ('aten.clamp_min.default', 'aten.clamp_max.default'):
            bound = 'min' if tgt == 'aten.clamp_min.default' else 'max'
            nodes.append(FrontendNode('clamp', (node.args[0].name,), out, shape, dtype,
                                      attrs={bound: float(node.args[1])}))
        elif tgt == 'aten.clamp.default':
            lo_arg = node.args[1] if len(node.args) >= 2 and node.args[1] is not None else node.kwargs.get('min', None)
            hi_arg = node.args[2] if len(node.args) >= 3 and node.args[2] is not None else node.kwargs.get('max', None)
            lo = float(lo_arg) if lo_arg is not None else None
            hi = float(hi_arg) if hi_arg is not None else None
            nodes.append(FrontendNode('clamp', (node.args[0].name,), out, shape, dtype,
                                      attrs={'min': lo, 'max': hi}))
        elif tgt == 'aten.hardtanh.default':
            lo_arg = node.args[1] if len(node.args) >= 2 and node.args[1] is not None else node.kwargs.get('min_val', -1.0)
            hi_arg = node.args[2] if len(node.args) >= 3 and node.args[2] is not None else node.kwargs.get('max_val', 1.0)
            lo = float(lo_arg) if lo_arg is not None else -1.0
            hi = float(hi_arg) if hi_arg is not None else 1.0
            nodes.append(FrontendNode('clamp', (node.args[0].name,), out, shape, dtype,
                                      attrs={'min': lo, 'max': hi}))
        elif tgt == 'aten.relu6.default':
            nodes.append(FrontendNode('clamp', (node.args[0].name,), out, shape, dtype,
                                      attrs={'min': 0.0, 'max': 6.0}))
        elif tgt == 'aten.avg_pool2d.default':
            x_n = node.args[0].name
            in_sh = shapes[x_n]
            ks_raw = node.args[1] if len(node.args) >= 2 else node.kwargs.get('kernel_size', (1, 1))
            ks = tuple(int(v) for v in (ks_raw if isinstance(ks_raw, (list, tuple)) else (ks_raw,)))
            if len(ks) == 1:
                ks = (ks[0], ks[0])
            st_arg = node.args[2] if len(node.args) >= 3 and node.args[2] else node.kwargs.get('stride', ks)
            if not st_arg:
                st_arg = ks
            st = tuple(int(v) for v in (st_arg if isinstance(st_arg, (list, tuple)) else (st_arg,)))
            if len(st) == 1:
                st = (st[0], st[0])
            pad_arg = node.args[3] if len(node.args) >= 4 and node.args[3] is not None else node.kwargs.get('padding', (0, 0))
            pad_v = tuple(int(v) for v in (pad_arg if isinstance(pad_arg, (list, tuple)) else (pad_arg,)))
            pad4 = (pad_v[0], pad_v[1], pad_v[0], pad_v[1]) if len(pad_v) == 2 else (pad_v[0], pad_v[0], pad_v[0], pad_v[0])
            ceil_arg = node.args[4] if len(node.args) >= 5 and node.args[4] is not None else node.kwargs.get('ceil_mode', False)
            ceil_mode = bool(ceil_arg)
            cip_arg = node.args[5] if len(node.args) >= 6 and node.args[5] is not None else node.kwargs.get('count_include_pad', True)
            count_include_pad = bool(cip_arg)
            div_raw = node.args[6] if len(node.args) >= 7 and node.args[6] is not None else node.kwargs.get('divisor_override', None)
            divisor_override = int(div_raw) if div_raw is not None else None
            if (
                len(in_sh) == 4
                and ks == (in_sh[2], in_sh[3])
                and all(p == 0 for p in pad4)
                and (not ceil_mode)
                and (divisor_override is None or divisor_override == ks[0] * ks[1])
            ):
                nodes.append(FrontendNode('mean', (x_n,), out, shape, dtype,
                                          attrs={'dims': [2, 3], 'keepdim': True}))
            elif (
                len(in_sh) == 4
                and (not ceil_mode)
                and (all(p == 0 for p in pad4) or count_include_pad or divisor_override is not None)
                and (divisor_override is None or divisor_override != 0)
            ):
                nodes.append(FrontendNode('avgpool2d', (x_n,), out, shape, dtype, attrs={
                    'input_hw': (int(in_sh[2]), int(in_sh[3])),
                    'kernel': ks, 'stride': st, 'padding': pad4,
                    'count_include_pad': count_include_pad,
                    'divisor_override': divisor_override,
                }))
            else:
                nodes.append(FrontendNode(tgt, (x_n,), out, shape, dtype, attrs=dict(node.kwargs)))
        elif tgt in ('aten.adaptive_avg_pool2d.default', 'aten._adaptive_avg_pool2d.default',
                     'aten.adaptive_max_pool2d.default'):
            x = node.args[0].name
            maximum = tgt == 'aten.adaptive_max_pool2d.default'
            if maximum and any(u.target != operator.getitem or (u.args[1] != 0 and u.users)
                               for u in node.users):
                raise ValueError('AdaptiveMaxPool2d indices are unsupported')
            if len(shape) != 4:
                raise ValueError('Adaptive pooling requires NCHW')
            hw, out_hw = shapes[x][-2:], shape[-2:]
            if not maximum and out_hw == (1, 1):
                nodes.append(FrontendNode('mean', (x,), out, shape, dtype,
                                          attrs={'dims': [2, 3], 'keepdim': True}))
            else:
                attrs = dict(input_hw=hw)
                if any(i % o for i, o in zip(hw, out_hw)):
                    attrs['adaptive'] = True
                else:
                    kernel = tuple(i // o for i, o in zip(hw, out_hw))
                    attrs.update(kernel=kernel, stride=kernel)
                nodes.append(FrontendNode('maxpool2d' if maximum else 'avgpool2d',
                                          (x,), out, shape, dtype, attrs=attrs))
        elif tgt in ('aten.max_pool2d_with_indices.default', 'aten.max_pool2d.default'):
            x_n = node.args[0].name
            in_sh = shapes[x_n]
            ks_raw = node.args[1] if len(node.args) >= 2 else node.kwargs.get('kernel_size', (1, 1))
            ks = tuple(int(v) for v in (ks_raw if isinstance(ks_raw, (list, tuple)) else (ks_raw,)))
            if len(ks) == 1:
                ks = (ks[0], ks[0])
            st_arg = node.args[2] if len(node.args) >= 3 and node.args[2] else node.kwargs.get('stride', ks)
            if not st_arg:
                st_arg = ks
            st = tuple(int(v) for v in (st_arg if isinstance(st_arg, (list, tuple)) else (st_arg,)))
            if len(st) == 1:
                st = (st[0], st[0])
            pad_arg = node.args[3] if len(node.args) >= 4 and node.args[3] is not None else node.kwargs.get('padding', (0, 0))
            pad_v = tuple(int(v) for v in (pad_arg if isinstance(pad_arg, (list, tuple)) else (pad_arg,)))
            pad4 = (pad_v[0], pad_v[1], pad_v[0], pad_v[1]) if len(pad_v) == 2 else (pad_v[0], pad_v[0], pad_v[0], pad_v[0])
            dil_arg = node.args[4] if len(node.args) >= 5 and node.args[4] is not None else node.kwargs.get('dilation', (1, 1))
            dil = tuple(int(v) for v in (dil_arg if isinstance(dil_arg, (list, tuple)) else (dil_arg,)))
            if len(dil) == 1:
                dil = (dil[0], dil[0])
            ceil_arg = node.args[5] if len(node.args) >= 6 and node.args[5] is not None else node.kwargs.get('ceil_mode', False)
            ceil_mode = bool(ceil_arg)
            val_sh = shapes.get(out, ())
            if not val_sh and len(in_sh) == 4:
                import math as _math
                ek_h = dil[0] * (ks[0] - 1) + 1
                ek_w = dil[1] * (ks[1] - 1) + 1
                if ceil_mode:
                    oh_m = _math.ceil((in_sh[2] + pad4[0] + pad4[2] - ek_h) / st[0]) + 1
                    ow_m = _math.ceil((in_sh[3] + pad4[1] + pad4[3] - ek_w) / st[1]) + 1
                    if oh_m > 1 and (oh_m - 1) * st[0] >= in_sh[2] + pad4[0]:
                        oh_m -= 1
                    if ow_m > 1 and (ow_m - 1) * st[1] >= in_sh[3] + pad4[1]:
                        ow_m -= 1
                else:
                    oh_m = (in_sh[2] + pad4[0] + pad4[2] - ek_h) // st[0] + 1
                    ow_m = (in_sh[3] + pad4[1] + pad4[3] - ek_w) // st[1] + 1
                val_sh = (in_sh[0], in_sh[1], int(oh_m), int(ow_m))
                shapes[out] = val_sh
            # Fail-closed unless EVERY user of `max_pool2d_with_indices` is `getitem(0)` (rejects BOTH
            # `getitem(1)` AND any whole-tuple consumer / direct return, P1-12)!
            if tgt == 'aten.max_pool2d_with_indices.default':
                only_val_getitem0 = bool(node.users) and all(
                    str(u.target) == '<built-in function getitem>' and len(u.args) >= 2 and int(u.args[1]) == 0
                    for u in node.users
                )
            else:
                only_val_getitem0 = True
            if len(in_sh) == 4 and only_val_getitem0:
                nodes.append(FrontendNode('maxpool2d', (x_n,), out, val_sh, dtype, attrs={
                    'input_hw': (int(in_sh[2]), int(in_sh[3])),
                    'kernel': ks, 'stride': st, 'padding': pad4, 'dilation': dil, 'ceil_mode': ceil_mode,
                }))
            else:
                nodes.append(FrontendNode(tgt, (x_n,), out, val_sh, dtype, attrs=dict(node.kwargs)))
        elif tgt == 'aten.dropout.default':
            training = node.args[2] if len(node.args) > 2 else node.kwargs.get('train', True)
            if training:
                raise ValueError('Only inference dropout is supported')
            nodes.append(FrontendNode('contiguous', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.hardsigmoid.default':
            nodes.append(FrontendNode('hardsigmoid', (node.args[0].name,), out, shape, dtype,
                                      attrs={'alpha': 1.0 / 6.0, 'beta': 0.5}))
        elif tgt == 'aten.hardswish.default':
            nodes.append(FrontendNode('hardswish', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.mish.default':
            nodes.append(FrontendNode('mish', (node.args[0].name,), out, shape, dtype))
        elif tgt in ('aten.log_sigmoid.default', 'aten.log_softmax.int',
                     'aten.elu.default', 'aten.selu.default', 'aten.celu.default', 'aten.hardshrink.default'):
            op = tgt.split('.')[1]
            attrs = {}
            if op == 'log_softmax':
                attrs['dim'] = int(node.args[1])
            elif op in ('elu', 'celu', 'hardshrink'):
                attrs['alpha'] = float(node.args[1] if len(node.args) > 1 else (0.5 if op == 'hardshrink' else 1))
                if op == 'elu' and any(v != 1 for v in node.args[2:]):
                    raise Diagnostic(frontend='torch', op=tgt, reason='ELU requires unit scale and input scale')
            nodes.append(FrontendNode(op, (node.args[0].name,), out, shape, dtype, attrs))
        elif tgt in ('aten.ones.default', 'aten.zeros.default', 'aten.full.default'):
            fill = node.args[1] if tgt == 'aten.full.default' else int(tgt == 'aten.ones.default')
            constants[out] = np.full(shape, fill, dtype=np.bool_ if node.kwargs.get('dtype') == torch.bool else '<f4')
        elif tgt in ('aten.triu.default', 'aten.tril.default'):
            k = int(node.args[1]) if len(node.args) > 1 else 0
            x = node.args[0].name
            upper = tgt == 'aten.triu.default'
            if x in constants:
                constants[out] = (np.triu if upper else np.tril)(constants[x], k)
            else:
                nodes.append(FrontendNode('trilu', (x,), out, shape, dtype, dict(upper=upper, k=k)))
        elif tgt in ('aten.where.self', 'aten.where.ScalarOther', 'aten.where.ScalarSelf',
                     'aten.masked_fill.Scalar', 'aten.masked_fill.Tensor'):
            mask, yes, no = node.args if tgt.startswith('aten.where') else (node.args[1], node.args[2], node.args[0])
            if mask.name not in constants:
                raise Diagnostic(frontend='torch', op=tgt, reason='Where requires a static boolean mask')
            args = [mask.name]
            for value in (yes, no):
                if isinstance(value, fx.Node):
                    args.append(value.name)
                else:
                    name = _fresh_torch(out + '_fill')
                    constants[name] = np.asarray(value, dtype='<f4')
                    args.append(name)
            nodes.append(FrontendNode('where', tuple(args), out, shape, dtype))
        elif tgt == 'aten.prelu.default':
            slope = node.args[1].name
            if slope not in constants:
                raise Diagnostic(frontend='torch', op=tgt, reason='PReLU requires constant slopes')
            param = _fresh_torch(out + '_slope')
            constants[param] = constants[slope].reshape((1, -1) + (1,) * (len(shape) - 2))
            nodes.append(FrontendNode('prelu', (node.args[0].name, param), out, shape, dtype))
        elif tgt in ('aten.argmax.default', 'aten.argmin.default'):
            if len(node.args) < 2 or node.args[1] is None:
                raise Diagnostic(frontend='torch', op=tgt, reason='Index reductions require an explicit last axis')
            dim_arg = int(node.args[1])
            keepdim = bool(node.args[2]) if len(node.args) >= 3 else False
            nodes.append(FrontendNode(tgt.split('.')[1], (node.args[0].name,), out, shape, 'u32',
                                      attrs={'dim': dim_arg, 'keepdim': keepdim}))
        elif tgt == 'aten.gelu.default':
            approx = node.kwargs.get('approximate', 'none')
            op_name = 'gelu_tanh' if approx == 'tanh' else 'gelu_erf'
            nodes.append(FrontendNode(op_name, (node.args[0].name,), out, shape, dtype))
        elif tgt in ('aten.layer_norm.default', 'aten.rms_norm.default'):
            if tuple(node.args[1]) != shape[-1:]:
                raise ValueError('Normalization requires a single trailing dimension')
            x_n = node.args[0].name
            w_n = node.args[2].name if len(node.args) >= 3 and isinstance(node.args[2], fx.Node) else None
            if tgt == 'aten.rms_norm.default':
                eps = node.args[3] if len(node.args) >= 4 else None
                if eps is None:
                    eps = torch.finfo(node.args[0].meta['val'].dtype).eps
                if w_n is None:
                    w_n = _fresh_torch(out + '_unit_gain')
                    constants[w_n] = np.ones(shape[-1], dtype='<f4')
                nodes.append(FrontendNode('rmsnorm', (x_n, w_n), out, shape, dtype, attrs={'epsilon': eps}))
                continue
            b_n = node.args[3].name if len(node.args) >= 4 and isinstance(node.args[3], fx.Node) else None
            eps = float(node.args[4]) if len(node.args) >= 5 else float(node.kwargs.get('eps', 1e-5))
            if w_n is None and b_n is None:
                inps = (x_n,)
            elif b_n is None:
                inps = (x_n, w_n)
            else:
                inps = (x_n, w_n, b_n)
            nodes.append(FrontendNode('layernorm', inps, out, shape, dtype, attrs={'epsilon': eps}))
        elif tgt == 'aten.glu.default':
            x_n = node.args[0].name
            in_sh = shapes[x_n]
            dim_raw = int(node.args[1]) if len(node.args) >= 2 else -1
            dim = dim_raw % len(in_sh)
            half = in_sh[dim] // 2
            a_nm, b_nm, sig_nm = f'{out}_glu_a', f'{out}_glu_b', f'{out}_glu_sig'
            nodes.append(FrontendNode('slice', (x_n,), a_nm, shape, dtype,
                                      attrs={'dim': dim, 'start': 0, 'end': half, 'step': 1}))
            nodes.append(FrontendNode('slice', (x_n,), b_nm, shape, dtype,
                                      attrs={'dim': dim, 'start': half, 'end': 2 * half, 'step': 1}))
            nodes.append(FrontendNode('sigmoid', (b_nm,), sig_nm, shape, dtype))
            nodes.append(FrontendNode('mul', (a_nm, sig_nm), out, shape, dtype))
        elif tgt in ('aten.group_norm.default', 'aten.instance_norm.default'):
            # Instance normalization uses one group per channel.
            instance = tgt == 'aten.instance_norm.default'
            if instance and (len(shape) != 4 or shape[0] != 1 or (len(node.args) > 5 and not node.args[5])):
                raise Diagnostic(frontend='torch', op=tgt,
                                 reason='InstanceNorm requires a batch-one image and input statistics')
            groups = shape[1] if instance else int(node.args[1])
            eps_index = 7 if instance else 4
            eps = float(node.args[eps_index]) if len(node.args) > eps_index else 1e-5
            args = [node.args[0].name]
            for i, fill in enumerate((1., 0.), start=1 if instance else 2):
                if i < len(node.args) and node.args[i] is not None:
                    args.append(node.args[i].name)
                else:
                    name = _fresh_torch(f'{out}_affine_{i}')
                    constants[name] = np.full(shape[1], fill, dtype=np.float32)
                    args.append(name)
            nodes.append(FrontendNode('groupnorm', tuple(args), out, shape, dtype,
                                      attrs={'groups': groups, 'epsilon': eps}))
        elif tgt in ('aten.softmax.int', 'aten._softmax.default'):
            dim = int(node.args[1])
            nodes.append(FrontendNode('softmax', (node.args[0].name,), out, shape, dtype, attrs={'dim': dim}))
        elif tgt in ('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default', 'aten.unflatten.int'):
            nodes.append(FrontendNode('view', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.flatten.using_ints':
            nodes.append(FrontendNode('flatten', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.select.int':
            data, dim, index = node.args
            if type(dim) is not int or type(index) is not int:
                raise Diagnostic(frontend='torch', op=tgt, reason='Select requires a static axis and index')
            nodes.append(static_select(data.name, out, shapes[data.name], dim, index, dtype))
        elif tgt == 'aten.unsqueeze.default':
            nodes.append(FrontendNode('unsqueeze', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.squeeze.dim':
            nodes.append(FrontendNode('squeeze', (node.args[0].name,), out, shape, dtype))
        elif tgt == 'aten.transpose.int':
            nodes.append(FrontendNode('transpose', (node.args[0].name,), out, shape, dtype,
                                      attrs={'dim0': int(node.args[1]), 'dim1': int(node.args[2])}))
        elif tgt == 'aten.permute.default':
            nodes.append(FrontendNode('transpose', (node.args[0].name,), out, shape, dtype,
                                      attrs={'perm': tuple(int(p) for p in node.args[1])}))
        elif tgt in ('aten.expand.default', 'aten.expand_as.default'):
            nodes.append(FrontendNode('expand', (node.args[0].name,), out, shape, dtype))
        elif tgt in ('aten._to_copy.default', 'aten.to.dtype', 'aten.type_as.default'):
            # _tensor_dtype normalizes unknown and integer metadata to fp32.
            # Inspect actual FX dtypes before eliding an activation copy.
            src = getattr(node.args[0].meta.get('val'), 'dtype', None)
            dst = getattr(node.meta.get('val'), 'dtype', None)
            requested = node.kwargs.get('dtype')
            if tgt == 'aten.to.dtype' and len(node.args) > 1:
                requested = node.args[1]
            elif tgt == 'aten.type_as.default':
                requested = getattr(node.args[1].meta.get('val'), 'dtype', None)
            activations = (torch.float32, torch.bfloat16)
            if src not in activations or dst not in activations or (requested is not None and requested != dst):
                raise ValueError(f'{tgt} cast cannot be elided (source={src}, target={dst}, requested={requested}). '
                                 'Only float32/bfloat16 activation copies are supported.')
            nodes.append(FrontendNode('contiguous', (node.args[0].name,), out, shape, dtype))
        elif tgt in ('aten.contiguous.default', 'aten.clone.default'):
            nodes.append(FrontendNode('contiguous', (node.args[0].name,), out, shape, dtype))
        elif tgt in ('aten.slice.Tensor', 'aten.slice_copy.Tensor'):
            dim = int(node.args[1]) if len(node.args) >= 2 else 0
            start = int(node.args[2]) if len(node.args) >= 3 and node.args[2] is not None else 0
            end = int(node.args[3]) if len(node.args) >= 4 and node.args[3] is not None else None
            step = int(node.args[4]) if len(node.args) >= 5 and node.args[4] is not None else 1
            nodes.append(FrontendNode('slice', (node.args[0].name,), out, shape, dtype, attrs={
                'dim': dim, 'start': start, 'end': end, 'step': step,
            }))
        elif tgt == 'aten.cat.default':
            tensors = tuple(t.name for t in node.args[0])
            dim = int(node.args[1]) if len(node.args) >= 2 else 0
            if all(t in constants for t in tensors):
                constants[out] = np.concatenate([constants[t] for t in tensors], axis=dim)
            else:
                nodes.append(FrontendNode('cat', tensors, out, shape, dtype, attrs={'dim': dim}))
        elif tgt == 'aten.stack.default':
            tensors = tuple(t.name for t in node.args[0])
            dim = int(node.args[1]) if len(node.args) >= 2 else 0
            nodes.append(FrontendNode('stack', tensors, out, shape, dtype, attrs={'dim': dim}))
        elif tgt == 'aten.roll.default':
            shifts = tuple(int(s) for s in node.args[1])
            dims = tuple(int(d) for d in node.args[2]) if len(node.args) >= 3 else ()
            nodes.append(FrontendNode('roll', (node.args[0].name,), out, shape, dtype,
                                      attrs={'shifts': shifts, 'dims': dims}))
        elif tgt == 'aten.flip.default':
            dims = tuple(int(d) for d in node.args[1])
            nodes.append(FrontendNode('flip', (node.args[0].name,), out, shape, dtype,
                                      attrs={'dims': dims}))
        elif tgt == 'aten.gather.default':
            dim = int(node.args[1])
            nodes.append(FrontendNode('gather', (node.args[0].name, node.args[2].name), out, shape, dtype,
                                      attrs={'dim': dim}))
        elif tgt == 'aten.index_select.default':
            src_n = node.args[0].name
            dim = int(node.args[1])
            idx_n = node.args[2].name
            idx_arr = constants.get(idx_n)
            if dim == 0 and idx_arr is not None:
                perm = tuple(int(v) for v in idx_arr.reshape(-1).tolist())
                nodes.append(FrontendNode('row_permute', (src_n,), out, shape, dtype, attrs={'perm': perm}))
            else:
                nodes.append(FrontendNode(tgt, (src_n, idx_n), out, shape, dtype, attrs={'dim': dim}))
        elif tgt == '<built-in function getitem>':
            src_tuple = node.args[0].name
            idx = int(node.args[1])
            if str(node.args[0].target) in ('aten.max.dim', 'aten.min.dim'):
                if idx == 0:
                    parent = node.args[0]
                    op = 'amax' if parent.target == torch.ops.aten.max.dim else 'amin'
                    nodes.append(FrontendNode(op, (parent.args[0].name,), out, shape, dtype, attrs={
                        'dims': (parent.args[1],), 'keepdim': len(parent.args) > 2 and parent.args[2]}))
            elif str(node.args[0].target) == 'aten.unbind.int':
                data, *dims = node.args[0].args
                nodes.append(static_select(data.name, out, shapes[data.name], dims[0] if dims else 0, idx, dtype))
            elif src_tuple in split_specs:
                src_n, dim, ranges = split_specs[src_tuple]
                st_i, en_i = ranges[idx]
                nodes.append(FrontendNode('slice', (src_n,), out, shape, dtype,
                                          attrs={'dim': dim, 'start': st_i, 'end': en_i, 'step': 1}))
            elif idx == 0 and any(nd.output == src_tuple and nd.op == 'maxpool2d' for nd in nodes):
                # `aten.max_pool2d_with_indices` returns `(values, indices)`; `[0]` is the pooled tensor!
                if any(u is not node and u.users for u in node.args[0].users):
                    raise ValueError('MaxPool supports only its values output')
                next(nd for nd in nodes if nd.output == src_tuple).output = out
            else:
                nodes.append(FrontendNode('getitem', (src_tuple,), out, shape, dtype, attrs={'index': idx}))
        elif tgt == 'aten.scaled_dot_product_attention.default':
            q_n, k_n, v_n = node.args[0].name, node.args[1].name, node.args[2].name
            mask_arg = node.args[3] if len(node.args) >= 4 else node.kwargs.get('attn_mask')
            dropout_p = float(node.args[4]) if len(node.args) >= 5 else float(node.kwargs.get('dropout_p', 0.0))
            is_causal = bool(node.args[5]) if len(node.args) >= 6 else bool(node.kwargs.get('is_causal', False))
            scale_kw = node.kwargs.get('scale')
            enable_gqa = bool(node.kwargs.get('enable_gqa', False))
            q_sh = shapes[q_n]
            k_sh = shapes[k_n]
            if is_causal and (len(q_sh) < 2 or len(k_sh) < 2 or q_sh[-2] != k_sh[-2]):
                raise ValueError('SDPA non-square causal attention is unsupported')
            if mask_arg is not None:
                # Consult original FX metadata before using any FP32-normalized constants.
                mask_val = mask_arg.meta.get('val') if isinstance(mask_arg, fx.Node) else None
                mask_name = mask_arg.name
                if getattr(mask_val, 'dtype', None) == torch.bool and mask_name in constants:
                    visible = constants[mask_name].astype(bool)
                    if not visible.any(axis=-1).all():
                        raise ValueError('Fully masked SDPA rows are unsupported')
                    mask_name = _fresh_torch(out + '_bias')
                    constants[mask_name] = np.where(visible, 0., -np.inf).astype('<f4')
                elif getattr(mask_val, 'dtype', None) not in (torch.float32, torch.bfloat16):
                    raise ValueError('SDPA requires an additive mask or a static Boolean mask')
                if is_causal:
                    raise ValueError('SDPA cannot combine an attention mask and is_causal')
            if enable_gqa:
                v_sh = shapes[v_n]
                if (len(q_sh) != 4 or len(k_sh) != 4 or k_sh[:3] != v_sh[:3]
                        or k_sh[0] != q_sh[0] or q_sh[1] % k_sh[1]):
                    raise ValueError('GQA requires matching KV heads dividing the query head count')
                repeats = q_sh[1] // k_sh[1]
                if repeats > 1:
                    def repeat_heads(src):
                        dst = _fresh_torch(src + '_heads')
                        shapes[dst] = (*q_sh[:2], *shapes[src][2:])
                        nodes.append(FrontendNode('repeat_interleave', (src,), dst, shapes[dst], dtype,
                                                  attrs={'dim': 1, 'repeats': repeats}))
                        return dst
                    k_n, v_n = repeat_heads(k_n), repeat_heads(v_n)
                    k_sh = shapes[k_n]
            if dropout_p != 0.0 or len(q_sh) != 4 or len(k_sh) != 4 or q_sh[-1] != k_sh[-1]:
                nodes.append(FrontendNode(tgt, (q_n, k_n, v_n), out, shape, dtype, attrs=dict(node.kwargs)))
            else:
                import math as _math
                sc_val = float(scale_kw) if scale_kw is not None else (1.0 / _math.sqrt(float(q_sh[-1])))
                kt_sh = (k_sh[0], k_sh[1], k_sh[3], k_sh[2])
                sc_sh = (q_sh[0], q_sh[1], q_sh[2], k_sh[2])
                kt_nm = f'{out}_sdpa_kt'
                qk_nm = f'{out}_sdpa_qk'
                sc_nm = f'{out}_sdpa_scaled'
                sm_nm = f'{out}_sdpa_probs'
                nodes.append(FrontendNode('transpose', (k_n,), kt_nm, kt_sh, dtype, attrs={'dim0': -2, 'dim1': -1}))
                nodes.append(FrontendNode('matmul', (q_n, kt_nm), qk_nm, sc_sh, dtype, attrs={'transB': 0}))
                nodes.append(FrontendNode('mul', (qk_nm,), sc_nm, sc_sh, dtype, attrs={'scalar': sc_val}))
                sm_in = sc_nm
                if is_causal:
                    cm_nm = f'{out}_sdpa_causal_mask'
                    tq, tk = int(q_sh[2]), int(k_sh[2])
                    tri = np.triu(np.full((1, 1, tq, tk), np.float32(-1e9), dtype='<f4'), k=1)
                    constants[cm_nm] = tri
                    shapes[cm_nm] = tri.shape
                    ma_nm = f'{out}_sdpa_masked'
                    nodes.append(FrontendNode('add', (sm_in, cm_nm), ma_nm, sc_sh, dtype))
                    sm_in = ma_nm
                if isinstance(mask_arg, fx.Node):
                    ma2_nm = f'{out}_sdpa_ext_masked'
                    nodes.append(FrontendNode('add', (sm_in, mask_name), ma2_nm, sc_sh, dtype))
                    sm_in = ma2_nm
                nodes.append(FrontendNode('softmax', (sm_in,), sm_nm, sc_sh, dtype, attrs={'dim': -1}))
                nodes.append(FrontendNode('matmul', (sm_nm, v_n), out, shape, dtype, attrs={'transB': 0}))
        elif tgt in ('aten.conv1d.default', 'aten.conv1d.padding'):
            x_n = node.args[0].name
            w_n = node.args[1].name
            b_n = node.args[2].name if len(node.args) >= 3 and isinstance(node.args[2], fx.Node) else None
            stride = int(node.args[3][0]) if len(node.args) >= 4 else 1
            pad = node.args[4] if len(node.args) >= 5 else (0,)
            dil = int(node.args[5][0]) if len(node.args) >= 6 else 1
            if isinstance(pad, str):
                if pad not in ('same', 'valid') or (pad == 'same' and stride != 1):
                    raise ValueError('Unsupported Conv1d padding')
                total = dil * (shapes[w_n][-1] - 1) if pad == 'same' else 0
                left, right = total // 2, total - total // 2
            else:
                left = right = int(pad[0])
            groups = int(node.args[6]) if len(node.args) >= 7 else 1
            in_shape = shapes[x_n]
            inps = (x_n, w_n, b_n) if b_n is not None else (x_n, w_n)
            nodes.append(FrontendNode('conv1d', inps, out, shape, dtype, attrs={
                'input_len': int(in_shape[2]),
                'stride': stride,
                'padding': left, 'padding_end': right,
                'dilation': dil,
                'groups': groups,
            }))
        elif tgt in ('aten.conv2d.default', 'aten.conv2d.padding'):
            x_n = node.args[0].name
            w_n = node.args[1].name
            b_n = node.args[2].name if len(node.args) >= 3 and isinstance(node.args[2], fx.Node) else None
            stride = tuple(int(v) for v in (node.args[3] if len(node.args) >= 4 else (1, 1)))
            pad = node.args[4] if len(node.args) >= 5 else (0, 0)
            dil = tuple(int(v) for v in (node.args[5] if len(node.args) >= 6 else (1, 1)))
            groups = int(node.args[6]) if len(node.args) >= 7 else 1
            if pad == 'same':
                ph, pw = ((k - 1) * d for k, d in zip(shapes[w_n][-2:], dil))
                pad4 = (ph // 2, pw // 2, ph - ph // 2, pw - pw // 2)
            elif pad == 'valid':
                pad4 = (0, 0, 0, 0)
            else:
                pad4 = tuple(pad) * 2 if len(pad) == 2 else tuple(pad)
            in_shape = shapes[x_n]
            inps = (x_n, w_n, b_n) if b_n is not None else (x_n, w_n)
            nodes.append(FrontendNode('conv2d', inps, out, shape, dtype, attrs={
                'input_hw': (int(in_shape[2]), int(in_shape[3])),
                'stride': stride,
                'padding': pad4,
                'dilation': dil,
                'groups': groups,
            }))
        elif tgt in ('aten.upsample_nearest2d.vec', 'aten.upsample_nearest2d.default'):
            x = node.args[0].name
            ishape = shapes[x]
            # Exact positive integer nearest-neighbor 2D upsampling
            scales = node.args[2:] if len(node.args) > 2 else ()
            if tgt.endswith('.vec') and scales and isinstance(scales[0], (list, tuple)):
                scales = tuple(scales[0])
            scales = tuple(float(v) for v in scales if v is not None)
            input_hw = tuple(ishape[-2:])
            output_hw = tuple(shape[-2:])
            integral = all(o >= i and o % i == 0 for i, o in zip(input_hw, output_hw))
            inferred = tuple(o // i for i, o in zip(input_hw, output_hw))
            if len(shape) == 4 and shape[:2] == ishape[:2] and integral and (not scales or inferred == scales):
                nodes.append(FrontendNode('nearest_nchw', (x,), out, shape, dtype,
                                          attrs={'input_hw': input_hw, 'scale_hw': inferred}))
            else:
                nodes.append(FrontendNode(tgt, (x,), out, shape, dtype))
        elif tgt == 'aten.grid_sampler_2d.default':
            feat_n = node.args[0].name
            grid_n = node.args[1].name
            interp_mode = int(node.args[2]) if len(node.args) >= 3 else 0
            pad_mode = int(node.args[3]) if len(node.args) >= 4 else 0
            align_c = bool(node.args[4]) if len(node.args) >= 5 else False
            if interp_mode != 0 or pad_mode not in (0, 1):
                raise Diagnostic(frontend='torch', op=tgt, reason='grid_sampler_2d requires bilinear (0) and zeros/border (0/1)')
            nodes.append(FrontendNode(
                'grid_sample_2d', (feat_n, grid_n), out, shape, dtype,
                attrs={'mode': 'bilinear', 'padding_mode': 'border' if pad_mode == 1 else 'zeros', 'align_corners': align_c},
            ))
        elif tgt == 'aten.pixel_shuffle.default':
            nodes.append(FrontendNode('pixel_shuffle', (node.args[0].name,), out, shape, dtype,
                                      dict(scale=int(node.args[1]))))
        elif tgt in ('aten.pad.default', 'aten.constant_pad_nd.default'):
            pads = tuple(map(int, node.args[1]))
            if tgt == 'aten.pad.default' and len(node.args) > 2 and node.args[2] != 'constant':
                raise Diagnostic(frontend='torch', op=tgt, reason='Only constant padding is supported')
            value_idx = 3 if tgt == 'aten.pad.default' else 2
            value = float(node.args[value_idx] or 0.) if len(node.args) > value_idx else 0.
            pairs = list(zip(pads[::2], pads[1::2]))[::-1]
            nodes.append(FrontendNode('pad', (node.args[0].name,), out, shape, dtype,
                                      dict(pads=[(0, 0)] * (len(shape) - len(pairs)) + pairs, value=value)))
        elif tgt == 'aten.batch_norm.default':
            x_node = node.args[0]
            x_n = x_node.name
            w_node = node.args[1] if len(node.args) >= 2 and isinstance(node.args[1], fx.Node) else None
            b_node = node.args[2] if len(node.args) >= 3 and isinstance(node.args[2], fx.Node) else None
            mean_node = node.args[3] if len(node.args) >= 4 and isinstance(node.args[3], fx.Node) else None
            var_node = node.args[4] if len(node.args) >= 5 and isinstance(node.args[4], fx.Node) else None
            training = bool(node.args[5]) if len(node.args) >= 6 else False
            eps = float(node.args[7]) if len(node.args) >= 8 else float(node.kwargs.get('eps', 1e-5))
            if (
                not training
                and mean_node is not None and var_node is not None
                and mean_node.name in constants and var_node.name in constants
                and (w_node is None or w_node.name in constants)
                and (b_node is None or b_node.name in constants)
            ):
                mean_arr = constants[mean_node.name].astype(np.float32).reshape(-1)
                var_arr = constants[var_node.name].astype(np.float32).reshape(-1)
                gamma_arr = (
                    constants[w_node.name].astype(np.float32).reshape(-1)
                    if w_node is not None else np.ones_like(mean_arr)
                )
                beta_arr = (
                    constants[b_node.name].astype(np.float32).reshape(-1)
                    if b_node is not None else np.zeros_like(mean_arr)
                )
                factor = gamma_arr / np.sqrt(var_arr + eps)
                if (
                    nodes and nodes[-1].output == x_n
                    and nodes[-1].op in ('conv2d', 'conv1d')
                    and len(x_node.users) == 1
                    and nodes[-1].inputs[1] in constants
                ):
                    conv_nd = nodes.pop()
                    w_arr = constants[conv_nd.inputs[1]].astype(np.float32)
                    b_arr = (
                        constants[conv_nd.inputs[2]].astype(np.float32).reshape(-1)
                        if len(conv_nd.inputs) >= 3 and conv_nd.inputs[2] in constants
                        else np.zeros(w_arr.shape[0], dtype=np.float32)
                    )
                    w_shape_bcast = (-1, 1, 1, 1) if w_arr.ndim == 4 else (-1, 1, 1)
                    wn = _fresh_torch(f'{out}__bn_w')
                    bn = _fresh_torch(f'{out}__bn_b')
                    constants[wn] = np.ascontiguousarray(w_arr * factor.reshape(w_shape_bcast), dtype='<f4')
                    constants[bn] = np.ascontiguousarray((b_arr - mean_arr) * factor + beta_arr, dtype='<f4')
                    nodes.append(FrontendNode(conv_nd.op, (conv_nd.inputs[0], wn, bn), out, shape, dtype, attrs=conv_nd.attrs))
                else:
                    in_sh = shapes.get(x_n, shape)
                    b_sh = (1, -1, 1, 1) if len(in_sh) == 4 else ((1, -1, 1) if len(in_sh) == 3 else (1, -1))
                    sc_n = _fresh_torch(f'{out}__bn_sc')
                    sh_n = _fresh_torch(f'{out}__bn_sh')
                    mid_n = _fresh_torch(f'{out}__bn_mul')
                    constants[sc_n] = np.ascontiguousarray(factor.reshape(b_sh), dtype='<f4')
                    constants[sh_n] = np.ascontiguousarray((beta_arr - mean_arr * factor).reshape(b_sh), dtype='<f4')
                    shapes[mid_n] = shape
                    nodes.append(FrontendNode('mul', (x_n, sc_n), mid_n, shape, dtype))
                    nodes.append(FrontendNode('add', (mid_n, sh_n), out, shape, dtype))
            else:
                arg_nodes = tuple(a.name for a in node.args if isinstance(a, fx.Node))
                nodes.append(FrontendNode(tgt, arg_nodes, out, shape, dtype, attrs=dict(node.kwargs)))
        elif tgt == 'aten.erf.default':
            nodes.append(FrontendNode('erf', (node.args[0].name,), out, shape, dtype))
        else:
            # Preserve unknown ATen op explicitly so canonicalizer reports exact gap (no CPU fallback)
            arg_nodes = tuple(a.name for a in node.args if isinstance(a, fx.Node))
            nodes.append(FrontendNode(tgt, arg_nodes, out, shape, dtype, attrs=dict(node.kwargs)))

    if not outputs:
        raise ValueError('Exported PyTorch graph has no output node')
    return FrontendGraph(inputs, constants, nodes, outputs[0], source_frontend='torch.export',
                         extra_outputs=outputs[1:]), runtime_inputs
