"""Compare logical bundle outputs with unmodified CPU models.

Set OPENNPU_SIM to a Verilator executable to check live stage edges too.
"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from opennpu import compile_model, verify_bundle
from opennpu.board.runtime import unpack_output_bytes
from opennpu.frontend.ops import Diagnostic
from opennpu.frontend.reference import Reference
from opennpu.verifier.capture import capture


def _audio_reduction(pool, reduce):
    import torch

    class Audio(torch.nn.Module):
        def forward(self, x):
            return reduce(pool(x, 2), -1)

    return Audio()


def avg_argmax():
    import torch
    return _audio_reduction(torch.nn.functional.avg_pool1d, torch.argmax)


def avg_sum():
    import torch
    return _audio_reduction(torch.nn.functional.avg_pool1d, torch.sum)


def avg_log_softmax():
    import torch
    return _audio_reduction(torch.nn.functional.avg_pool1d, torch.log_softmax)


def max_argmax():
    import torch
    return _audio_reduction(torch.nn.functional.max_pool1d, torch.argmax)


def max_sum():
    import torch
    return _audio_reduction(torch.nn.functional.max_pool1d, torch.sum)


def max_log_softmax():
    import torch
    return _audio_reduction(torch.nn.functional.max_pool1d, torch.log_softmax)


def regroup_audio():
    import torch

    class Regroup(torch.nn.Module):
        def forward(self, x):
            pooled = torch.nn.functional.avg_pool1d(x, 2)
            return torch.nn.functional.avg_pool1d(pooled.squeeze(0).reshape(1, 16, 16), 2)

    return Regroup()


def _unary(fn):
    import torch

    class Unary(torch.nn.Module):
        def forward(self, x):
            return fn(x)

    return Unary()


def selected_token():
    return _unary(lambda x: x.select(-2, -2))


def selected_column():
    return _unary(lambda x: x[:, -3])


def unbound_projection():
    return _unary(lambda x: x.reshape(1, 17, 3, 2, 16).unbind(-3)[1])


def small_filter():
    import torch
    torch.manual_seed(93)
    return torch.nn.Conv2d(8, 8, 3, padding=1, bias=False)


def narrow_norm():
    import torch
    return torch.nn.LayerNorm(32)


def leading_flip():
    import torch
    return _unary(lambda x: torch.roll(x.flip((0, -2)), 2, 1))


def feature_roll():
    import torch
    return _unary(lambda x: torch.roll(x, -8, -1))


def seventh_power():
    return _unary(lambda x: x.pow(7))


def biased_spatial_filter():
    import torch
    torch.manual_seed(14)
    return torch.nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=True)


def grouped_audio():
    import torch
    torch.manual_seed(911)
    return torch.nn.Conv1d(8, 16, 4, padding='same', groups=2)


def spatial_filter():
    import torch
    torch.manual_seed(31)
    from torch import nn
    return nn.Conv2d(32, 32, (5, 7), padding=(2, 3), groups=32, bias=False)


def max_index():
    return _unary(lambda x: x.argmax(-1))


def min_index():
    return _unary(lambda x: x.argmin(-1))


def sine():
    return _unary(lambda x: x.sin())


def cosine():
    return _unary(lambda x: x.cos())


def floor_values():
    return _unary(lambda x: x.floor())


def ceil_values():
    return _unary(lambda x: x.ceil())


def floor_plus_ceil():
    return _unary(lambda x: x.floor() + x.ceil())


def log_sigmoid():
    from torch import nn
    return nn.LogSigmoid()


def masked_logits():
    import torch

    class Masked(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('mask', torch.tensor([[0., -torch.inf] * 8]))

        def forward(self, x):
            return torch.softmax(x + self.mask, -1)

    return Masked()


def row_sums():
    from torch import nn

    class Sum(nn.Module):
        def forward(self, x):
            return x.sum(-1)

    return Sum()


def upsample_blend():
    from torch import nn
    return nn.Upsample((7, 9), mode='bilinear', align_corners=False)


def decoder_conv():
    import torch
    from torch import nn
    torch.manual_seed(101)
    return nn.ConvTranspose2d(3, 12, 3, stride=2, padding=1, output_padding=1)


def pooled_image():
    from torch import nn
    return nn.Sequential(nn.BatchNorm2d(12, affine=False), nn.AdaptiveMaxPool2d(1), nn.Hardswish())


def audio_chain():
    from torch import nn
    return nn.Sequential(nn.AvgPool1d(3, 2, 1), nn.Softplus(), nn.MaxPool1d(2), nn.LogSigmoid())


def contractions():
    import torch
    from torch import nn

    class Pairwise(nn.Module):
        def forward(self, x):
            return torch.einsum('bhid,bhjd->bhij', x, x * .7)

    return Pairwise()


def moments():
    import torch
    from torch import nn

    class Moments(nn.Module):
        def forward(self, x):
            return x.std(-1, keepdim=True) + x.var(-1, correction=0, keepdim=True)

    return Moments()


def row_deviation():
    from torch import nn

    class Deviation(nn.Module):
        def forward(self, x):
            return x.std(-1)

    return Deviation()


def spatial_variance():
    from torch import nn

    class Variance(nn.Module):
        def forward(self, x):
            return x.relu().var((2, 3))

    return Variance()


def channel_scalar():
    from torch import nn

    class Router(nn.Module):
        def forward(self, x):
            return x * x.softmax(-1)[:, 3:4]

    return Router()


def image_log():
    from torch import nn
    return nn.Sequential(nn.Tanh(), nn.LogSigmoid())


def per_head_norm():
    import torch
    from torch import nn

    class PerHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('scale', torch.linspace(.75, 1.25, 32))

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, True) + 1e-5) * self.scale

    return PerHead()


def positions():
    import torch
    from torch import nn

    class Fourier(nn.Module):
        def forward(self, x):
            return x.sin() + .2 * x.cos()

    return Fourier()


def integer_parts():
    from torch import nn

    class IntegerParts(nn.Module):
        def forward(self, x):
            return x.floor() + x.ceil() + x.round()

    return IntegerParts()


def classifier():
    import torch
    from torch import nn
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Conv2d(1, 6, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(1), nn.Linear(256, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10),
    )


def spatial():
    import torch
    from torch import nn
    torch.manual_seed(42)
    return nn.Sequential(nn.Conv2d(3, 7, 3), nn.Flatten(1))


def pooled():
    import torch
    from torch import nn
    torch.manual_seed(42)
    return nn.Sequential(nn.Conv2d(3, 32, 3), nn.AdaptiveAvgPool2d(2),
                         nn.Flatten(1), nn.Linear(128, 16))


def pointwise():
    import torch
    from torch import nn

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, 3)
            self.drop = nn.Dropout()
            self.fc = nn.Linear(384, 16, bias=False)

        def forward(self, x):
            flat = self.conv(x).view(1, -1)
            return self.fc(self.drop(flat.relu()) * 0.75)

    torch.manual_seed(42)
    return Projection()


def scaled():
    import torch
    from torch import nn

    class Scale(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("factor", torch.linspace(0.1, 1.5, 384))

        def forward(self, x):
            return x * self.factor

    torch.manual_seed(42)
    return nn.Sequential(nn.Conv2d(3, 16, 3), nn.Flatten(1), Scale(), nn.Linear(384, 16, bias=False))


def hard_mlp():
    import torch
    from torch import nn
    torch.manual_seed(42)
    layers = []
    for _ in range(4):
        layers.extend([nn.Linear(64, 64, bias=False), nn.Hardswish()])
    return nn.Sequential(*layers)


def squeeze_excite():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.dw = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.reduce = nn.Conv2d(32, 32, 1)
            self.expand = nn.Conv2d(32, 32, 1)
            self.project = nn.Conv2d(32, 32, 1)

        def forward(self, x):
            z = F.hardswish(self.dw(x))
            gate = self.expand(self.reduce(self.pool(z)).relu())
            return F.hardswish(self.project(z * F.hardsigmoid(gate)))

    torch.manual_seed(42)
    return Block()


def hard_swish():
    from torch import nn
    return nn.Hardswish()


def hard_sigmoid():
    from torch import nn
    return nn.Hardsigmoid()


def narrow_activation():
    from torch import nn
    return nn.Sequential(nn.CELU(.875), nn.GELU())


def mish():
    from torch import nn
    return nn.Mish()


def cutoff():
    from torch import nn
    return nn.Sequential(nn.Tanh(), nn.Hardshrink(.5))


def projected_attention():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Project(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(48, 48, bias=False)
            self.register_buffer('bias', torch.randn(3, 3, 3) * .1, persistent=False)

        def forward(self, x):
            q = self.proj(x).view(1, 3, 3, 16).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, q, q, attn_mask=self.bias)
            return x + y.transpose(1, 2).reshape(1, 3, 48)

    return Project().bfloat16()


def window_projection():
    from torch import nn

    class Windows(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(16, 32)

        def forward(self, x):
            y = x.view(1, 2, 2, 2, 4, 16).permute(0, 1, 3, 2, 4, 5)
            return self.layer(y.reshape(32, 16))

    return Windows().half()


def branch_outputs():
    from torch import nn

    class Branch(nn.Module):
        def forward(self, hidden, cond):
            z = hidden.relu()
            return z + cond, z, cond, z

    return Branch()


def irregular_mean():
    from torch import nn
    return nn.AdaptiveAvgPool2d((3, 4))


def irregular_max():
    from torch import nn
    return nn.AdaptiveMaxPool2d((3, 4))


def padded_norm():
    from torch import nn

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(17)

        def forward(self, x):
            return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    return Norm()


def ceil_pool():
    from torch import nn
    return nn.MaxPool2d(3, 2, 1, ceil_mode=True)


def causal():
    from torch import nn
    from torch.nn import functional as F

    class Attention(nn.Module):
        def forward(self, x):
            return F.scaled_dot_product_attention(x, x, x, is_causal=True)

    return Attention()


def log_probs():
    from torch import nn
    return nn.LogSoftmax(-1)


def minimum_index():
    from torch import nn

    class Minimum(nn.Module):
        def forward(self, x):
            return x.argmin(-1)

    return Minimum()


def ordered():
    from torch import nn
    return nn.Sequential(spatial(), nn.Softmax(dim=1))


def column_product():
    import torch
    from torch import nn

    class Product(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('coeff', torch.arange(1, 49).float().reshape(1, 48))

        def forward(self, x):
            return x * self.coeff - self.coeff

    return Product()


def kv_repeat():
    from torch import nn

    class Repeat(nn.Module):
        def forward(self, x):
            return x.repeat_interleave(3, dim=1)

    return Repeat()


def kv_expand():
    from torch import nn

    class Expand(nn.Module):
        def forward(self, x):
            return x.unsqueeze(2).expand(-1, -1, 3, -1, -1).reshape(1, 6, 5, 16)

    return Expand()


def audio():
    import torch
    torch.manual_seed(3)
    return torch.nn.Conv1d(8, 12, 3, stride=2, padding=1)


def global_pool():
    from torch import nn
    return nn.AdaptiveAvgPool2d(1)


def spatial_mean():
    from torch import nn

    class Mean(nn.Module):
        def forward(self, x):
            return x.mean((2, 3))

    return Mean()


def projection():
    import torch
    torch.manual_seed(0)
    return torch.nn.Linear(96, 128, bias=False)


def short_projection():
    import torch
    torch.manual_seed(39)
    return torch.nn.Linear(24, 13, bias=True)


def padded_filter():
    import torch
    torch.manual_seed(41)
    return torch.nn.Conv2d(16, 32, 3, padding=1, bias=False)


def spatial_groups():
    import torch
    return torch.nn.GroupNorm(4, 16)


def near_unit_variance():
    import torch
    return torch.nn.LayerNorm(64, eps=1.e-10)


def patch_tokens():
    import torch

    class Tokens(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.max_pool2d(x, 1).flatten(2).transpose(1, 2)
    return Tokens()


def channel_energy():
    import torch

    class Energy(torch.nn.Module):
        def forward(self, x):
            return torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True)
    return Energy()


def temporal_filter():
    import torch

    class Filter(torch.nn.Module):
        def forward(self, x):
            y = torch.nn.functional.max_pool1d(x.transpose(1, 2), 3, 1, 1)
            return y.transpose(1, 2)
    return Filter()


def scalar_outer():
    import torch

    class Outer(torch.nn.Module):
        def forward(self, x):
            t = x.transpose(0, 1)
            return t.transpose(0, 1) - t
    return Outer()


def shifted_grid():
    import torch

    class Shift(torch.nn.Module):
        def forward(self, x):
            return torch.roll(x.relu(), (-1, 2), (1, 2))
    return Shift()


class LayoutContractTests(unittest.TestCase):
    def test_image_layout_requires_proven_axes(self):
        from opennpu.frontend.canonical import FrontendGraph, FrontendNode, image_layouts
        from opennpu.scheduler.partitioner import tensor_layouts

        shape = (1, 16, 16, 16)
        nodes = [
            FrontendNode('maxpool2d', ('x',), 'image', shape),
            FrontendNode('transpose', ('image',), 'last', shape, attrs={'perm': (0, 2, 3, 1)}),
            FrontendNode('add', ('last', 'image'), 'mixed', shape),
            FrontendNode('transpose', ('last',), 'twice', shape, attrs={'perm': (0, 2, 3, 1)}),
            FrontendNode('unknown', ('image',), 'unknown', shape),
            FrontendNode('layernorm', ('image',), 'norm', shape),
            FrontendNode('relu', ('image',), 'active', shape),
        ]
        graph = FrontendGraph({'x': (shape, 'fp32')}, {}, nodes, 'active')
        expected = dict(x='nchw', image='nchw', last='nhwc', mixed='rows',
                        twice='rows', unknown='rows', norm='rows', active='nchw')
        self.assertEqual(image_layouts(graph, nodes), expected)
        self.assertEqual(tensor_layouts(graph, nodes), expected)

    def test_nct_requires_verified_operands(self):
        from opennpu.frontend.canonical import FrontendGraph, FrontendNode
        from opennpu.scheduler.partitioner import tensor_layouts

        shape = (1, 16, 16)
        constants = {k: np.ones(s, dtype=np.float32) for k, s in
                     [('ch', (1, 16, 1)), ('column', (16, 1)), ('time', (1, 1, 16)), ('full', shape), ('weight', (16, 16))]}
        nodes = [
            FrontendNode('avgpool1d', ('x',), 'pool', shape),
            FrontendNode('reshape', ('pool',), 'same', shape),
            FrontendNode('relu', ('same',), 'act', shape),
            FrontendNode('mul', ('pool', 'act'), 'both', shape),
            FrontendNode('add', ('ch', 'both'), 'channel', shape),
            FrontendNode('sub', ('channel', 'column'), 'bias', shape),
            FrontendNode('add', ('pool', 'time'), 'temporal', shape),
            FrontendNode('mul', ('full', 'pool'), 'ordinary', shape),
            FrontendNode('where', ('time', 'pool', 'act'), 'mask', shape),
            FrontendNode('future_op', ('pool',), 'unknown', shape),
            FrontendNode('linear', ('pool', 'weight'), 'rows', shape),
            FrontendNode('add', ('rows', 'pool'), 'mixed', shape),
            FrontendNode('maxpool1d', ('rows',), 'again', (1, 16, 8)),
        ]
        graph = FrontendGraph({'x': ((1, 16, 32), 'fp32')}, constants, nodes, 'again')
        layouts = tensor_layouts(graph, nodes)
        self.assertEqual({name for name, layout in layouts.items() if layout == 'nct'},
                         {'x', 'pool', 'same', 'act', 'both', 'channel', 'bias', 'again'})

    def test_tolerance_preserves_physical_verdict(self):
        a = np.array([1.0, -1.0], dtype=np.float32)
        b = np.nextafter(a, np.float32(2.0))
        metrics = Reference('cosine').compare(a, b, exact=False)
        self.assertTrue(metrics['passed'])
        self.assertFalse(metrics['exact'])
        self.assertGreater(metrics['psnr_db'], 120)
        self.assertFalse(Reference().compare(a, b, exact=False)['passed'])
        self.assertFalse(Reference('cosine', max_abs_diff=0).compare(a, b, exact=False)['passed'])

    def test_unpack_drops_padding_before_reshape(self):
        data = np.array([[1, 4, 99, 99], [2, 5, 99, 99], [3, 6, 99, 99]], dtype='<f4')
        task = dict(output_bytes=data.nbytes, output_dtype='fp32', physical_output_shape=[3, 4],
                    logical_output_shape=[1, 2, 3], spatial_output_shape=[1, 2, 1, 3])
        np.testing.assert_array_equal(unpack_output_bytes(data.tobytes(), task), [[[1, 2, 3], [4, 5, 6]]])
        for malformed in ([1, 2, 2, 2], [1, 3, 1, 2], [2, 1, 1, 3]):
            with self.assertRaises(ValueError):
                unpack_output_bytes(data.tobytes(), dict(task, spatial_output_shape=malformed))

    def test_hard_swish_program_and_breakpoints(self):
        from opennpu.frontend.lowlevel import build_v10_vstream_unary_imem, eval_vpu_unary
        _, meta = build_v10_vstream_unary_imem('hardswish')
        self.assertFalse(meta.get('pwl64'))
        x = np.array([-4, -3, -1, -1e-5, 0, 1e-5, 3, 4], dtype='<f4')
        actual = eval_vpu_unary(x.view('<u4'), mode='hardswish').view('<f4')
        np.testing.assert_allclose(actual, x * np.clip(x + 3, 0, 6) / 6, rtol=2e-7)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('onnx'),
                     'requires torch and onnx')
class ModelTests(unittest.TestCase):
    def compare(self, factory, shape, routes=('direct',), scale=1.0, limit=512, sample=None, check=None,
                single_op=False):
        import torch
        torch.manual_seed(17)
        x = torch.randn(shape) * scale if sample is None else sample
        model = factory().eval()
        with torch.no_grad():
            target = model(x).numpy()
        check = check or self.check_fp32
        for route in routes:
            with self.subTest(model=factory.__name__, route=route), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                bundle = work / 'bundle'
                np.save(work / 'x.npy', x.numpy())
                if route in ('onnx', 'onnx18'):
                    torch.onnx.export(model, (x,), work / 'model.onnx', input_names=['x'],
                                      output_names=['output'], opset_version=18 if route == 'onnx18' else 17,
                                      dynamo=False)
                    source = dict(onnx=work / 'model.onnx')
                else:
                    source = dict(torch=f'{__file__}:{factory.__name__}', input_shape=','.join(map(str, shape)),
                                  torch_route='onnx' if route == 'bridge' else 'direct')
                torch.compiler.reset()
                compile_model(**source, inputs=work / 'x.npy', quant='bf16', out=bundle, max_stage_ops=limit)
                self.assertTrue(verify_bundle(bundle, strict=True)['verified'])
                manifest = json.loads((bundle / 'bundle_manifest.json').read_text(encoding='utf-8'))
                if single_op:
                    self.assertEqual(len(manifest['stages']), 1)
                elif limit < 512:
                    self.assertGreater(len(manifest['stages']), 1)
                last = bundle / manifest['stages'][-1]
                expected = unpack_output_bytes(last.with_name('expected.bin').read_bytes(),
                                               json.loads(last.read_text(encoding='utf-8')))
                check(expected, target)
                if os.environ.get('OPENNPU_SIM'):
                    observations = {}
                    policy = Reference('cosine', 0.99999)
                    capture({'test': bundle}, os.environ['OPENNPU_SIM'], observations, policy=policy)
                    actual, ref = observations['test']
                    self.assertTrue(policy.compare(actual, ref, exact=np.array_equal(actual, ref))['passed'])
                    check(actual, target)

    def check_fp32(self, actual, target):
        self.assertEqual(actual.shape, target.shape)
        if target.dtype.kind in 'iu':
            np.testing.assert_array_equal(actual, target)
            return
        a, b = actual.ravel().astype(float), target.ravel().astype(float)
        self.assertGreaterEqual(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), 0.9999)
        self.assertLess(np.sqrt(np.mean((a - b)**2)) / np.max(abs(b)), 10**(-50 / 20))

    def test_rsqrt_last_bin(self):
        import torch
        # Eight rows just below one used to come back at twice the scale.
        x = (1. + torch.arange(-20, 12, dtype=torch.float32)[:, None] * 2.**-24).repeat(1, 64)
        x[:, ::2] *= -1
        self.compare(near_unit_variance, tuple(x.shape), sample=x,
                     check=lambda a, b: np.testing.assert_allclose(a, b, atol=4.e-6))

    def test_spatial_tokens_and_axes(self):
        import torch
        # Use exactly representable BF16 values to isolate movement errors.
        for factory, shape in ((patch_tokens, (1, 16, 4, 8)), (shifted_grid, (1, 5, 7, 16)),
                               (temporal_filter, (1, 12, 16)), (scalar_outer, (8, 1))):
            x = torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape) % 127 - 63
            self.compare(factory, shape, ('direct', 'onnx18'), sample=x, check=np.testing.assert_array_equal)
        self.compare(channel_energy, (1, 5, 7, 16), ('direct', 'onnx', 'onnx18'))

    def test_audio_time_axis(self):
        import torch
        for c, t in ((16, 32), (32, 16)):
            channels = torch.arange(c, dtype=torch.float32).view(1, c, 1)
            for factory in (avg_argmax, max_argmax, avg_sum, max_sum, avg_log_softmax, max_log_softmax):
                x = channels.expand(1, c, t).contiguous()
                if factory in (avg_argmax, max_argmax):
                    x = x - torch.arange(t) / 64.
                for limit in (512, 1):
                    with self.subTest(shape=x.shape, limit=limit):
                        self.compare(factory, x.shape, ('direct', 'onnx', 'onnx18'), sample=x, limit=limit,
                                     check=lambda a, b: np.testing.assert_allclose(a, b, atol=2e-5, rtol=0))

    def test_audio_views_restore_time_axis(self):
        from itertools import product
        from unittest.mock import patch
        import torch

        class Audio(torch.nn.Module):
            def forward(self, x):
                y = pool(x, 2)
                rows = y.squeeze(0) if view == 'squeeze' else y.reshape(c, t // 2)
                return reduce(rows, -1)

        pools = (torch.nn.functional.avg_pool1d, torch.nn.functional.max_pool1d)
        reductions = (torch.argmax, torch.argmin, torch.sum, torch.log_softmax)
        for c, t in ((16, 32), (32, 16)):
            # Exact BF16 integers distinguish channel and time even for square outputs.
            x = torch.arange(c, dtype=torch.float32)[None, :, None] - torch.arange(t)
            for pool, view, reduce, limit in product(pools, ('squeeze', 'reshape'), reductions, (512, 1)):
                with self.subTest(shape=x.shape, pool=pool.__name__, view=view, op=reduce.__name__, limit=limit):
                    # Supply the parameterized module to the direct importer in memory.
                    with patch('opennpu.frontend.importer.load_module', lambda _: Audio()):
                        self.compare(Audio, x.shape, ('direct', 'onnx', 'onnx18'), sample=x, limit=limit,
                                     check=lambda a, b: np.testing.assert_allclose(a, b, atol=2e-5, rtol=0))

    def test_audio_projection_order(self):
        from itertools import product
        from unittest.mock import patch
        import torch

        class Reverse(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(t, t, bias=False)
                with torch.no_grad():
                    self.fc.weight.copy_(torch.eye(t).flip(0))

            def forward(self, x):
                y = torch.nn.functional.avg_pool1d(x, 2)
                if order == 'early':
                    return self.fc(y.squeeze(0)).argmax(-1)
                if order == 'same':
                    return self.fc(y.reshape(1, c, t)).reshape(c, t).argmax(-1)
                z = self.fc(y)
                return (z.squeeze(0) if order == 'late' else z).argmax(-1)

        # Reversing time puts the maximum at t-1. Reversing channels leaves it at zero.
        for (c, t), order, limit in product(((16, 16), (16, 32), (32, 16)),
                                            ('early', 'late', 'same', 'direct'), (512, 1)):
            x = torch.arange(c, dtype=torch.float32)[None, :, None] - torch.arange(2 * t)
            with self.subTest(shape=x.shape, order=order, limit=limit):
                with patch('opennpu.frontend.importer.load_module', lambda _: Reverse()):
                    self.compare(Reverse, x.shape, ('direct', 'onnx', 'onnx18'), sample=x,
                                 limit=limit, check=np.testing.assert_array_equal)

    def test_image_axes_before_and_after_cuts(self):
        from unittest.mock import patch
        import torch
        import torch.nn.functional as F

        class Image(torch.nn.Module):
            def forward(self, x):
                return head(F.max_pool2d(x, 1))

        x = torch.arange(16 * 3 * 16).reshape(1, 16, 3, 16).float() % 31 - 15
        for head in (lambda y: y.sum(-1), lambda y: y.argmax(-1), lambda y: y.softmax(-1),
                     lambda y: y.max(-1).values, lambda y: y.amin((2, 3)), lambda y: y.cumsum(-1),
                     lambda y: F.layer_norm(y, (16,)), lambda y: y.squeeze(0).unsqueeze(0),
                     lambda y: torch.cat([y.permute(0, 2, 3, 1)] * 2, -1),
                     lambda y: y.permute(0, 2, 3, 1)[:, 1:, :, :],
                     lambda y: y.split(8, 1)[1]):
            for limit in (1, 512):
                with patch('opennpu.frontend.importer.load_module', lambda _: Image()):
                    self.compare(Image, x.shape, ('direct', 'onnx'), sample=x, limit=limit,
                                 check=lambda a, b: np.testing.assert_allclose(a, b, atol=2e-5, rtol=0))

    def test_repeat_and_normalize(self):
        from unittest.mock import patch
        import torch
        import torch.nn.functional as F

        class Rows(torch.nn.Module):
            def forward(self, x):
                return head(x)

        x = torch.arange(35).reshape(5, 7).float() - 17
        x[0].zero_()
        for head in (lambda t: t.repeat(2, 2), lambda t: torch.tile(t, (2,)),
                     lambda t: F.normalize(t, dim=-1)):
            with patch('opennpu.frontend.importer.load_module', lambda _: Rows()):
                self.compare(Rows, x.shape, ('direct', 'onnx', 'onnx18'), sample=x)

    def test_grouped_attention_mask(self):
        from unittest.mock import patch
        import torch
        import torch.nn.functional as F

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('visible', torch.ones(8, 8, dtype=torch.bool).tril())

            def forward(self, x):
                return F.scaled_dot_product_attention(x, x[:, :2], x[:, 2:], self.visible,
                                                      scale=0.17, enable_gqa=True)

        with patch('opennpu.frontend.importer.load_module', lambda _: Attention()):
            self.compare(Attention, (1, 4, 8, 16))

    def test_packed_image_expansions(self):
        from unittest.mock import patch
        import torch
        from torch import nn

        def model():
            return nn.Sequential(nn.Upsample((5, 7), mode='bilinear', align_corners=True),
                                 nn.Hardswish(), nn.ELU(.75), nn.LogSigmoid())

        with patch('opennpu.frontend.importer.load_module', lambda _: model()):
            self.compare(model, (1, 16, 3, 4), ('direct', 'onnx18'))

    def test_audio_direct_consumers(self):
        from itertools import product
        from unittest.mock import patch
        import torch

        class Audio(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if op == 'linear':
                    self.head = torch.nn.Linear(t, t, bias=False)
                    with torch.no_grad():
                        self.head.weight.copy_(torch.eye(t).flip(0))
                elif op in ('layernorm', 'rmsnorm'):
                    norm = torch.nn.LayerNorm if op == 'layernorm' else torch.nn.RMSNorm
                    self.head = norm(t, eps=1e-5)
                    with torch.no_grad():
                        self.head.weight.copy_(1 + torch.arange(t) / 32.)
                elif op == 'softmax':
                    self.head = torch.nn.Softmax(dim=-1)
                elif op == 'time':
                    self.register_buffer('bias', torch.arange(t, dtype=torch.float32)[None, None, :])
                elif op == 'channel':
                    self.register_buffer('bias', torch.arange(c, dtype=torch.float32)[None, :, None])

            def forward(self, x):
                y = pool(x, 2)
                if op == 'output':
                    return y
                if op in ('time', 'channel'):
                    return y + self.bias
                if op == 'rmsnorm' and torch.onnx.is_in_onnx_export():
                    # Opsets 17 and 18 express RMSNorm using primitive operators.
                    return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + 1e-5) * self.head.weight
                return self.head(y)

        pools = (torch.nn.functional.avg_pool1d, torch.nn.functional.max_pool1d)
        ops = ('linear', 'layernorm', 'rmsnorm', 'softmax', 'time', 'channel', 'output')
        for (c, t), pool, op, limit in product(((16, 16), (16, 32), (32, 16)), pools, ops, (512, 1)):
            x = torch.arange(c, dtype=torch.float32)[None, :, None] - torch.arange(2 * t)
            # Native RMSNorm writes BF16. The other floating-point heads write FP32.
            tol = 0.004 if op == 'rmsnorm' else 0.
            atol = 2e-5 if op in ('softmax', 'layernorm', 'rmsnorm') else 0.
            with self.subTest(shape=x.shape, pool=pool.__name__, op=op, limit=limit):
                with patch('opennpu.frontend.importer.load_module', lambda _: Audio()):
                    self.compare(Audio, x.shape, ('direct', 'onnx', 'onnx18'), sample=x, limit=limit,
                                 single_op=op == 'output',
                                 check=lambda a, b: np.testing.assert_allclose(a, b, atol=atol, rtol=tol))

    def test_audio_view_before_another_pool(self):
        import torch
        x = torch.arange(32, dtype=torch.float32)[None, :, None] - torch.arange(16)
        for limit in (512, 1):
            self.compare(regroup_audio, x.shape, ('direct', 'onnx', 'onnx18'), sample=x, limit=limit,
                         check=np.testing.assert_array_equal)

    def test_numeric_boundaries(self):
        import torch
        ties = torch.tensor([[-0., 0., -1., -1., -2., -1., -2., -1.],
                             [0., -0., -1., -1., -2., -1., -2., -1.]])
        tiny = torch.tensor([[1.e-37, -1.e-37]]).repeat(2, 8)
        masked = torch.tensor([[0., 2.e30], [-1.e38, 1.e38], [1.e38, -1.e38],
                               [-3.e38, 3.e38], [3.e38, -3.e38]]).repeat(1, 8)
        routes = ('direct', 'onnx', 'onnx18')
        for fn, x in ((max_index, ties), (min_index, -ties), (floor_values, tiny), (ceil_values, tiny),
                      (floor_plus_ceil, tiny), (masked_logits, masked)):
            self.compare(fn, x.shape, routes, sample=x, check=np.testing.assert_array_equal)
        scores = torch.linspace(-3., 4., 32).reshape(2, 16)
        self.compare(masked_logits, scores.shape, routes, sample=scores,
                     check=lambda a, b: np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5))
        tail = torch.arange(17., 33.).reshape(1, -1)
        self.compare(log_sigmoid, tail.shape, routes, sample=tail,
                     check=lambda a, b: np.testing.assert_allclose(a, b, atol=1e-20, rtol=2e-5))

        def check_phase(actual, expected):
            self.assertLessEqual(np.abs(actual).max(), 1.)
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0)

        angles = torch.linspace(-1000., 1000., 1024).reshape(-1, 16)
        edge = torch.tensor([1.e8, -1.e8, 100000072., -100000072.]).repeat(1, 4)
        for fn in (sine, cosine):
            x = torch.cat((angles, edge))
            self.compare(fn, x.shape, routes, sample=x, check=check_phase)

    def test_irregular_bins_ceil_edges_and_padded_channels(self):
        import torch
        for factory in (irregular_mean, irregular_max):
            self.compare(factory, (1, 7, 7, 11))
        negative = -torch.rand(1, 7, 6, 8) - 1
        self.compare(ceil_pool, negative.shape, ('direct', 'onnx18'), sample=negative)
        self.compare(padded_norm, (1, 17, 3, 5), ('direct', 'onnx18'))

    def test_projection_padding_does_not_add_heads_or_change_windows(self):
        import torch
        for factory, shape, quant, threshold in (
                (projected_attention, (1, 3, 48), 'w4g32', .25),
                (window_projection, (1, 4, 8, 16), 'bf16', .025)):
            with self.subTest(quant=quant), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                torch.manual_seed(0)
                model = factory().float().eval()
                x = torch.randn(shape)
                with torch.no_grad():
                    target = model(x).numpy()
                np.save(work / 'input.npy', x.numpy())
                bundle = work / 'bundle'
                compile_model(torch=f'{__file__}:{factory.__name__}', input_shape=shape,
                              inputs=work / 'input.npy', torch_route='direct', quant=quant,
                              partition='single', out=bundle)
                self.assertTrue(verify_bundle(bundle, strict=True)['verified'])
                if os.environ.get('OPENNPU_SIM'):
                    observed = {}
                    report = capture({'graph': bundle}, os.environ['OPENNPU_SIM'], observed,
                                     policy=Reference('cosine', .9999))
                    self.assertTrue(report['passed'])
                    actual = observed['graph'][0]
                    self.assertEqual(actual.shape, target.shape)
                    self.assertLess(np.linalg.norm(actual - target) / np.linalg.norm(target), threshold)
                    self.assertGreaterEqual(Reference('cosine').compare(
                        actual, target, exact=np.array_equal(actual, target))['cosine'], 1 - threshold**2 / 2)

    def test_ordered_outputs_live_across_cuts(self):
        import torch
        from opennpu import run_bundle
        from opennpu.bundle import make_plan

        x = torch.arange(48, dtype=torch.float32).view(3, 16) - 10
        c = x.flip(1) * .25
        targets = branch_outputs()(x, c)
        for route in ('direct', 'onnx'):
            with self.subTest(route=route), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                np.savez(work / 'in.npz', cond=c.numpy(), hidden=x.numpy())
                bundle = work / 'bundle'
                doc = compile_model(torch=f'{__file__}:branch_outputs', torch_route=route,
                                    inputs=work / 'in.npz', out=bundle, max_stage_ops=1)
                self.assertTrue(verify_bundle(bundle, strict=True)['verified'])
                self.assertEqual(len(doc['output_stages']), len(targets))
                self.assertEqual(doc['output_stages'][1], doc['output_stages'][3])
                for invalid in ([], ['unknown'], doc['output_stages'][1:]):
                    with self.assertRaises(ValueError):
                        make_plan(bundle, dict(doc, output_stages=invalid))
                if os.environ.get('OPENNPU_SIM'):
                    observed = {}
                    report = capture({'graph': bundle}, os.environ['OPENNPU_SIM'], observed,
                                     policy=Reference('cosine', .9999))
                    self.assertTrue(report['passed'])
                    for y, target in zip(observed['graph'][0], targets, strict=True):
                        np.testing.assert_array_equal(y, target.numpy())
                receipt = run_bundle(bundle, input=work / 'in.npz', out_dir=work / 'run')
                self.assertEqual([entry['stage_id'] for entry in receipt['outputs']], doc['output_stages'])
                for entry in receipt['outputs']:
                    self.assertEqual(np.load(work / 'run' / entry['output']).shape, tuple(x.shape))

    def test_modern_cast_like_and_uneven_split(self):
        import onnx
        import torch
        from onnx import TensorProto, helper, numpy_helper

        x = torch.arange(7 * 16, dtype=torch.float32).reshape(7, 16)
        targets = torch.chunk(x + 2, 3, dim=0)
        scalar = numpy_helper.from_array(np.array(2, dtype=np.int64), 'two')
        nodes = [
            helper.make_node('CastLike', ['two', 'x'], ['bias']),
            helper.make_node('Add', ['x', 'bias'], ['biased']),
            helper.make_node('Split', ['biased'], ['a', 'b', 'c'], axis=0, num_outputs=3),
        ]
        inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, list(x.shape))]
        outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, list(y.shape))
                   for name, y in zip('abc', targets)]
        graph = helper.make_graph(nodes, 'cast_and_split', inputs, outputs, [scalar])
        for version in (18, 19):
            with self.subTest(opset=version), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', version)])
                onnx.save(model, work / 'model.onnx')
                np.save(work / 'x.npy', x.numpy())
                bundle = work / 'bundle'
                compile_model(onnx=work / 'model.onnx', inputs=work / 'x.npy', out=bundle)
                self.assertTrue(verify_bundle(bundle, strict=True)['verified'])
                if os.environ.get('OPENNPU_SIM'):
                    observed = {}
                    report = capture({'graph': bundle}, os.environ['OPENNPU_SIM'], observed,
                                     policy=Reference('cosine', .9999))
                    self.assertTrue(report['passed'])
                    for y, target in zip(observed['graph'][0], targets, strict=True):
                        np.testing.assert_array_equal(y, target.numpy())

    def test_row_packing_preserves_reduction_boundaries(self):
        import torch
        x = torch.arange(64, dtype=torch.float32).reshape(4, 16)
        for factory in (log_probs, row_sums):
            self.compare(factory, x.shape, ('direct', 'onnx', 'onnx18'), sample=x)

    def test_spatial_and_audio_cuts(self):
        for factory, shape, limit in (
                (decoder_conv, (1, 3, 3, 5), 512), (upsample_blend, (1, 20, 4, 5), 512),
                (pooled_image, (1, 12, 6, 8), 1), (audio_chain, (1, 20, 17), 1),
                (spatial_variance, (1, 12, 5, 7), 512)):
            self.compare(factory, shape, ('direct', 'onnx18'), limit=limit)
        self.compare(image_log, (1, 20, 4, 5), ('onnx',), limit=1)

    def test_contractions_and_reductions(self):
        for factory, shape in ((contractions, (1, 2, 16, 20)), (moments, (7, 12)),
                               (row_deviation, (5, 32)),
                               (per_head_norm, (1, 4, 7, 32)), (channel_scalar, (7, 16))):
            self.compare(factory, shape, ('direct', 'onnx18'))

    def test_runtime_math(self):
        import torch
        self.compare(positions, (3, 16), ('direct', 'onnx'), scale=64.)
        x = torch.arange(-16, 16, .5).view(4, 16)
        self.compare(integer_parts, x.shape, ('direct', 'onnx18'), sample=x)

    def test_dynamic_embedding_is_rejected(self):
        import torch
        from opennpu.frontend.torch import import_torch_module

        with self.assertRaisesRegex(Diagnostic, 'static table and token IDs'):
            import_torch_module(torch.nn.Embedding(17, 16).eval(), (torch.tensor([1, 4]),))

    def test_normalized_projection_preserves_native_precision(self):
        import torch
        from opennpu.frontend.canonical import canonicalize_to_graph_ir, evaluate_exact_reference
        from opennpu.frontend.torch import import_torch_module

        torch.manual_seed(23)
        x = torch.randn(8, 32)
        model = torch.nn.Sequential(torch.nn.Linear(32, 32, bias=False), per_head_norm()).eval()
        graph, inputs = import_torch_module(model, (x,))
        result = canonicalize_to_graph_ir(graph, inputs, device_keep_matmul_fp32_out=True)
        projection = next(s for s in result.ref_trace if s['op'] == 'matmul')
        self.assertTrue(any(s['op'] == 'cast_bf16' and s['src'] == projection['out']
                            for s in result.ref_trace))
        np.testing.assert_array_equal(evaluate_exact_reference(result, int8=True),
                                      evaluate_exact_reference(result))

    def test_native_partial_panels(self):
        import torch

        # Cover M, N and reduction tails separately. An all-BF16 fallback
        # would pass the numerical checks but fail the instruction counts.
        for factory, shape, quant, engine, minimum in (
                (projection, (17, 96), 'w4g32', 'w4', .99),
                (short_projection, (7, 24), 'w4g32', 'w4', .99),
                (padded_filter, (1, 16, 4, 6), 'int8', 'int8', .999)):
            with self.subTest(model=factory.__name__), tempfile.TemporaryDirectory() as tmp:
                torch.compiler.reset()
                work = Path(tmp)
                bundle = work / 'bundle'
                x = np.random.default_rng(17).standard_normal(shape, dtype=np.float32)
                with torch.no_grad():
                    target = factory()(torch.from_numpy(x)).numpy()
                np.save(work / 'x.npy', x)
                doc = compile_model(torch=f'{__file__}:{factory.__name__}', torch_route='direct',
                                    input_shape=shape, inputs=work / 'x.npy', quant=quant, out=bundle)
                self.assertTrue(verify_bundle(bundle, strict=True)['verified'])
                stage, = doc['stages']
                schedule = json.loads((bundle / stage).with_name('schedule.json').read_text())
                stats = schedule['matrix']['real_w8a8_int8']
                self.assertGreater(stats[f'final_{engine}_op2_count'], 0)
                self.assertEqual(stats['final_bf16_op2_count'], 0)
                if os.environ.get('OPENNPU_SIM'):
                    obs = {}
                    report = capture({'test': bundle}, os.environ['OPENNPU_SIM'], obs, policy=Reference('cosine'))
                    self.assertTrue(report['passed'])
                    actual = obs['test'][0]
                    self.assertEqual(actual.shape, target.shape)
                    self.assertGreater(Reference('cosine').compare(actual, target, exact=False)['cosine'], minimum)

    def test_groupnorm_broadcast_wrap(self):
        for height, width in ((4, 6), (5, 7)):
            self.compare(spatial_groups, (1, 16, height, width))

    def test_broadcast_and_layouts(self):
        for factory, shape in ((column_product, (17, 1)), (audio, (1, 8, 17)),
                               (kv_repeat, (1, 2, 1, 16)), (kv_repeat, (1, 2, 5, 16)),
                               (kv_expand, (1, 2, 5, 16)),
                               (global_pool, (1, 13, 5, 7)), (spatial_mean, (1, 13, 5, 7))):
            self.compare(factory, shape, ('direct', 'onnx'))

    def test_row_reversal_and_integer_power(self):
        import torch
        x = torch.linspace(-1.125, 1.125, 3*7*16).reshape(3, 7, 16)
        routes = ('direct', 'onnx', 'onnx18')
        self.compare(leading_flip, x.shape, routes, sample=x, check=np.testing.assert_array_equal)
        y = torch.linspace(-1.125, 1.125, 3*7*24).reshape(3, 7, 24)
        self.compare(feature_roll, y.shape, routes, sample=y, check=np.testing.assert_array_equal)
        self.compare(seventh_power, x.shape, routes, sample=x,
                     check=lambda a, b: np.testing.assert_allclose(a, b, rtol=1.e-6, atol=1.e-7))

    def test_static_coordinates(self):
        routes = ('direct', 'onnx', 'onnx18')
        self.compare(selected_token, (1, 17, 32), routes)
        self.compare(selected_column, (17, 32), routes)
        self.compare(unbound_projection, (1, 17, 96), routes)
        from opennpu.frontend.canonical import static_select
        for axis, index in ((2, 0), (-3, 0), (0, -18), (-1, 32)):
            with self.assertRaisesRegex(ValueError, 'out of bounds'):
                static_select('input', 'output', (17, 32), axis, index)

    def test_paired_windows_and_rows(self):
        self.compare(small_filter, (1, 8, 12, 16))
        self.compare(narrow_norm, (16, 32))
        self.compare(narrow_norm, (17, 32))

    def test_depthwise_row_boundary(self):
        # Odd height and asymmetric kernel expose off-by-one halo errors.
        self.compare(spatial_filter, (1, 32, 17, 12))
        self.compare(biased_spatial_filter, (1, 32, 17, 12), ('direct', 'onnx', 'onnx18'))

    def test_grouped_audio_even_kernel(self):
        self.compare(grouped_audio, (1, 8, 23), ('direct', 'onnx', 'onnx18'))

    def test_standalone_math(self):
        import torch
        from opennpu.frontend.canonical import canonicalize_to_graph_ir, evaluate_exact_reference
        from opennpu.frontend.torch import import_torch_module

        class Unary(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, x):
                return self.fn(x)

        x = torch.linspace(0.125, 3, 80).reshape(5, 16)
        for fn in (torch.sqrt, torch.rsqrt, torch.reciprocal, torch.erf, torch.abs,
                   lambda t: t ** 2, lambda t: t ** 0.5, lambda t: t ** -0.5,
                   lambda t: t / (t + 1), lambda t: t / 2):
            model = Unary(fn)
            graph, inputs = import_torch_module(model, (x,))
            target = model(x).numpy()
            ref = evaluate_exact_reference(canonicalize_to_graph_ir(graph, inputs))
            np.testing.assert_allclose(ref.view('<f4'), target, atol=0.004)
            if os.environ.get('OPENNPU_SIM'):
                self.compare(lambda: model, (5, 16), ('onnx',), sample=x)

    def test_unsupported_parameters(self):
        import torch
        from opennpu.frontend.canonical import canonicalize_to_graph_ir, UnsupportedGraph
        from opennpu.frontend.torch import import_torch_module

        class Invalid(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, x):
                return self.fn(x)

        x = torch.ones((1, 2, 5, 16))
        for fn in (lambda t: t.pow(1.25), lambda t: t / 0.0, lambda t: t.mean((1, 2)),
                   lambda t: t.repeat_interleave(3, dim=-1), lambda t: t.max(-1).indices,
                   lambda t: t.amin(1), lambda t: t.cumsum(2)):
            with self.assertRaises((ValueError, UnsupportedGraph)):
                canonicalize_to_graph_ir(*import_torch_module(Invalid(fn), (x,)))

    def test_spatial_classifier(self):
        self.compare(classifier, (1, 1, 28, 28), ('direct', 'onnx', 'bridge'))

    def test_pool_and_pointwise(self):
        for factory in (pooled, pointwise, scaled):
            self.compare(factory, (1, 3, 6, 8), ('direct', 'onnx'))

    def test_padded_output_and_live_cuts(self):
        self.compare(spatial, (1, 3, 6, 8), ('direct', 'onnx'))
        for limit in (1, 2):
            self.compare(pointwise, (1, 3, 6, 8), limit=limit)

    def test_order_sensitive_consumer(self):
        import torch
        torch.compiler.reset()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(Diagnostic, 'logical NCHW'):
            compile_model(torch=f'{__file__}:ordered', input_shape='1,3,6,8', torch_route='direct',
                          partition='single', out=Path(tmp) / 'bundle')

    def test_hard_activations(self):
        self.compare(hard_swish, (4, 32))
        self.compare(hard_swish, (2, 4104))
        self.compare(hard_sigmoid, (4, 64), ('direct', 'onnx'))
        self.compare(hard_mlp, (4, 64), scale=0.25)
        self.compare(squeeze_excite, (1, 32, 4, 4), ('direct', 'onnx'))

    def test_activation_boundaries(self):
        import torch
        both = ('direct', 'onnx')
        self.compare(narrow_activation, (3, 12), both)
        # A nonzero intercept in a 64-entry table corrupts zero lanes.
        sample = torch.zeros(1, 64)
        sample[0, 0] = 1
        self.compare(mish, sample.shape, both, sample=sample)
        # Rounding tanh to BF16 first maps the outer pair onto the threshold.
        sample = torch.tensor([-.5012, -.4995, .4995, .5012] * 4).atanh()[None]
        self.compare(cutoff, sample.shape, both, sample=sample)

    def test_reductions_and_masked_attention(self):
        import torch
        both = ('direct', 'onnx')
        self.compare(causal, (1, 2, 8, 32), both)
        self.compare(log_probs, (5, 16), both, scale=100)
        sample = torch.tensor([[2., -3., 4., -3., 1., 0., -1., 7.], [2.] * 8])
        self.compare(minimum_index, sample.shape, both, sample=sample)
