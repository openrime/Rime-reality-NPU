"""Numerical comparisons for custom bundles. Always retain the raw byte verdict."""
from dataclasses import dataclass
import math


def reference_options(parser):
    parser.add_argument('--ref-mode', choices=('exact', 'cosine'),
                        help='custom model with embedded inputs only (default: exact bytes)')
    parser.add_argument('--min-cosine', type=float, help='cosine floor in [0,1] (default: 0.999)')
    parser.add_argument('--max-abs-diff', type=float, help='optional absolute-error cap for cosine mode')


@dataclass(frozen=True)
class Reference:
    mode: str = 'exact'
    min_cosine: float | None = None
    max_abs_diff: float | None = None

    @classmethod
    def from_args(cls, args):
        return cls(args.ref_mode or 'exact', args.min_cosine, args.max_abs_diff)

    def __post_init__(self):
        if self.mode not in ('exact', 'cosine'):
            raise ValueError('unknown numerical mode')
        if self.mode == 'exact':
            if self.min_cosine is not None or self.max_abs_diff is not None:
                raise ValueError('error thresholds require --ref-mode cosine')
            return
        if self.min_cosine is None:
            object.__setattr__(self, 'min_cosine', 0.999)
        if not 0 <= self.min_cosine <= 1:
            raise ValueError('--min-cosine must be finite and in [0, 1]')
        cap = self.max_abs_diff
        if cap is not None and (not math.isfinite(cap) or cap < 0):
            raise ValueError('--max-abs-diff must be finite and nonnegative')

    def compare(self, actual, expected, *, exact):
        """Measure logical values in float64. exact covers the entire physical output."""
        import numpy as np
        a = np.asarray(actual, dtype=np.float64)
        b = np.asarray(expected, dtype=np.float64)
        if a.shape != b.shape or not a.size:
            raise ValueError('incompatible or empty output')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('non-finite output or reference')
        a, b = a.ravel(), b.ravel()
        # Avoid BLAS worker pools. Inputs come from decoded FP32/BF16 tensors.
        dot = float(np.sum(a*b))
        norm = math.sqrt(float(np.sum(a*a)) * float(np.sum(b*b)))
        cosine = max(-1.0, min(1.0, dot/norm)) if norm else None
        diff = a - b
        delta = float(np.max(np.abs(diff)))
        peak = float(np.max(np.abs(b)))
        rmse = math.sqrt(float(np.mean(diff * diff)))
        psnr = 20 * math.log10(peak / rmse) if peak and rmse else ('inf' if not rmse else None)
        passed = exact
        if self.mode == 'cosine':
            # No angle exists at the origin. Only identical bytes pass in this case.
            passed = exact if cosine is None else cosine >= self.min_cosine
            if self.max_abs_diff is not None:
                passed = passed and delta <= self.max_abs_diff
        return dict(ref_mode=self.mode, exact=exact, cosine=cosine, psnr_db=psnr, max_abs_diff=delta,
                    min_cosine=self.min_cosine, max_abs_limit=self.max_abs_diff,
                    mismatches=int(np.count_nonzero(a != b)), elements=a.size, passed=passed)


class NumericalMismatch(ValueError):
    def __init__(self, stage, measurement):
        super().__init__(f'{stage} numerical mismatch')
        self.measurement = measurement
