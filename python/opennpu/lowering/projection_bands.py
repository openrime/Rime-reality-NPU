"""Recognize single-projection bands in a typed Graph IR row region."""

from dataclasses import dataclass

from opennpu.scheduler.engine_graph import CAPACITY
from opennpu.lowering.dense_band import RowNormalization, band_layout, lower_dense_band
from opennpu.ir.graph_ir import (
    ACTIVATION_PROFILE, ADD_PROFILE, CAST_PROFILE, LAYERNORM_PROFILE, MATMUL_PROFILE, MUL_PROFILE, Program,
)
from opennpu.ir.storage import DDRValue


@dataclass
class ProjectionBand:
    end: int
    bias: str | None = None
    scale: str | None = None
    residual: str | None = None
    gelu: bool = False
    bf16: bool = False
    normalization: tuple[str, str, str, int, tuple[str, str] | None] | None = None
    projection: int = 0
    prior_weight_waves: int = 1


def _normalization_input(ops, start, end, uses):
    norm = ops[start]
    if norm.kind != 'layernorm' or norm.profile != LAYERNORM_PROFILE or len(norm.inputs) != 3:
        return None
    cast_at = start+1
    modulation = None
    if cast_at+2 < end:
        mul, add = ops[cast_at:cast_at+2]
        if (mul.kind == 'mul' and add.kind == 'add' and mul.profile == MUL_PROFILE
                and add.profile == ADD_PROFILE and len(mul.inputs) == len(add.inputs) == 2
                and mul.inputs[0] == norm.output.name and add.inputs[0] == mul.output.name
                and mul.output.dtype == add.output.dtype == 'fp32'
                and uses[mul.output.name] == uses[add.output.name] == 1):
            modulation = mul.inputs[1], add.inputs[1]
            cast_at += 2
    if cast_at+1 >= end:
        return None
    cast, project = ops[cast_at:cast_at+2]
    if (uses[norm.output.name] != 1 or cast.kind != 'cast' or cast.profile != CAST_PROFILE
            or cast.inputs != (ops[cast_at-1].output.name,) or cast.output.dtype != 'bf16'
            or uses[cast.output.name] != 1 or project.kind != 'matmul'
            or len(project.inputs) != 2 or project.inputs[0] != cast.output.name):
        return None
    source, gamma, beta = norm.inputs
    return cast_at+1, (source,gamma,beta,norm.epsilon_bits,modulation)


def match(ops, start, end, values, uses, *, tile_rows, share_weight_panels, target):
    normalization = _normalization_input(ops,start,end,uses)
    projection, norm = normalization if normalization else (start,None)
    project = ops[projection]
    if (project.kind != 'matmul' or project.profile != MATMUL_PROFILE
            or len(project.inputs) != 2 or len(project.output.shape) != 2):
        return None
    rows, width = project.output.shape
    source, weight = (values[name] for name in project.inputs)
    if (len(source.shape) != 2 or len(weight.shape) != 2
            or source.dtype != 'bf16' or weight.dtype != 'bf16' or project.output.dtype != 'fp32'
            or source.shape[0] != rows or weight.shape[0] != width
            or rows % 8 or source.shape[1] != weight.shape[1]):
        return None
    depth = source.shape[1]
    if not (0 < depth <= target.max_k and depth % 32 == 0 and width % 16 == 0):
        return None
    panel = CAPACITY['W0']//(32*depth)*16
    if width % 32 == 0 and panel >= 32 and panel % 32 == 16:
        panel -= 16
    if panel >= width:
        return None

    if norm is not None and norm[-1] is not None:
        if any(values[name].shape != (1,depth) or values[name].dtype != 'fp32' for name in norm[-1]):
            return None
    plan = ProjectionBand(projection+1, normalization=norm, projection=projection)
    while plan.end < end:
        prev = ops[plan.end-1].output.name
        op = ops[plan.end]
        if not op.inputs or op.inputs[0] != prev or uses[prev] != 1 or op.output.shape != (rows,width):
            break
        if op.kind == 'cast' and len(op.inputs) == 1 and op.profile == CAST_PROFILE and op.output.dtype == 'bf16':
            plan.bf16 = True
            plan.end += 1
            break
        if op.output.dtype != 'fp32':
            break
        if op.kind == 'gelu_tanh' and len(op.inputs) == 1 and op.profile == ACTIVATION_PROFILE and not (
                plan.gelu or plan.scale or plan.residual):
            plan.gelu = True
        elif len(op.inputs) == 2:
            other = values[op.inputs[1]]
            if other.dtype != 'fp32':
                break
            if (op.kind == 'add' and op.profile == ADD_PROFILE and other.shape == (1,width)
                    and not (plan.bias or plan.gelu or plan.scale or plan.residual)):
                plan.bias = other.name
            elif (op.kind == 'mul' and op.profile == MUL_PROFILE and other.shape == (1,width)
                  and not (plan.scale or plan.residual)):
                plan.scale = other.name
            elif (op.kind == 'add' and op.profile == ADD_PROFILE and other.shape == (rows,width)
                  and not plan.residual):
                plan.residual = other.name
            else:
                break
        else:
            break
        plan.end += 1

    layout = band_layout(depth,panel,residual=bool(plan.residual),bias=bool(plan.bias),scale=bool(plan.scale),gelu=bool(plan.gelu))
    if layout is None:
        return None
    band, *_ = layout
    batches = (rows+2*band-1)//(2*band)
    prior_wave_rows = (2 if share_weight_panels else 1)*tile_rows
    prior_batches = (rows+prior_wave_rows-1)//prior_wave_rows
    weight_bytes, activation_bytes = 2*width*depth, 2*rows*depth
    # Include the potential Graph IR boundary store and input reload.
    # The raw-byte screen ranks geometries. The RTL replay measures cycles.
    if 100*(batches*weight_bytes+2*activation_bytes) >= 98*prior_batches*weight_bytes:
        return None
    plan.prior_weight_waves = prior_batches
    return plan


def lower(storage, ops, pattern, values, live, *, target, dpb1_enabled, read_beats_per_cycle=1):
    project = next(op for op in ops if op.kind == 'matmul')
    source, weight = project.inputs
    rows, width = project.output.shape
    _, depth = values[weight].shape
    initial_size = len(storage.image)
    weights = live[weight]
    if not isinstance(weights,(bytes,bytearray,memoryview)) or len(weights)!=2*width*depth:
        return None

    def materialize(name):
        value = live[name]
        if isinstance(value, DDRValue):
            return storage.require(value,values[name].shape[0],values[name].row_bytes)
        tensor = values[name]
        if not isinstance(value,(bytes,bytearray,memoryview)) or len(value)!=tensor.shape[0]*tensor.row_bytes:
            return None
        return DDRValue(storage,storage.place(value),tensor.shape[0],tensor.row_bytes,tensor.row_bytes)

    normalization = None
    if pattern.normalization:
        source,gamma,beta,epsilon,modulation = pattern.normalization
        gamma, beta = materialize(gamma), materialize(beta)
        factors = tuple(materialize(name) for name in modulation) if modulation else None
        if gamma is None or beta is None or (factors and None in factors):
            del storage.image[initial_size:]
            return None
        normalization = RowNormalization(gamma,beta,epsilon,factors)
    x = materialize(source)
    tail = {key:materialize(name) for key,name in
            (('bias',pattern.bias),('scale',pattern.scale),('residual',pattern.residual)) if name}
    if x is None or any(value is None for value in tail.values()):
        del storage.image[initial_size:]
        return None
    out = ops[-1].output
    result = storage.allocate(rows,out.row_bytes)
    pages = tuple(lower_dense_band(storage,target,x,result,k=depth,n=width,weights=weights,
                                   gelu=pattern.gelu,bf16=pattern.bf16,dpb1=dpb1_enabled,
                                   normalization=normalization,balance_bands=True,
                                   read_beats_per_cycle=read_beats_per_cycle,
                                   prior_weight_waves=pattern.prior_weight_waves,**tail) or ())
    if not pages:
        del storage.image[initial_size:]
        return None
    loads = [cmd.payload for page in pages for cmd in page
             if cmd.payload[0]==4 and cmd.writes[0].space.startswith('W')]
    wire = sum(w[5] if w[1]&4 else w[4] for w in loads)
    routes = {}
    for w in loads:
        mode = 'dpb1' if w[1]&4 else 'hp0' if w[1]&8 else 'grouped_raw'
        routes[mode] = routes.get(mode,0)+1
    panel = CAPACITY['W0']//(32*depth)*16
    if width % 32 == 0 and panel >= 32 and panel % 32 == 16:
        panel -= 16
    band,tile,*_,scratch = band_layout(depth,panel,residual=bool(pattern.residual),
                                       bias=bool(pattern.bias),scale=bool(pattern.scale),
                                       gelu=bool(pattern.gelu))
    peak_x = scratch[-1]+tile*panel*4
    return Program(storage.image,pages,result.address,rows*out.row_bytes,band,peak_x,0,wire,
                   'streamed',routes,0,result)
