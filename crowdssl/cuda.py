"""Our own CUDA code, called from PyTorch with its gradients: the station's physics (station_move.cu).

Compiled when first used by the compiler that comes with PyTorch. Results are those of the PyTorch versions, which
stay in use on a processor and are what the tests compare with.
"""
import ctypes, functools, os
import torch
from crowdsim.gpu import compile_kernels, read_source
from .data import STEP

BLOCK = 256                             # threads started together


@functools.lru_cache(None)
def kernels(file, defines, *names):
    source = "".join(f"#define {k} {float(v)!r}f\n" if isinstance(v, float) else f"#define {k} {v}\n" for k, v in defines)
    return compile_kernels(source + read_source(os.path.join(os.path.dirname(os.path.abspath(__file__)), file)), file, names)


@functools.lru_cache(None)
def _launcher():
    from torch.cuda._utils import _check_cuda, _get_gpu_runtime_library
    return _get_gpu_runtime_library().cuLaunchKernel, _check_cuda


@functools.lru_cache(None)
def _struct(kinds):
    return type("Args", (ctypes.Structure,), dict(_fields_=[(f"a{i}", ctypes.c_int if k else ctypes.c_void_p) for i, k in enumerate(kinds)]))


def arguments(*values):
    """Tensors and whole numbers, in this order, as the one struct the kernels take."""
    numbers = tuple(isinstance(v, int) for v in values)
    return _struct(numbers)(*[v if k or v is None else v.data_ptr() for v, k in zip(values, numbers)])


def launches(kernels, names, seconds, args, people):
    """Start each kernel for each second, in order, on PyTorch's current stream. Tensors freed after this are safe: they are
    only reused by later work on the same stream."""
    start, check = _launcher(); t, stream, blocks = ctypes.c_int(), torch.cuda.current_stream()._as_parameter_, -(-people // BLOCK)
    pointers = (ctypes.c_void_p * 2)(ctypes.addressof(args), ctypes.addressof(t)); todo = [kernels[n].func for n in names]
    for t.value in seconds:
        for f in todo:
            check(start(f, blocks, 1, 1, BLOCK, 1, 1, 0, stream, pointers, None))


FORWARD, BACKWARD = ("want", "limit", "fill", "settle"), ("back_fill", "back_limit", "back_want", "back_settle")


class Walk(torch.autograd.Function):
    """STEP seconds of StationWorldModel.move(). plan: next, back, area, pace and fits of the station, and the defines."""
    @staticmethod
    def forward(ctx, plan, n, queue, due, ways, pace, room, through):
        *fixed, defines = plan; B, _, W = n.shape; flat = lambda v: v.contiguous()
        ways, pace, room, through, due = map(flat, (ways, pace, room, through, due))
        states = n.new_empty(2, STEP + 1, B, 2, W); states[0, 0], states[1, 0] = n, queue
        k, work = kernels("station_move.cu", defines, *FORWARD, *BACKWARD), (n.new_empty(B, 2, W, 6), n.new_empty(B, 2, W, 5), n.new_empty(B, W))
        args = arguments(*fixed, ways, pace, room, through, due, states[0], states[1], *work, *[None] * 13, B, W)
        launches(k, FORWARD, range(STEP), args, B * W)
        ctx.plan = plan; ctx.save_for_backward(states, ways, pace, room, through, due)
        return states[0, -1].clone(), states[1, -1].clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dn, dqueue):
        states, ways, pace, room, through, due = ctx.saved_tensors; *fixed, defines = ctx.plan; B, _, W = dn.shape
        new, k = states.new_empty, kernels("station_move.cu", defines, *FORWARD, *BACKWARD)
        work = new(B, 2, W, 6), new(B, 2, W, 5), new(B, W)
        d = dn.clone(memory_format=torch.contiguous_format), dqueue.clone(memory_format=torch.contiguous_format), *map(torch.zeros_like, (ways, pace, room, through))
        part = new(B, W), new(B, W), new(B, 2, W, 5), new(B, W, 5), new(B, W, 5), new(B, W, 5), new(B, 2, W)
        args = arguments(*fixed, ways, pace, room, through, due, states[0], states[1], *work, *d, *part, B, W)
        launches(k, (*FORWARD[:-1], *BACKWARD), reversed(range(STEP)), args, B * W)
        return None, d[0], d[1], None, *d[2:]


PIXELS, MOST = 128, 1024                # positions each block of threads works through in the small layers, and the most channels
LAYERS = "norm_sums", "norm_plan", "norm_apply", "norm_back_sums", "norm_back_plan", "norm_back", "gelu_apply", "gelu_back", "add_apply", "add_back"


def fits(x):
    """Can the fast layers take x? Half precision on the graphics card, channels side by side."""
    return x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 4 and x.shape[1] <= MOST and x.is_contiguous(memory_format=torch.channels_last)


def _run(name, x, *args, act=None, whole=False):
    """One small layer over the maps x. whole: a block of threads for each map, not for every PIXELS positions."""
    B, C, X, Y = x.shape; more = (X * Y,) if act is None else (X * Y, act)
    values = [ctypes.c_int(a) if isinstance(a, int) else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_void_p(None if a is None else a.data_ptr()) for a in (*args, *more)]
    start, check = _launcher(); pointers = (ctypes.c_void_p * len(values))(*map(ctypes.addressof, values))
    kernel = kernels("layers.cu", (("PIXELS", PIXELS), ("MOST", MOST)), *LAYERS)[name]
    check(start(kernel.func, B if whole else B * -(-X * Y // PIXELS), 1, 1, C, 1, 1, 0, torch.cuda.current_stream()._as_parameter_, pointers, None))


def _table(x, *more):
    B, C, X, Y = x.shape
    return torch.empty(B, -(-X * Y // PIXELS), C, *more, device=x.device)


like = lambda x: torch.empty_like(x, memory_format=torch.channels_last)
side_by_side = lambda d: d.contiguous(memory_format=torch.channels_last)


class NormLayer(torch.autograd.Function):
    """GroupNorm(1, C)(x + bias), then GELU if act is 1. bias may be None."""
    @staticmethod
    def forward(ctx, x, bias, weight, level, eps, act):
        B, C = x.shape[:2]; t, y = _table(x, 2), like(x); scale, shift = torch.empty(2, B, C, device=x.device); kept = torch.empty(B, C + 2, device=x.device, dtype=torch.float64)
        _run("norm_sums", x, x, bias, t); _run("norm_plan", x, t, bias, weight, level, scale, shift, kept, eps, whole=True); _run("norm_apply", x, x, scale, shift, y, act=act)
        ctx.act = act; ctx.save_for_backward(x, bias, weight, scale, shift, kept)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d):
        x, bias, weight, scale, shift, kept = ctx.saved_tensors; d = side_by_side(d); B, C = x.shape[:2]
        t, dx, slope, flat, grads = _table(x, 2), like(x), scale.new_empty(B), scale.new_empty(B, C), kept.new_empty(B, 3, C)
        _run("norm_back_sums", x, x, d, scale, shift, t, act=ctx.act); _run("norm_back_plan", x, t, bias, weight, kept, slope, flat, grads, whole=True)
        _run("norm_back", x, x, d, scale, shift, slope, flat, dx, act=ctx.act); dbias, dweight, dlevel = grads.sum(0).to(weight.dtype)
        return dx, None if bias is None else dbias, dweight, dlevel, None, None


class GeluLayer(torch.autograd.Function):
    """gelu(x + bias)"""
    @staticmethod
    def forward(ctx, x, bias):
        y = like(x); _run("gelu_apply", x, x, bias, y); ctx.save_for_backward(x, bias)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d):
        x, bias = ctx.saved_tensors; dx, t = like(x), _table(x); _run("gelu_back", x, x, side_by_side(d), bias, dx, t)
        return dx, t.sum((0, 1), dtype=torch.float64).to(bias.dtype)


class AddLayer(torch.autograd.Function):
    """old + x + bias"""
    @staticmethod
    def forward(ctx, old, x, bias):
        y = like(x); _run("add_apply", x, old, x, bias, y)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, d):
        d = side_by_side(d); t = _table(d); _run("add_back", d, d, t)
        return d, d, t.sum((0, 1), dtype=torch.float64).float()
