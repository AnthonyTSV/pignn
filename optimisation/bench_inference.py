"""Inference-only timing on the cached graph: original vs exact split, TF32, torch.compile."""
import sys, time
from pathlib import Path
sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else 'em']
_src = (Path(__file__).parent / 'bench_train_step.py').read_text().split("def bench(")[0]
exec(compile(_src, 'bench_train_step_setup', 'exec'))
m.eval()
torch.backends.cuda.matmul.allow_tf32 = True
def tbench(name, fn, n=50):
    with torch.no_grad():
        for _ in range(5): fn()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize()
    print(f'{name:34s} {(time.perf_counter() - t) / n * 1e3:7.2f} ms')
tbench('original (cached graph)', lambda: m(fd))
tbench('split-edge TF32', lambda: fast_forward(m, fd.x, fd.edge_attr, snd, rcv, g_in))
cf = torch.compile(fast_forward, dynamic=False)
tbench('split-edge TF32 + compile', lambda: cf(m, fd.x, fd.edge_attr, snd, rcv, g_in))
cfr = torch.compile(fast_forward, dynamic=False, mode='reduce-overhead')
tbench('split-edge TF32 + compile + CUDA graph', lambda: cfr(m, fd.x, fd.edge_attr, snd, rcv, g_in).clone())
