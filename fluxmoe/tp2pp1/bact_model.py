"""论文图 6(b) Mixtral 平均活跃批（Bact）的读数，与按 KV 容量估算 Bact 的简化调度模型。

读数：论文第 9 页按 300 dpi 渲染成 PNG（pdftoppm -f 9 -l 9 -r 300 -png），在 Mixtral 的 Bact 子图里找图框上下两条横线
（纵轴 80 与 0），取每根柱各列彩色像素的最高一行为柱顶（误差棒横帽会盖住柱顶中间几列，所以不取中位数），
按线性比例换成 Bact，一个像素约 0.42。
模型：B_cfg 条请求同时开始，prompt 固定 48 token，每条输出 4,096 token，KV 按 16 token 一块。每步先按编号顺序换回放得下的请求，
KV 仍放不下就换出编号最大的请求，再让批内每条请求生成 1 个 token；返回平均批与步数。
用法：python -m fluxmoe.tp2pp1.bact_model PAGE9_PNG
"""
import math
import sys
from statistics import median

# 300 dpi 渲染的第 9 页上，图 6(b) 右侧 Bact 子图（含图框）的裁剪框
CROP = (1820, 700, 2310, 980)
SYSTEMS = {"FluxMoE": (224, 122, 95), "FluxMoE-H": (242, 204, 143), "vLLM-O": (129, 178, 154)}
B_CFG = (32, 64, 128, 256)
OUR_KV_TOKENS = 148_544  # H40–H43 共同 GPU KV：9,284 MiB/rank，TP2 下每 token 每 rank 65,536 B


def read_figure(png):
    from PIL import Image
    image = Image.open(png).convert("RGB")
    px = image.load()
    x0, y0, x1, y1 = CROP
    frame = [y for y in range(y0, y1) if sum(sum(px[x, y]) < 150 for x in range(x0, x1)) > 250]
    top = fmean_([y for y in frame if y < (y0 + y1) / 2])
    bottom = fmean_([y for y in frame if y > (y0 + y1) / 2])
    runs, current = [], []
    for x in range(x0, x1):
        hit = next(((y, px[x, y]) for y in range(y0, y1) if max(px[x, y]) - min(px[x, y]) > 40), None)
        if hit:
            current.append(hit)
        elif current:
            runs.append(current)
            current = []
    bars = []
    for run in runs:
        if len(run) < 5:
            continue
        color = tuple(median(c[i] for _, c in run) for i in range(3))
        name = min(SYSTEMS, key=lambda k: sum((a - b) ** 2 for a, b in zip(SYSTEMS[k], color)))
        bars.append((name, (bottom - min(y for y, _ in run)) / (bottom - top) * 80))
    assert [name for name, _ in bars] == list(SYSTEMS) * len(B_CFG), bars
    return {b: {name: value for name, value in bars[i * 3:(i + 1) * 3]} for i, b in enumerate(B_CFG)}, (top, bottom)


def fmean_(values):
    return sum(values) / len(values)


def simulate(capacity_tokens, requests, prompt=48, output=4096, block=16):
    blocks = capacity_tokens // block
    need = lambda i: math.ceil((prompt + done[i] + 1) / block)
    running, waiting, done = list(range(requests)), [], [0] * requests
    steps = active = 0
    while running or waiting:
        while waiting and sum(map(need, running)) + need(waiting[0]) <= blocks:
            running.append(waiting.pop(0))
            running.sort()
        while sum(map(need, running)) > blocks:
            waiting.append(running.pop())
            waiting.sort()
        steps += 1
        active += len(running)
        for i in running:
            done[i] += 1
        running = [i for i in running if done[i] < output]
    return active / steps, steps


def fit_capacity(target, requests, lo=100_000, hi=300_000):
    """Bact 随 KV 容量单调不减：二分找到达到 target 的最小容量（token）。"""
    while hi - lo > 256:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if simulate(mid, requests)[0] < target else (lo, mid)
    return hi


def main():
    readings, (top, bottom) = read_figure(sys.argv[1])
    print(f"frame rows: 80 at {top:.1f}, 0 at {bottom:.1f}; {80 / (bottom - top):.3f} per pixel")
    for b in B_CFG:
        print(f"paper B_cfg={b}:", {k: round(v, 1) for k, v in readings[b].items()})
    fitted = fit_capacity(fmean_([readings[64]["FluxMoE"], readings[64]["FluxMoE-H"]]), 64)
    print(f"fitted capacity for paper B_cfg=64: {fitted} tokens ({fitted / OUR_KV_TOKENS - 1:+.1%} vs ours)")
    for b in B_CFG:
        ours, paper = simulate(OUR_KV_TOKENS, b), simulate(fitted, b)
        print(f"model B_cfg={b}: ours {ours[0]:.2f} ({ours[1]} steps), fitted {paper[0]:.2f} ({paper[1]} steps)")


if __name__ == "__main__":
    main()
