"""Recreate README charts from the matched 1024² measurement JSONs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
square = ROOT / "research/stock/threeway-1024-isolated-flat"


def read(path):
    return json.loads(path.read_text())


original, mapped = (read(square / f"1024x1024_50_{name}.json")
                    for name in ("upstream", "mlx"))
assert original["pixel_sha256"] == mapped["pixel_sha256"]
assert original["actual_steps"] == mapped["actual_steps"] == 50
bf16_mem, mapped_mem = (r["sampled_physical_peak_bytes"]["combined"] / 2**30
                       for r in (original, mapped))
fp = read(ROOT / "research/fp16-1024-reference-m1max.json")
bf16_s, fp16_s = (next(t["denoise_s"] for t in fp["trials"] if t["variant"] == name)
                  for name in ("bf16_tuned", "fp16_fixed"))


def chart(dark):
    bg, fg, muted, track, base, accent = (
        ("#151d1a", "#e6f1eb", "#abbcb4", "#293932", "#71847a", "#78d9b0") if dark
        else ("#f5f8f6", "#172e25", "#53665d", "#e3eae5", "#93a79c", "#197c58"))
    def panel(y, title, reduction, labels, values, unit):
        out = [f'<text x="28" y="{y}" font-size="20" font-weight="650">{title}</text>',
               f'<text x="652" y="{y}" text-anchor="end" font-size="22" font-weight="700" fill="{accent}">−{reduction:.0f}%</text>']
        for i, (label, value) in enumerate(zip(labels, values)):
            top = y + 20 + i*41
            length = 340 * value / values[0]
            out += [f'<text x="28" y="{top+18}" font-size="16" fill="{muted}">{label}</text>',
                    f'<rect x="196" y="{top}" width="340" height="24" rx="4" fill="{track}"/>',
                    f'<rect x="196" y="{top}" width="{length:.2f}" height="24" rx="4" fill="{base if i==0 else accent}"/>',
                    f'<text x="652" y="{top+18}" font-size="17" font-weight="600" text-anchor="end">{value:.2f} {unit}</text>']
        return "\n".join(out)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 310" width="680" height="310" role="img" aria-labelledby="title desc">
<title id="title">MOSS-Image MLX performance, 1024 by 1024</title>
<desc id="desc">Separate matched BF16 memory and FP16 denoising tests on M1 Max. Lower is better. Bars start at zero.</desc>
<rect width="680" height="310" rx="12" fill="{bg}"/>
<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Arial,sans-serif" fill="{fg}">
<text x="28" y="28" font-size="14" letter-spacing="1.1" font-weight="600" fill="{muted}">M1 MAX · 1024 × 1024 · 50 STEPS</text>
{panel(60, "Sampled peak footprint · BF16", 100*(1-mapped_mem/bf16_mem), ("Original MLX", "Mapped BF16"), (bf16_mem,mapped_mem), "GiB")}
<path d="M28 165H652" stroke="{track}"/>
{panel(201, "Denoising time · separate test", 100*(1-fp16_s/bf16_s), ("Tuned BF16", "Rescaled FP16"), (bf16_s,fp16_s), "s")}
</g>
</svg>
'''


if __name__ == "__main__":
    for dark in (False, True):
        path = ASSETS / f"benchmarks-{'dark' if dark else 'light'}.svg"
        path.write_text(chart(dark))
