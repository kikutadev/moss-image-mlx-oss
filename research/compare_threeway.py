"""Report completed three-way runs; do not compare incompatible or partial outputs."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
from PIL import Image

def main(prefix):
    runs={}
    for engine in ("upstream","mlx","native"):
        p=Path(f"{prefix}_{engine}.json")
        if not p.is_file() or not p.stat().st_size:
            print(f"{engine}: missing/incomplete run",file=sys.stderr)
            continue
        d=json.loads(p.read_text())
        if d["actual_steps"]!=d["steps"]:
            raise ValueError(f"{engine}: incomplete schedule")
        if (engine=="upstream")!=d["upstream"] or (engine=="native")!=d["native_dit"]:
            raise ValueError(f"{engine}: unexpected engine")
        png=Path(f"{prefix}_{engine}.png")
        im=np.array(Image.open(png).convert("RGB"))
        if im.shape!=(d["height"],d["width"],3) or hashlib.sha256(im.tobytes()).hexdigest()!=d["pixel_sha256"]:
            raise ValueError(f"{engine}: PNG does not match recorded result")
        runs[engine]=(d,im)
    if len(runs)!=3:
        return 1
    ref,refim=runs["upstream"]
    keys=("width","height","steps","actual_steps","seed","prompt","negative_prompt","guidance","shift","uncond_skip_layers","device","mlx","command_buffer_settings")
    print("| Engine | Generation/process wall s | Completed DiT steps s | VAE s | Sampled combined peak GiB | Pixel MAE (0–255) | PSNR dB | Latent exact |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for engine,(d,im) in runs.items():
        if any(d[k]!=ref[k] for k in keys):
            raise ValueError(f"{engine}: incompatible benchmark settings")
        diff=im.astype(np.float64)-refim.astype(np.float64)
        mae=np.mean(np.abs(diff))
        mse=np.mean(diff*diff)
        psnr="∞" if mse==0 else f"{10*math.log10(255**2/mse):.3f}"
        exact=d["latent_sha256"]==ref["latent_sha256"]
        name=engine+("+Steel-source" if d.get("native_steel_source") else "+Steel" if d.get("native_steel") else "")+ (f" ({d['retry_count']} retries)" if d.get("retry_count") else "")
        print(f"| {name} | {d.get('total_process_wall_s',d['total_s']):.2f} | {d.get('completed_step_s',d['denoise_s']):.2f} | {d['decode_s']:.2f} | {d['sampled_physical_peak_bytes']['combined']/2**30:.3f} | {mae:.6f} | {psnr} | {exact} |")
    print("For checkpoint runs, total process wall includes failed attempts, launch and image write; completed DiT time excludes failed partial steps. Do not rank speed from interrupted runs. Pixel parity is relative to upstream, not a perceptual-quality rating; visually inspect actual 50-step images.")
    return 0

if __name__=="__main__":
    raise SystemExit(main(sys.argv[1]))
