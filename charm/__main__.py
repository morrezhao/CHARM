import argparse
import math
from pathlib import Path

import torch
from PIL import Image

from .inference import PRESETS, load_decoder, load_generator


def _parser():
    parser = argparse.ArgumentParser(description="Generate ImageNet images with CHARM-H w/ Rec.")
    parser.add_argument("--model", choices=PRESETS, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Generator safetensors file")
    parser.add_argument("--decoder", type=Path, required=True, help="MaskGIT-f16 decoder weights")
    parser.add_argument("--class-id", type=int, nargs="+", default=[207], help="ImageNet class IDs, 0-999")
    parser.add_argument("--num-per-class", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda", help="For example cuda, cuda:1, or cpu")
    parser.add_argument("--backend", choices=("auto", "sdpa", "triton"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--guidance", type=float, help="CFG strength; 0 disables CFG")
    parser.add_argument("--guidance-power", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("samples"))
    return parser


@torch.inference_mode()
def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.num_per_class < 1 or args.batch_size < 1:
        parser.error("--num-per-class and --batch-size must be positive")
    if any(not 0 <= label < 1000 for label in args.class_id):
        parser.error("ImageNet class IDs must be in [0, 999]")
    preset = PRESETS[args.model]
    guidance = args.guidance if args.guidance is not None else preset.guidance
    power = args.guidance_power if args.guidance_power is not None else preset.guidance_power
    temperature = args.temperature if args.temperature is not None else preset.temperature
    if not all(map(math.isfinite, (guidance, power, temperature))) or guidance < 0 or power <= 0 or temperature <= 0:
        parser.error("Guidance must be finite and nonnegative; guidance power and temperature must be finite and positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available; use a CUDA PyTorch install or --device cpu --backend sdpa")
    dtype = {"auto": None, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    model = load_generator(args.model, args.weights, device=device, dtype=dtype, backend=args.backend)
    decoder = load_decoder(args.decoder, device=device)
    torch.manual_seed(args.seed)
    labels = [label for label in args.class_id for _ in range(args.num_per_class)]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{args.model}: {model.backend}, {model.cls_token.dtype}, {len(labels)} images")
    for start in range(0, len(labels), args.batch_size):
        batch = labels[start:start + args.batch_size]
        token_ids = model.generate(
            torch.tensor(batch, device=device), guidance_scale=guidance,
            randomize_temperature=temperature, guidance_scale_pow=power,
        )
        pixels = decoder(token_ids).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        if pixels.shape[1:] != (preset.resolution, preset.resolution, 3):
            raise RuntimeError(f"Unexpected decoder output shape: {pixels.shape}")
        for index, (label, pixels_i) in enumerate(zip(batch, pixels), start):
            path = args.output / f"{index:04d}-class-{label:04d}.png"
            Image.fromarray(pixels_i).save(path)
            print(path)


if __name__ == "__main__":
    main()
