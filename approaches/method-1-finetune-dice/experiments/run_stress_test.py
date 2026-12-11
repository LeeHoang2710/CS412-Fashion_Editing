import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import clip
import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline

from models import create_model
from pipeline import load_image
from utils.options import dict_to_nonedict, parse


def slug(value):
    return ''.join(ch.lower() if ch.isalnum() else '_' for ch in value).strip('_')


def resolve_path(path):
    """Expand a manifest path without depending on a developer's home folder."""
    return str(Path(path).expanduser())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--opt', default='./configs/region_gen.yml')
    parser.add_argument('--erlm_model_path', required=True)
    parser.add_argument('--texfit_model_path', required=True)
    parser.add_argument('--num_inference_steps', type=int, default=20)
    parser.add_argument('--start_index', type=int, default=0)
    parser.add_argument('--max_cases', type=int, default=0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    records = records[args.start_index:]
    if args.max_cases:
        records = records[:args.max_cases]

    opt = parse(args.opt, is_train=True)
    opt['pretrained_model_path'] = args.erlm_model_path
    model = create_model(dict_to_nonedict(opt))
    model.load_network()
    model.encoder.eval()
    model.decoder.eval()

    device = model.device
    dtype = torch.float16 if device.type in ('cuda', 'mps') else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.texfit_model_path,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    results_path = output_dir / 'results.jsonl'
    with results_path.open('w') as results_file:
        for index, record in enumerate(records):
            started = time.perf_counter()
            image_path = resolve_path(record['image_path'])
            gt_mask_path = resolve_path(record['gt_mask_path']) if record.get('gt_mask_path') else None
            text = record['text_prompt']

            img_array = load_image(image_path)
            img_tensor = torch.from_numpy(img_array).unsqueeze(dim=0).to(device)
            text_inputs = clip.tokenize(text).to(device)

            with torch.no_grad():
                text_embedding = model.clip.encode_text(text_inputs)
                text_enc = model.encoder(img_tensor, text_embedding)
                seg_logits = model.decoder(text_enc)
            seg_pred = seg_logits.argmax(dim=1).cpu().numpy()[0]
            seg_img = Image.fromarray(np.uint8(seg_pred * 255))

            original = Image.open(image_path).convert('RGB').resize((256, 512))
            generator = torch.Generator(device=device.type).manual_seed(2023)
            with torch.no_grad():
                generated = pipe(
                    height=512,
                    width=256,
                    prompt=[text],
                    image=original,
                    mask_image=seg_img,
                    num_inference_steps=args.num_inference_steps,
                    generator=generator,
                ).images[0]
            final_image = Image.composite(generated, original, seg_img)

            case_id = f"{index + 1:03d}_{record.get('split', 'case')}_{slug(text)}"
            image_name = f'{case_id}.png'
            mask_name = f'{case_id}_mask.png'
            final_image.save(output_dir / image_name)
            seg_img.save(output_dir / mask_name)

            result = dict(record)
            result.update({
                'case_id': case_id,
                'output_image': str(output_dir / image_name),
                'predicted_mask': str(output_dir / mask_name),
                'device': str(device),
                'steps': args.num_inference_steps,
                'seed': 2023,
                'runtime_seconds': round(time.perf_counter() - started, 3),
            })
            if gt_mask_path:
                gt_mask = np.asarray(Image.open(gt_mask_path).convert('L').resize((256, 512), Image.NEAREST)) > 0
                pred_mask = seg_pred > 0
                intersection = np.logical_and(gt_mask, pred_mask).sum()
                union = np.logical_or(gt_mask, pred_mask).sum()
                result.update({
                    'mask_iou': round(float(intersection / union) if union else 1.0, 5),
                    'mask_precision': round(float(intersection / pred_mask.sum()) if pred_mask.sum() else 0.0, 5),
                    'mask_recall': round(float(intersection / gt_mask.sum()) if gt_mask.sum() else 0.0, 5),
                })
            results_file.write(json.dumps(result) + '\n')
            results_file.flush()
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
