import argparse
import imageio
import logging
import os
import time

import numpy as np
import rembg
import torch
import xatlas
from PIL import Image

from tsr.bake_texture import bake_texture
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, save_video


class Timer:
    def __init__(self):
        self.items = {}
        self.time_scale = 1000.0  # ms
        self.time_unit = "ms"

    def start(self, name: str) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.items[name] = time.time()
        logging.info(f"{name} ...")

    def end(self, name: str) -> float:
        if name not in self.items:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = self.items.pop(name)
        delta = time.time() - start_time
        t = delta * self.time_scale
        logging.info(f"{name} finished in {t:.2f}{self.time_unit}.")


def prepare_image(image_path: str, rembg_session, no_remove_bg: bool, foreground_ratio: float, output_dir: str):
    image = Image.open(image_path)
    if no_remove_bg:
        image = image.convert("RGB")
    else:
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
        image = image.convert("RGBA")
        image = image_to_rgba_background(image)

    os.makedirs(output_dir, exist_ok=True)
    input_save_path = os.path.join(output_dir, "input.png")
    image.save(input_save_path)
    return image, input_save_path


def image_to_rgba_background(image: Image.Image) -> Image.Image:
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, (128, 128, 128, 255))
    background.paste(image, mask=image.split()[3])
    return background


def save_mesh(mesh, output_dir: str, formats):
    mesh_paths = {}
    for fmt in formats:
        mesh_path = os.path.join(output_dir, f"mesh.{fmt}")
        mesh.export(mesh_path)
        mesh_paths[fmt] = mesh_path
    return mesh_paths


def save_texture(mesh, scene_code, texture_resolution: int, output_dir: str):
    out_texture_path = os.path.join(output_dir, "texture.png")
    bake_output = bake_texture(mesh, model, scene_code, texture_resolution)
    Image.fromarray((bake_output["colors"] * 255.0).astype(np.uint8)).transpose(Image.FLIP_TOP_BOTTOM).save(out_texture_path)
    return out_texture_path


def run_preview(scene_codes, output_dir: str, n_views: int, preview_resolution: int, preview_format: str):
    render_images = model.render(scene_codes, n_views=n_views, height=preview_resolution, width=preview_resolution, return_type="pil")
    out_paths = []
    for ri, render_image in enumerate(render_images[0]):
        path = os.path.join(output_dir, f"preview_{ri:03d}.png")
        render_image.save(path)
        out_paths.append(path)

    preview_output = os.path.join(output_dir, f"preview.{preview_format}")
    if preview_format == "gif":
        imageio.mimsave(preview_output, [np.array(img) for img in render_images[0]], duration=0.1)
    else:
        save_video(render_images[0], preview_output, fps=30)
    return out_paths, preview_output


timer = Timer()

logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
parser = argparse.ArgumentParser()
parser.add_argument("image", type=str, nargs="+", help="Path to input image(s).")
parser.add_argument(
    "--device",
    default="cuda:0",
    type=str,
    help="Device to use. If no CUDA-compatible device is found, fallback to cpu.",
)
parser.add_argument(
    "--pretrained-model-name-or-path",
    default="stabilityai/TripoSR",
    type=str,
    help="Pretrained model id or local directory.",
)
parser.add_argument(
    "--chunk-size",
    default=8192,
    type=int,
    help="Evaluation chunk size for surface extraction and rendering. Default 8192.",
)
parser.add_argument(
    "--mc-resolution",
    default=256,
    type=int,
    help="Marching cubes grid resolution.",
)
parser.add_argument(
    "--no-remove-bg",
    action="store_true",
    help="Skip automatic background removal.",
)
parser.add_argument(
    "--foreground-ratio",
    default=0.85,
    type=float,
    help="Foreground crop ratio when background removal is enabled.",
)
parser.add_argument(
    "--output-dir",
    default="output/",
    type=str,
    help="Output directory for results.",
)
parser.add_argument(
    "--output-formats",
    nargs="+",
    choices=["obj", "glb"],
    default=["obj", "glb"],
    help="Export mesh formats.",
)
parser.add_argument(
    "--bake-texture",
    action="store_true",
    help="Bake a texture atlas for the extracted mesh.",
)
parser.add_argument(
    "--texture-resolution",
    default=2048,
    type=int,
    help="Texture atlas resolution.",
)
parser.add_argument(
    "--preview",
    action="store_true",
    help="Render preview views for the reconstructed scene.",
)
parser.add_argument(
    "--preview-views",
    default=8,
    type=int,
    help="Number of preview views to render when --preview is set.",
)
parser.add_argument(
    "--preview-resolution",
    default=256,
    type=int,
    help="Resolution for rendered preview images.",
)
parser.add_argument(
    "--preview-format",
    default="mp4",
    choices=["mp4", "gif"],
    help="Preview export format.",
)
args = parser.parse_args()

output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)

device = args.device
if not torch.cuda.is_available():
    device = "cpu"

if device != "cpu":
    logging.info(f"Using device: {device}")
else:
    logging.info("CUDA not available, using CPU.")

logging.info("Initializing model")
model = TSR.from_pretrained(args.pretrained_model_name_or_path, config_name="config.yaml", weight_name="model.ckpt")
model.renderer.set_chunk_size(args.chunk_size)
model.to(device)
logging.info("Model initialized")

if args.no_remove_bg:
    rembg_session = None
else:
    rembg_session = rembg.new_session()

for image_path in args.image:
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    current_dir = os.path.join(output_dir, image_name)
    os.makedirs(current_dir, exist_ok=True)

    timer.start("Processing input")
    image, input_path = prepare_image(image_path, rembg_session, args.no_remove_bg, args.foreground_ratio, current_dir)
    timer.end("Processing input")

    timer.start("Running model")
    with torch.no_grad():
        scene_codes = model([image], device=device)
    timer.end("Running model")

    if args.preview:
        timer.start("Rendering preview")
        preview_files, preview_output = run_preview(scene_codes, current_dir, args.preview_views, args.preview_resolution, args.preview_format)
        logging.info(f"Preview files saved: {preview_output}")
        timer.end("Rendering preview")

    timer.start("Extracting mesh")
    meshes = model.extract_mesh(scene_codes, not args.bake_texture, resolution=args.mc_resolution)
    timer.end("Extracting mesh")

    mesh_paths = save_mesh(meshes[0], current_dir, args.output_formats)
    for fmt, path in mesh_paths.items():
        logging.info(f"Saved {fmt.upper()} model: {path}")

    if args.bake_texture:
        timer.start("Baking texture")
        texture_path = save_texture(meshes[0], scene_codes[0], args.texture_resolution, current_dir)
        logging.info(f"Saved texture: {texture_path}")
        timer.end("Baking texture")

    logging.info(f"Results written to {current_dir}")
