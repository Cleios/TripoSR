import argparse
import logging
import tempfile

import gradio as gr
import imageio
import numpy as np
import rembg
import torch
from PIL import Image

from tsr.bake_texture import bake_texture
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, to_gradio_3d_orientation


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

if torch.cuda.is_available():
    device = "cuda:0"
else:
    device = "cpu"


def load_model():
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)
    return model


model = load_model()
rembg_session = rembg.new_session()


def fill_background(image: Image.Image) -> Image.Image:
    image = np.array(image).astype(np.float32) / 255.0
    image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * 0.5
    image = Image.fromarray((image * 255.0).astype(np.uint8))
    return image


def preprocess(input_image: Image.Image, do_remove_background: bool, foreground_ratio: float) -> Image.Image:
    if input_image is None:
        raise gr.Error("No image uploaded. Please select an input image to generate a 3D model.")

    if do_remove_background:
        image = input_image.convert("RGB")
        image = remove_background(image, rembg_session)
        image = resize_foreground(image, foreground_ratio)
        image = fill_background(image)
    else:
        image = input_image
        if image.mode == "RGBA":
            image = fill_background(image)
    return image


def save_mesh_files(mesh, formats=None):
    if formats is None:
        formats = ["obj", "glb"]
    output_paths = []
    for fmt in formats:
        mesh_path = tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=False)
        mesh.export(mesh_path.name)
        output_paths.append(mesh_path.name)
    return output_paths


def bake_texture_preview(mesh, scene_codes, texture_resolution):
    texture_path = tempfile.NamedTemporaryFile(suffix=".png", delete=False).name
    bake_output = bake_texture(mesh, model, scene_codes, texture_resolution)
    Image.fromarray((bake_output["colors"] * 255.0).astype(np.uint8)).transpose(Image.FLIP_TOP_BOTTOM).save(
        texture_path
    )
    return texture_path


def make_preview_video(frames, duration=0.12):
    video_path = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
    imageio.mimsave(video_path, [np.array(frame) for frame in frames], duration=duration)
    return video_path


def generate_model(
    input_image: Image.Image,
    do_remove_background: bool,
    foreground_ratio: float,
    mc_resolution: int,
    bake_texture_enabled: bool,
    texture_resolution: int,
    output_formats,
):
    processed = preprocess(input_image, do_remove_background, foreground_ratio)
    scene_codes = model(processed, device=device)
    scene_codes = scene_codes.detach().cpu()

    meshes = model.extract_mesh(scene_codes, not bake_texture_enabled, resolution=mc_resolution)
    mesh = to_gradio_3d_orientation(meshes[0])

    selected_formats = output_formats or ["obj", "glb"]
    mesh_paths = save_mesh_files(mesh, formats=selected_formats)
    obj_path = next((path for path, fmt in zip(mesh_paths, selected_formats) if fmt == "obj"), None)
    glb_path = next((path for path, fmt in zip(mesh_paths, selected_formats) if fmt == "glb"), None)
    model_preview_path = glb_path or obj_path

    texture_path = None
    texture_preview = None
    if bake_texture_enabled:
        texture_path = bake_texture_preview(mesh, scene_codes[0].to(device), texture_resolution)
        texture_preview = Image.open(texture_path)

    status = (
        f"Generated 3D model with resolution {mc_resolution}. "
        f"Texture bake={'enabled' if bake_texture_enabled else 'disabled'}. "
        f"Exports: {', '.join(selected_formats)}."
    )
    return processed, model_preview_path, obj_path, glb_path, texture_preview, texture_path, scene_codes, status


def regenerate_scan(
    processed_image: Image.Image,
    mc_resolution: int,
    bake_texture_enabled: bool,
    texture_resolution: int,
    output_formats,
):
    if processed_image is None:
        raise gr.Error("No processed image available. Please upload an input image first.")
    scene_codes = model(processed_image, device=device)
    scene_codes = scene_codes.detach().cpu()

    meshes = model.extract_mesh(scene_codes, not bake_texture_enabled, resolution=mc_resolution)
    mesh = to_gradio_3d_orientation(meshes[0])

    selected_formats = output_formats or ["obj", "glb"]
    mesh_paths = save_mesh_files(mesh, formats=selected_formats)
    obj_path = next((path for path, fmt in zip(mesh_paths, selected_formats) if fmt == "obj"), None)
    glb_path = next((path for path, fmt in zip(mesh_paths, selected_formats) if fmt == "glb"), None)
    model_preview_path = glb_path or obj_path

    texture_path = None
    texture_preview = None
    if bake_texture_enabled:
        texture_path = bake_texture_preview(mesh, scene_codes[0].to(device), texture_resolution)
        texture_preview = Image.open(texture_path)

    status = (
        f"Retry scan completed. Generated 3D model with resolution {mc_resolution}. "
        f"Texture bake={'enabled' if bake_texture_enabled else 'disabled'}. "
        f"Exports: {', '.join(selected_formats)}."
    )
    return model_preview_path, obj_path, glb_path, texture_preview, texture_path, scene_codes, status


def render_preview(scene_codes, n_views: int, preview_resolution: int):
    if scene_codes is None:
        raise gr.Error("No scene available. Generate a 3D model first before rendering preview views.")

    scene_codes = scene_codes.to(device)
    render_images = model.render(
        scene_codes,
        n_views=n_views,
        height=preview_resolution,
        width=preview_resolution,
        return_type="pil",
    )
    preview_frames = render_images[0]
    preview_video = make_preview_video(preview_frames)
    status = f"Rendered {len(preview_frames)} preview views at {preview_resolution}px."
    return preview_frames, preview_video, status


def format_notice():
    return (
        "Use this professional TripoSR hub to convert a 2D image into a full 3D model, "
        "inspect the output, bake textures, and preview design scans before export."
    )


with gr.Blocks(title="TripoSR Professional Hub") as interface:
    gr.Markdown(
        """
# TripoSR Professional Hub

Convert a photo or design sketch into a 3D asset with integrated preview, retry scan, and texture baking.

This interface is organized as a modern creative hub for 3D workflows, with a strong focus on clean design, reconstruction quality, and export readiness.
"""
    )

    with gr.Row():
        with gr.Column(scale=2):
            input_image = gr.Image(
                label="Input Image",
                image_mode="RGBA",
                source="upload",
                type="pil",
                tool="editor",
                interactive=True,
            )
            processed_image = gr.Image(label="Processed Design", interactive=False)

            with gr.Box():
                gr.Markdown("### Reconstruction Settings")
                do_remove_background = gr.Checkbox(
                    label="Auto Remove Background",
                    value=True,
                    info="Use the background remover to isolate the subject for cleaner 3D inference.",
                )
                foreground_ratio = gr.Slider(
                    label="Foreground Crop Ratio",
                    minimum=0.5,
                    maximum=1.0,
                    value=0.85,
                    step=0.05,
                    info="How much of the image should be treated as foreground during preprocessing.",
                )
                mc_resolution = gr.Slider(
                    label="3D Mesh Resolution",
                    minimum=64,
                    maximum=320,
                    value=256,
                    step=32,
                )

            with gr.Box():
                gr.Markdown("### Texture & Export")
                bake_texture_enabled = gr.Checkbox(
                    label="Bake Texture Atlas",
                    value=False,
                    info="Enable texture baking for a more production-ready mesh with UV texture output.",
                )
                texture_resolution = gr.Slider(
                    label="Texture Resolution",
                    minimum=256,
                    maximum=4096,
                    value=2048,
                    step=256,
                )
                output_format = gr.CheckboxGroup(
                    label="Export Formats",
                    choices=["obj", "glb"],
                    value=["obj", "glb"],
                    info="Select the 3D file formats to export after reconstruction.",
                )

            with gr.Row():
                generate_button = gr.Button("Generate 3D Asset", variant="primary")
                retry_button = gr.Button("Retry Scan", variant="secondary")

        with gr.Column(scale=1):
            output_model = gr.Model3D(label="3D Output Preview", interactive=False)
            output_obj_file = gr.File(label="Download OBJ File")
            output_glb_file = gr.File(label="Download GLB File")
            output_texture_preview = gr.Image(label="Texture Preview", interactive=False)
            output_texture_file = gr.File(label="Download Texture PNG")

    with gr.Accordion("Render & Review", open=True):
        with gr.Row():
            n_views = gr.Slider(
                label="Preview Views",
                minimum=4,
                maximum=24,
                value=8,
                step=4,
            )
            preview_resolution = gr.Slider(
                label="Preview Size",
                minimum=128,
                maximum=512,
                value=256,
                step=64,
            )
            preview_button = gr.Button("Render Preview Frames", variant="primary")
        render_gallery = gr.Gallery(label="Rendered Views", columns=4, interactive=False)
        preview_video = gr.Video(label="Animated Preview", interactive=False)

    status_box = gr.Textbox(label="Workflow Status", interactive=False)
    hidden_scene_state = gr.State()

    generate_button.click(
        fn=generate_model,
        inputs=[
            input_image,
            do_remove_background,
            foreground_ratio,
            mc_resolution,
            bake_texture_enabled,
            texture_resolution,
            output_format,
        ],
        outputs=[
            processed_image,
            output_model,
            output_obj_file,
            output_glb_file,
            output_texture_preview,
            output_texture_file,
            hidden_scene_state,
            status_box,
        ],
    )

    retry_button.click(
        fn=regenerate_scan,
        inputs=[
            processed_image,
            mc_resolution,
            bake_texture_enabled,
            texture_resolution,
            output_format,
        ],
        outputs=[
            output_model,
            output_obj_file,
            output_glb_file,
            output_texture_preview,
            output_texture_file,
            hidden_scene_state,
            status_box,
        ],
    )

    preview_button.click(
        fn=render_preview,
        inputs=[hidden_scene_state, n_views, preview_resolution],
        outputs=[render_gallery, preview_video, status_box],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", type=str, default=None, help="Username for authentication")
    parser.add_argument("--password", type=str, default=None, help="Password for authentication")
    parser.add_argument("--port", type=int, default=7860, help="Port to run the server listener on")
    parser.add_argument(
        "--listen",
        action="store_true",
        help="launch gradio with 0.0.0.0 as server name, allowing to respond to network requests",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="use share=True for gradio and make the UI accessible through their site",
    )
    parser.add_argument(
        "--queuesize",
        type=int,
        default=1,
        help="launch gradio queue max_size",
    )
    args = parser.parse_args()
    interface.queue(max_size=args.queuesize)
    interface.launch(
        auth=(args.username, args.password) if (args.username and args.password) else None,
        share=args.share,
        server_name="0.0.0.0" if args.listen else None,
        server_port=args.port,
    )
