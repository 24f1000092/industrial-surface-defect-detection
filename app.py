import os

import spaces
import gradio as gr
import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image


# Configuration copied from the actual notebook


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")

RESNET_CHECKPOINT = os.path.join(WEIGHTS_DIR, "unet_resnet34_best.pt")
EFFICIENTNET_CHECKPOINT = os.path.join(
    WEIGHTS_DIR, "unet_efficientnet_b0_best.pt"
)

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800

DEFECT_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]

# Final selected configuration from notebook 
# members: resnet34_unet + efficientnet_b0_unet
THRESHOLDS = [0.5, 0.4, 0.4, 0.4]
MIN_AREAS = [50, 200, 200, 200]
PEAK_GATES = [0.7, 0.0, 0.5, 0.5]

# Grayscale ImageNet normalization from notebook
IMAGENET_GRAY_MEAN = 0.449
IMAGENET_GRAY_STD = 0.226

# ZeroGPU supports module-level model placement on "cuda".
# On a local CPU-only machine, this falls back to CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(model, checkpoint_path):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}. "
            "Upload the .pt file into the Space's weights/ folder."
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model.to(DEVICE)


# Recreate the exact SMP U-Net architectures used in notebook 
# Load models once at startup, not inside the GPU function.
resnet_model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=1,
    classes=4
)
resnet_model = load_checkpoint(resnet_model, RESNET_CHECKPOINT)

efficientnet_model = smp.Unet(
    encoder_name="efficientnet-b0",
    encoder_weights=None,
    in_channels=1,
    classes=4
)
efficientnet_model = load_checkpoint(
    efficientnet_model, EFFICIENTNET_CHECKPOINT
)


def preprocess_image(image):

    if image is None:
        raise gr.Error("Please upload an image first.")

    image = image.convert("L")
    image = image.resize(
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)
    return image_tensor.to(DEVICE)


def predict_model_with_tta(model, images):

    model_images = (images - IMAGENET_GRAY_MEAN) / IMAGENET_GRAY_STD

    with torch.inference_mode():
        original = torch.sigmoid(model(model_images).float())

        horizontal = torch.sigmoid(
            model(model_images.flip(3)).float()
        ).flip(3)

        vertical = torch.sigmoid(
            model(model_images.flip(2)).float()
        ).flip(2)

        probabilities = (original + horizontal + vertical) / 3.0

    return probabilities


def apply_postprocessing(probabilities):

    probabilities = probabilities[0].detach().float().cpu().numpy()

    masks = (
        probabilities >= np.asarray(THRESHOLDS, dtype=np.float32)[:, None, None]
    ).astype(np.uint8)

    for class_index in range(4):
        predicted_area = int(masks[class_index].sum())
        peak_probability = float(probabilities[class_index].max())

        if (
            predicted_area < max(int(MIN_AREAS[class_index]), 1)
            or peak_probability < float(PEAK_GATES[class_index])
        ):
            masks[class_index] = 0

    return probabilities, masks


# A different, clearly distinguishable colour for each defect class.
CLASS_COLORS = [
    (255, 60, 60),    # defect_a: red
    (60, 220, 80),    # defect_b: green
    (60, 130, 255),   # defect_c: blue
    (255, 210, 40),   # defect_d: yellow
]


def create_visualizations(original_image, probabilities, masks):
    gray = np.asarray(
        original_image.convert("L").resize(
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            Image.Resampling.BILINEAR
        ),
        dtype=np.uint8
    )

    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32)
    overlay = base.copy()

    for class_index, color in enumerate(CLASS_COLORS):
        mask = masks[class_index].astype(bool)
        if mask.any():
            color_array = np.asarray(color, dtype=np.float32)
            overlay[mask] = (
                0.45 * overlay[mask] + 0.55 * color_array
            )

    overlay_image = Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    )

    mask_images = []
    for class_index, defect_name in enumerate(DEFECT_NAMES):
        mask_rgb = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
        mask_rgb[masks[class_index].astype(bool)] = CLASS_COLORS[class_index]
        mask_images.append(
            (Image.fromarray(mask_rgb), defect_name)
        )

    return overlay_image, mask_images


@spaces.GPU(duration=60)
def predict(image):
    if image is None:
        raise gr.Error("Please upload an industrial surface image.")

    input_tensor = preprocess_image(image)

    # Notebook final ensemble: average probabilities from the two models.
    resnet_probabilities = predict_model_with_tta(
        resnet_model, input_tensor
    )
    efficientnet_probabilities = predict_model_with_tta(
        efficientnet_model, input_tensor
    )

    ensemble_probabilities = (
        resnet_probabilities + efficientnet_probabilities
    ) / 2.0

    probabilities, masks = apply_postprocessing(ensemble_probabilities)

    overlay_image, mask_images = create_visualizations(
        image, probabilities, masks
    )

    summaries = []
    for index, defect_name in enumerate(DEFECT_NAMES):
        area = int(masks[index].sum())
        peak = float(probabilities[index].max())
        status = "Detected" if area > 0 else "Not detected"
        summaries.append(
            f"{defect_name}: {status} | predicted pixels: {area} "
            f"| peak probability: {peak:.3f}"
        )

    summary_text = "\n".join(summaries)
    return overlay_image, mask_images, summary_text


# Gradio user interface


with gr.Blocks(title="Industrial Surface Defect Detection") as demo:
    gr.Markdown(
        """
        # Industrial Surface Defect Detection
        Upload a grayscale or colour industrial surface image. The app
        predicts four defect classes using the ResNet34 U-Net +
        EfficientNet-B0 U-Net ensemble from the project notebook.

        **Input processing:** image converted to grayscale and resized
        to 128 × 800 pixels, matching the notebook.
        """
    )

    with gr.Row():
        input_image = gr.Image(
            label="Upload industrial surface image",
            type="pil"
        )
        output_overlay = gr.Image(
            label="Predicted defect overlay",
            type="pil"
        )

    predict_button = gr.Button("Detect defects", variant="primary")

    output_masks = gr.Gallery(
        label="Individual defect masks",
        columns=2,
        height="auto",
        object_fit="contain"
    )

    output_summary = gr.Textbox(
        label="Prediction summary",
        lines=5
    )

    predict_button.click(
        fn=predict,
        inputs=input_image,
        outputs=[output_overlay, output_masks, output_summary]
    )

    gr.Markdown(
        """
        ---
        **Note:** This is a demonstration of the trained segmentation
        models. Predictions can vary on images that differ from the
        training image domain.
        """
    )


if __name__ == "__main__":
    demo.launch()
