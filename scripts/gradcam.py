"""Grad-CAM for Ultralytics YOLO classification checkpoints."""
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from ultralytics.data.augment import classify_transforms


def gradcam(model, image_path, target_class=None, size=256):
    """Return model input, heatmap, predicted index, probabilities, target index."""
    net = model.model
    # The classifier convolution is the last spatial feature map before pooling.
    layer = net.model[-1].conv
    activations = []

    def capture(module, inputs, output):
        activations.append(output)

    was_training = net.training
    net.eval()
    handle = layer.register_forward_hook(capture)
    try:
        param = next(net.parameters())
        with Image.open(image_path) as im:
            transform = classify_transforms(size=size)
            image = transform(im.convert("RGB"))
        with torch.enable_grad():
            x = image.unsqueeze(0).to(device=param.device, dtype=param.dtype)
            x.requires_grad_(True)
            output = net(x)
            logits = output[1] if isinstance(output, (tuple, list)) else output
            probabilities = logits.softmax(dim=1)[0].detach()
            predicted = int(probabilities.argmax())
            target = predicted if target_class is None else int(target_class)
            if not 0 <= target < logits.shape[1]:
                raise ValueError("Invalid target class")
            a = activations[-1]
            g, = torch.autograd.grad(logits[0, target], a)
            weights = g.mean(dim=(2, 3), keepdim=True)
            cam = (weights * a).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam[0, 0].detach().float().cpu()
            cam = (cam - cam.min()) / (cam.max() - cam.min()).clamp_min(1e-8)
        return image.permute(1, 2, 0).cpu().numpy(), cam.numpy(), predicted, probabilities.float().cpu().numpy(), target
    finally:
        handle.remove()
        net.train(was_training)
