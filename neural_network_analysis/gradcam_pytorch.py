"""
Wrapper for pytorch-grad-cam (grad-cam) to visualize Grad-CAM on CIFAR images.

Install dependency:
    pip install grad-cam

Usage:
    from neural_network_analysis.gradcam_pytorch import show_gradcam_batch
    show_gradcam_batch(model, device, dataloader, classes)

This will pick the first batch from the dataloader and display images, heatmaps and overlays.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
except Exception as e:
    raise ImportError("Please install pytorch-grad-cam: pip install grad-cam") from e


def _find_target_layer(model):
    # heuristic: last Conv2d
    import torch.nn as nn
    for name, module in reversed(list(model.named_modules())):
        if isinstance(module, nn.Conv2d):
            return module
    return None


def show_gradcam_batch(model, device, loader, classes=None, target_layer=None, n=4):
    model.to(device)
    model.eval()

    if target_layer is None:
        target_layer = _find_target_layer(model)
        if target_layer is None:
            raise RuntimeError("Couldn't find a Conv2d target layer automatically. Pass target_layer explicitly.")

    data_iter = iter(loader)
    images, labels = next(data_iter)
    images = images[:n].to(device)
    labels = labels[:n].to(device)

    # prepare images for visualization (unnormalize)
    mean = np.array([0.5071, 0.4867, 0.4408]).reshape(3,1,1)
    std = np.array([0.2675, 0.2565, 0.2761]).reshape(3,1,1)
    imgs_np = images.detach().cpu().numpy()
    imgs_vis = []
    for i in range(imgs_np.shape[0]):
        im = imgs_np[i]
        im = (im * std) + mean
        im = np.transpose(im, (1,2,0))
        imgs_vis.append(im)

    cam = GradCAM(model=model, target_layer=target_layer, use_cuda=(device.type=='cuda'))
    targets = [ClassifierOutputTarget(int(labels[i].item())) for i in range(len(labels))]
    grayscale_cams = cam(input_tensor=images, targets=targets)

    plt.figure(figsize=(12, 3*n))
    for i in range(n):
        gcam = grayscale_cams[i]
        img_vis = imgs_vis[i]
        cam_image = show_cam_on_image(img_vis, gcam, use_rgb=True)

        ax = plt.subplot(n, 3, 3*i+1)
        plt.imshow(img_vis)
        plt.title(f"GT: {classes[labels[i].item()] if classes is not None else labels[i].item()}")
        plt.axis('off')

        ax = plt.subplot(n, 3, 3*i+2)
        plt.imshow(gcam, cmap='jet')
        plt.title('Grad-CAM')
        plt.axis('off')

        ax = plt.subplot(n, 3, 3*i+3)
        plt.imshow(cam_image)
        # compute predicted class
        with torch.no_grad():
            out = model(images[i:i+1])
            pred = int(out.argmax(dim=1).item())
        plt.title(f"Pred: {classes[pred] if classes is not None else pred}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()
