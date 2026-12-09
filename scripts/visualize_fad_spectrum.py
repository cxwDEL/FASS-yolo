import os
import glob
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

WEIGHT_PATH = "runs/detect/FASS-yolo/weights/best.pt"
DATA_YAML = "ultralytics/cfg/datasets/VisDrone.yaml"
CUSTOM_IMG_PATH = ""  # Optional: leave empty to auto-select from dataset split
IMG_SIZE = 640
OUT_DIR = "vis_fad_outputs"
DEVICE = "cuda:0"

def find_sample_image(data_yaml: str, custom_path: str = "") -> str:
    if custom_path and os.path.exists(custom_path):
        return custom_path

    data_info = check_det_dataset(data_yaml)
    split_entry = data_info.get("test") or data_info.get("val")
    if isinstance(split_entry, list):
        split_entry = split_entry[0]

    if os.path.isfile(split_entry) and split_entry.endswith(".txt"):
        with open(split_entry, "r", encoding="utf-8") as f:
            for line in f:
                p = line.strip()
                if p and os.path.exists(p):
                    return p
    elif os.path.isdir(split_entry):
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            imgs = sorted(glob.glob(os.path.join(split_entry, ext)))
            if imgs:
                return imgs[0]
    raise FileNotFoundError(f"No test image found under {split_entry}. Set CUSTOM_IMG_PATH manually.")

def compute_2d_spectrum_and_radial(feat: torch.Tensor, n_bins: int = 40):
    """
    Compute centered 2D log-magnitude spectrum, radial normalized energy, and HFER (r >= 0.5).
    feat: [1, C, H, W]
    """
    x = feat[0].detach().float().cpu()  # [C, H, W]
    # Remove per-channel spatial DC mean to focus on AC texture/edge energy
    x = x - x.mean(dim=(-2, -1), keepdim=True)

    fft2 = torch.fft.fft2(x, norm="ortho")
    fft2_shift = torch.fft.fftshift(fft2, dim=(-2, -1))
    power = (fft2_shift.real ** 2 + fft2_shift.imag ** 2).mean(dim=0).numpy()  # [H, W]
    log_mag = np.log1p(np.sqrt(power + 1e-12))

    h, w = power.shape
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    r_norm = np.sqrt(((yy - cy) / max(cy, 1.0)) ** 2 + ((xx - cx) / max(cx, 1.0)) ** 2)

    # Restrict statistics to the inscribed circle (r <= 1.0)
    valid = r_norm <= 1.0
    total_energy = float(power[valid].sum()) + 1e-12
    hfer = float(power[valid & (r_norm >= 0.5)].sum()) / total_energy * 100.0

    # Radially binned normalized energy profile
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    r_centers = 0.5 * (bins[:-1] + bins[1:])
    radial_energy = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        mask_bin = (r_norm >= bins[i]) & (r_norm < bins[i + 1])
        if np.any(mask_bin):
            radial_energy[i] = power[mask_bin].sum() / total_energy * 100.0

    return log_mag, r_centers, radial_energy, hfer

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    img_path = find_sample_image(DATA_YAML, CUSTOM_IMG_PATH)
    print(f"Using sample image: {img_path}")

    # Load and preprocess image
    img_bgr = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE) / 255.0

    # Load model
    model = YOLO(WEIGHT_PATH)
    pytorch_model = model.model.eval().float().to(DEVICE)

    # Locate all FAD modules and register forward hooks
    fad_modules = [(name, m) for name, m in pytorch_model.named_modules() if m.__class__.__name__ == "FAD"]
    if not fad_modules:
        raise RuntimeError("No FAD module found in loaded model. Check WEIGHT_PATH.")

    print(f"Detected {len(fad_modules)} FAD layer(s): {[name for name, _ in fad_modules]}")
    captured = {}
    hooks = []

    for name, fad_mod in fad_modules:
        captured[name] = {}

        def make_fad_hook(layer_name):
            def hook(module, inp, out):
                captured[layer_name]["fad_in"] = inp[0].detach().cpu()
                captured[layer_name]["fad_out"] = out.detach().cpu()
            return hook

        def make_mask_hook(layer_name):
            def hook(module, inp, out):
                captured[layer_name]["spec_mask"] = out.detach().cpu()
            return hook

        def make_spatial_hook(layer_name):
            def hook(module, inp, out):
                captured[layer_name]["spatial_out"] = out.detach().cpu()
            return hook

        hooks.append(fad_mod.register_forward_hook(make_fad_hook(name)))
        hooks.append(fad_mod.freq_ffm.proj_query.register_forward_hook(make_mask_hook(name)))
        hooks.append(fad_mod.spatial_conv.register_forward_hook(make_spatial_hook(name)))

    # Run single forward pass to capture feature maps
    with torch.inference_mode():
        _ = pytorch_model(img_tensor)

    for h in hooks:
        h.remove()

    # Plot spectra and report HFER per FAD layer
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
    })

    print("\n" + "=" * 80)
    print(f"{'FAD Layer':14s} | {'In Shape':16s} | {'In HFER':>9s} | {'SpatialConv':>11s} | {'FAD Out':>9s} | {'Gain vs Conv':>12s}")
    print("-" * 80)

    for idx, (name, _) in enumerate(fad_modules):
        data = captured[name]
        fad_in = data["fad_in"]
        fad_out = data["fad_out"]
        spatial_out = data["spatial_out"]
        spec_mask_raw = data["spec_mask"]  # [1, C/2, H, W]

        mask_2d = spec_mask_raw[0].abs().mean(dim=0).numpy()
        mask_2d_shift = np.fft.fftshift(mask_2d)
        mask_norm = (mask_2d_shift - mask_2d_shift.min()) / (mask_2d_shift.max() - mask_2d_shift.min() + 1e-12)

        _, r_in, e_in, hfer_in = compute_2d_spectrum_and_radial(fad_in)
        _, r_sp, e_sp, hfer_sp = compute_2d_spectrum_and_radial(spatial_out)
        spec_out, r_out, e_out, hfer_out = compute_2d_spectrum_and_radial(fad_out)

        gain = hfer_out - hfer_sp
        in_shape_str = f"{tuple(fad_in.shape[1:])}"
        print(f"{name:14s} | {in_shape_str:16s} | {hfer_in:8.2f}% | {hfer_sp:10.2f}% | {hfer_out:8.2f}% | {gain:+11.2f}%")

        # Plot 1x4 comparison figure
        fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8), dpi=300)

        axes[0].imshow(img_resized)
        axes[0].set_title("(a) Input VisDrone Image")
        axes[0].axis("off")

        im1 = axes[1].imshow(mask_norm, cmap="inferno")
        axes[1].set_title(f"(b) Learned 2D Mask $|M_{{spec}}(u,v)|$\n({name}, {mask_norm.shape[0]}x{mask_norm.shape[1]})")
        axes[1].set_xlabel("Frequency $u$ (shifted)")
        axes[1].set_ylabel("Frequency $v$ (shifted)")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(spec_out, cmap="viridis")
        axes[2].set_title(f"(c) FAD Output 2D Log-Spectrum\n({spec_out.shape[0]}x{spec_out.shape[1]})")
        axes[2].set_xlabel("Frequency $u$ (shifted)")
        axes[2].set_ylabel("Frequency $v$ (shifted)")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        axes[3].plot(r_in, e_in, label=f"Before Downsample (HFER={hfer_in:.1f}%)", color="#4C72B0", lw=1.8, ls="--")
        axes[3].plot(r_sp, e_sp, label=f"Strided Conv Branch (HFER={hfer_sp:.1f}%)", color="#DD8452", lw=1.8)
        axes[3].plot(r_out, e_out, label=f"FAD Output (HFER={hfer_out:.1f}%)", color="#C44E52", lw=2.2)
        axes[3].axvspan(0.5, 1.0, color="#C44E52", alpha=0.08, label="High-Freq Band ($r \\geq 0.5$)")
        axes[3].set_title("(d) Radial Frequency Energy Retention")
        axes[3].set_xlabel("Normalized Radial Frequency $r$")
        axes[3].set_ylabel("Normalized Energy (%)")
        axes[3].set_xlim(0.0, 1.0)
        axes[3].grid(True, linestyle=":", alpha=0.5)
        axes[3].legend(loc="upper right", frameon=True)

        plt.tight_layout()
        safe_name = name.replace(".", "_")
        png_path = os.path.join(OUT_DIR, f"fad_vis_{idx}_{safe_name}.png")
        pdf_path = os.path.join(OUT_DIR, f"fad_vis_{idx}_{safe_name}.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)

    print("=" * 80)
    print(f"Saved figures to: {os.path.abspath(OUT_DIR)}")

if __name__ == "__main__":
    main()
