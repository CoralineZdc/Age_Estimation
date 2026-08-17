import numpy as np
from PIL import Image

def to_uint8_image(arr: np.ndarray) -> np.ndarray:
    """Convert image array to uint8 grayscale, handling normalization and NaNs."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        img = arr
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels in (1, 3, 4):
            img = arr[:, :, :3] if channels >= 3 else arr[:, :, 0]
        else:
            raise ValueError(f"Unsupported number of channels: {channels}")
    else:
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    
    img = np.nan_to_num(img, nan=0.0, posinf=255.0, neginf=0.0)

    if img.dtype != np.uint8:
        maxv = float(np.nanmax(img)) if img.size else 0.0
        if maxv <= 1.0:
            img = (img * 255.0).astype(np.uint8) # Scale 0-1 to 0-255
        elif maxv > 255.0:
            img = np.clip(img, 0, 255).astype(np.uint8) # Clip and scale if values are unexpectedly high but not uint8
        else:
            img = img.astype(np.uint8)
    return img


def image_to_gray_pixels(image_array: np.ndarray, size: int = 224) -> str:
    """
    Convert image to grayscale and return as space-separated pixel string.
    Uses LANCZOS for better quality resizing on facial features.
    """
    try:
        img_u8 = to_uint8_image(image_array)
        pil_img = Image.fromarray(img_u8, mode='L').resize((size, size), Image.LANCZOS)
        return " ".join(map(str, np.array(pil_img, dtype=np.uint8).flatten()))
    except Exception as e:
        raise RuntimeError(f"Image processing failed: {str(e)}")
