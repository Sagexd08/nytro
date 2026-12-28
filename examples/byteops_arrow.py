"""Optional Pillow 13 + PyArrow 27 input. Neither library is required by Nytro."""
import pyarrow as pa
from PIL import Image
from nytro.stdlib.byteops import rgba_key_into


def key_image(image, key, tolerance, *, alpha_cutoff=8):
    """Copy and key one RGBA8 image, preserving the source. Does not copy metadata."""
    if image.mode != "RGBA" or not 0 < image.width*image.height <= 100_000_000:
        raise ValueError("expected a nonempty RGBA image within the pixel limit")
    image.load()
    owner = pa.array(image)
    if (owner.offset or owner.null_count or len(owner) != image.width*image.height
            or not pa.types.is_fixed_size_list(owner.type)
            or owner.type.list_size != 4 or owner.type.value_type != pa.uint8()):
        raise ValueError("unsupported RGBA export")
    values = owner.values
    source = values.buffers()[1]
    size = 4*len(owner)
    if (source is None or source.is_mutable or values.offset or values.null_count
            or len(values) != size or source.size != size):
        raise ValueError("expected a contiguous read-only RGBA buffer")
    view = memoryview(source).cast("B")
    dst = bytearray(size)
    counts = rgba_key_into(view, dst, key, tolerance, alpha_cutoff=alpha_cutoff)
    return Image.frombuffer("RGBA", image.size, dst, "raw", "RGBA", 0, 1), counts
