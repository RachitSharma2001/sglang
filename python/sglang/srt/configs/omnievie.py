"""Tencent OmniEVIE preprocessing defaults shared by the image processors."""

# Tencent's processor and the Sentence Transformers export use this range; the
# checkpoint's processor_config.json caps images at a quarter of the maximum.
_IMAGE_PIXEL_RANGE = {"min_pixels": 65536, "max_pixels": 4194304}


def with_omnievie_image_defaults(hf_config, image_config: dict) -> dict:
    """OmniEVIE's pixel range under the user's --mm-process-config image options."""
    if "OmniEVIEBackbone" not in (getattr(hf_config, "architectures", None) or ()):
        return image_config
    if "size" in image_config:
        # The HF processor lets min_pixels/max_pixels win over size.
        return image_config
    return {**_IMAGE_PIXEL_RANGE, **image_config}
