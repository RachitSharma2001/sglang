"""Tencent OmniEVIE preprocessing defaults shared by the image processors."""

_IMAGE_PIXEL_RANGE = {"min_pixels": 65536, "max_pixels": 4194304}


def with_omnievie_image_defaults(hf_config, image_config: dict) -> dict:
    if "OmniEVIEBackbone" not in (getattr(hf_config, "architectures", None) or ()):
        return image_config
    if "size" in image_config:
        return image_config
    return {**_IMAGE_PIXEL_RANGE, **image_config}
