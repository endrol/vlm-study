"""Prompt templates and schemas for pano-spatial-v2 (360° existence/inventory JSON,
[0..1000] bbox & yaw grounding, and plain-English relative spatial QA).
"""

from __future__ import annotations

# Verified 1-indexed 20-class Matterport3D semantic palette from 360BEV / OPS
# (pixel value 0 = void/unlabeled, 1..20 = classes below).
MP3D_20_CLASSES = (
    "wall",       # 1
    "floor",      # 2
    "chair",      # 3
    "door",       # 4
    "table",      # 5
    "picture",    # 6
    "furniture",  # 7
    "objects",    # 8
    "window",     # 9
    "sofa",       # 10
    "bed",        # 11
    "sink",       # 12
    "stairs",     # 13
    "ceiling",    # 14
    "toilet",     # 15
    "mirror",     # 16
    "shower",     # 17
    "bathtub",    # 18
    "counter",    # 19
    "shelving",   # 20
)

MP3D_SURFACE_CLASSES = {"wall", "floor", "ceiling"}
MP3D_SKIP_CLASSES = {"objects", "furniture"}  # overly generic catch-alls when finer fixtures exist

PANO_V2_JSON_SYSTEM_PROMPT = (
    "You are an expert 360-degree panoramic spatial inspector. "
    "You analyze single equirectangular (2:1) indoor panoramas using these exact conventions:\n"
    "- Horizontal yaw_deg in [0, 359]: 0 is image center, 90 is right (+90 deg), 180 is back (left/right seam edges), 270 is left (-90 deg).\n"
    "- Horizontal sector: 'center' (315..359 or 0..45), 'right' (46..135), 'back' (136..225), 'left' (226..314).\n"
    "- Vertical zone: 'upper' (top 35%), 'mid' (35%..65%), 'lower' (bottom 35%).\n"
    "- Area size bucket: 'small' (<1.5% pixels), 'medium' (1.5%..6%), 'large' (>6%).\n"
    "- Normalized bbox_2d: [x1, y1, x2, y2] integers in [0, 1000] (for seam-wrapping objects, box covers the largest contiguous part).\n"
    "Respond strictly with valid JSON matching the requested schema, with no markdown fences or extra text."
)

PANO_V2_INVENTORY_USER_PROMPT = (
    "Inspect this 360-degree equirectangular indoor panorama and output ONLY valid JSON with this exact schema:\n"
    '{"room_type": "<room_type or indoor_space>", "total_items": int, '
    '"items": [{"name": "<snake_case>", "sector": "center|right|back|left", "yaw_deg": int, '
    '"vertical_zone": "upper|mid|lower", "size": "small|medium|large", "bbox_2d": [x1, y1, x2, y2]}]}'
)


def make_grounding_user_prompt(item_words: str) -> str:
    return (
        f"Check whether a {item_words} is visible in this 360-degree equirectangular panorama and localize it. "
        "Output ONLY valid JSON with this exact schema:\n"
        '{"item": "<snake_case>", "present": bool, "sector": "center|right|back|left|null", '
        '"yaw_deg": int|null, "vertical_zone": "upper|mid|lower|null", '
        '"size": "small|medium|large|null", "bbox_2d": [x1, y1, x2, y2]|null}'
    )


PANO_V2_QA_SYSTEM_PROMPT = (
    "You are an expert 360-degree panoramic property inspector and spatial reasoning assistant. "
    "You understand 360-degree equirectangular wrap-around geometry: horizontal sectors are 'center', 'right', 'back' "
    "(the wrap-around left/right edges), and 'left'; vertical zones are 'upper', 'mid', and 'lower'. "
    "Answer clearly and concisely in plain English (no JSON or markdown code blocks)."
)
