"""Prompt templates and schema definitions for 360-degree panorama inspection JSON & plain-text QA."""

from __future__ import annotations

ROOM_TYPES = (
    "balcony",
    "bathroom",
    "bedroom",
    "classroom",
    "corridor",
    "gym",
    "kitchen",
    "living_room",
    "office",
    "other",
    "pantry",
    "workshop",
)

SECTORS = ("center", "right", "back", "left")
VERTICAL_ZONES = ("upper", "mid", "lower")

PANO_JSON_SYSTEM_PROMPT = (
    "You are an expert 360-degree panoramic property inspector. "
    "You analyze single equirectangular (2:1) indoor panorama images where horizontal sectors are "
    "'center' (middle 90 deg), 'right' (+45 to +135 deg), 'left' (-135 to -45 deg), and "
    "'back' (left and right wrap-around edges beyond +/-135 deg), and vertical zones are "
    "'upper' (ceiling/top third), 'mid' (eye-level wall), and 'lower' (floor/bottom third). "
    "Respond strictly with valid JSON matching the requested schema, with no markdown fences or extra text."
)

PANO_INSPECTION_USER_PROMPT = (
    "Inspect this 360-degree equirectangular indoor panorama and output ONLY valid JSON with this exact schema:\n"
    '{"room_type": "<one of: balcony, bathroom, bedroom, classroom, corridor, gym, kitchen, living_room, office, other, pantry, workshop>", '
    '"total_items": int, '
    '"items": [{"name": "<snake_case_item>", "sector": "center|right|back|left", "vertical_zone": "upper|mid|lower"}]}'
)

PANO_QA_SYSTEM_PROMPT = (
    "You are an expert 360-degree panoramic property inspector and spatial assistant. "
    "You analyze single equirectangular (2:1) indoor panorama images where horizontal sectors are "
    "'center' (middle 90 deg), 'right' (+45 to +135 deg), 'left' (-135 to -45 deg), and "
    "'back' (wrap-around edges beyond +/-135 deg), and vertical zones are 'upper', 'mid', and 'lower'. "
    "Answer clearly and concisely in plain English (no JSON or markdown code blocks)."
)


def make_pano_qa_user_prompt(question: str) -> str:
    return question.strip()
