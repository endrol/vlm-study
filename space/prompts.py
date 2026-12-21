"""Shared prompt templates and schemas for Floorplan JSON & QA tasks."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an expert architectural floor plan analyst. "
    "Respond strictly with valid JSON matching the requested schema, with no markdown fences or extra text."
)

FLOORPLAN_JSON_USER_PROMPT = (
    "Analyze this architectural floor plan and output ONLY valid JSON with this exact schema:\n"
    '{"room_counts": {"<room_type>": int}, "total_rooms": int, "total_walls": int, '
    '"total_doors": int, "total_windows": int, '
    '"rooms": [{"label": str, "num_walls": int, "num_doors": int, "num_windows": int}]}'
)


def make_qa_user_prompt(question: str) -> str:
    return (
        "Answer the spatial question about this floor plan. "
        "Output ONLY valid JSON with this exact schema:\n"
        '{"answer": "<short canonical answer>", "explanation": "<one-sentence explanation>"}\n\n'
        f"Question: {question.strip()}"
    )
