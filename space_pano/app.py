"""Gradio Arena for comparing fine-tuned Qwen3-VL-8B (360° Panorama) vs OpenAI GPT vs Google Gemini
on Room/Property Inspection JSON and Plain-Text 360° Panorama QA.

Exposes three independent endpoints (`predict_qwen`, `predict_gpt`, `predict_gemini`)
plus a side-by-side runner, 10 held-out validation panoramas with live scoring, and custom upload.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from metrics import parse_json_response
from pano_metrics import REQUIRED_PANO_KEYS, content_token_f1, multiset_f1_list, norm_label
from pano_prompts import (
    PANO_INSPECTION_USER_PROMPT,
    PANO_JSON_SYSTEM_PROMPT,
    PANO_QA_SYSTEM_PROMPT,
    make_pano_qa_user_prompt,
)

try:
    import spaces  # type: ignore

    gpu_decorator = spaces.GPU(duration=90)
except Exception:
    def gpu_decorator(fn):
        return fn

APP_DIR = Path(__file__).resolve().parent
MERGED_MODEL_ID = os.environ.get("MERGED_MODEL_ID", "spacely-daming/qwen3-vl-8b-pano-merged")
HF_TOKEN = os.environ.get("HF_TOKEN") or None

# Materialize Vertex AI service account JSON from HF Space Secret if provided.
if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS_JSON") and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
    _sa_path = Path("/tmp/gcp_sa.json")
    _sa_path.write_text(os.environ["GOOGLE_APPLICATION_CREDENTIALS_JSON"], encoding="utf-8")
    os.chmod(_sa_path, 0o600)
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(_sa_path)

VAL_CASES: list[dict[str, Any]] = json.loads(
    (APP_DIR / "examples" / "val_cases.json").read_text(encoding="utf-8")
)
VAL_BY_LABEL: dict[str, dict[str, Any]] = {c["label"]: c for c in VAL_CASES}
VAL_LABELS: list[str] = [c["label"] for c in VAL_CASES]

# Pre-cache merged weights onto Space local disk at startup (without touching CUDA before @spaces.GPU).
_LOCAL_MODEL_DIR = MERGED_MODEL_ID
if os.environ.get("SPACE_ID"):
    _LOCAL_MODEL_DIR = snapshot_download(repo_id=MERGED_MODEL_ID, token=HF_TOKEN)

_PROCESSOR = None
_MODEL = None


def _ensure_local_model_cpu():
    global _PROCESSOR, _MODEL
    if _MODEL is None:
        _PROCESSOR = AutoProcessor.from_pretrained(_LOCAL_MODEL_DIR, token=HF_TOKEN)
        _MODEL = AutoModelForImageTextToText.from_pretrained(
            _LOCAL_MODEL_DIR,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            token=HF_TOKEN,
        )
        _MODEL.eval()
    return _MODEL, _PROCESSOR


def _prepare_equirect(image: Image.Image, width: int = 1024, height: int = 512) -> tuple[Image.Image, bytes]:
    img = image.convert("RGB")
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return img, buf.getvalue()


def _build_prompts(mode: str, question: str) -> tuple[str, str, bool]:
    if mode == "Panorama QA (Plain Text)":
        q = question.strip() or "Describe this room's layout, lighting, and main fixtures from this 360-degree panorama."
        return PANO_QA_SYSTEM_PROMPT, make_pano_qa_user_prompt(q), False
    return PANO_JSON_SYSTEM_PROMPT, PANO_INSPECTION_USER_PROMPT, True


def _format_result(raw_text: str, mode: str, latency_sec: float, gold_str: str) -> tuple[str, str]:
    is_json_mode = mode == "Room Inspection (JSON)"
    parts = [f"latency: {latency_sec:.2f}s"]

    if is_json_mode:
        parsed, is_strict = parse_json_response(raw_text)
        display = json.dumps(parsed, indent=2, ensure_ascii=False) if parsed is not None else raw_text
        parts.extend([f"valid_json: {parsed is not None}", f"strict: {is_strict}"])
        if parsed is not None and gold_str.strip():
            try:
                gold = json.loads(gold_str)
                if "room_type" in gold and "items" in gold:
                    schema_ok = REQUIRED_PANO_KEYS.issubset(parsed.keys()) and isinstance(parsed.get("items"), list)
                    rm_ok = norm_label(parsed.get("room_type")) == norm_label(gold.get("room_type"))
                    p_items = [x for x in (parsed.get("items") or []) if isinstance(x, dict)]
                    g_items = gold.get("items") or []
                    if1 = multiset_f1_list([x.get("name", "") for x in p_items], [x.get("name", "") for x in g_items])
                    p_map = {norm_label(x.get("name")): x for x in p_items if norm_label(x.get("name"))}
                    s_hits = sum(
                        1 for g in g_items
                        if norm_label(g.get("name")) in p_map
                        and norm_label(p_map[norm_label(g.get("name"))].get("sector")) == norm_label(g.get("sector"))
                    )
                    s_tot = sum(1 for g in g_items if norm_label(g.get("name")) in p_map)
                    parts.append(f"schema: {schema_ok}")
                    parts.append(f"room: {'PASS' if rm_ok else 'FAIL'} ({parsed.get('room_type')})")
                    parts.append(f"item_F1: {if1:.3f}")
                    if s_tot:
                        parts.append(f"sector: {s_hits}/{s_tot}")
            except Exception:
                pass
        return display, " | ".join(parts)

    # Plain-text QA mode
    display = raw_text.strip()
    parsed_as_json, _ = parse_json_response(display)
    parts.append(f"plain_text: {parsed_as_json is None and bool(display)}")
    if gold_str.strip():
        try:
            f1 = content_token_f1(display, gold_str)
            parts.append(f"token_F1: {f1:.3f}")
        except Exception:
            pass
    return display, " | ".join(parts)


@gpu_decorator
def predict_qwen(
    image: Image.Image | None,
    mode: str,
    question: str,
    gold_str: str = "",
) -> tuple[str, str]:
    if image is None:
        return "", "upload a 360 panorama image or pick a validation case first"
    t0 = time.monotonic()
    model, processor = _ensure_local_model_cpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if next(model.parameters()).device != device:
        model.to(device)

    img, _ = _prepare_equirect(image, width=1024, height=512)
    sys_prompt, user_prompt, is_json = _build_prompts(mode, question)
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]
    prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_text], images=[img], return_tensors="pt").to(device)
    max_new = 384 if is_json else 192
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    out_ids = gen[0][inputs["input_ids"].shape[1] :]
    raw = processor.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return _format_result(raw, mode, time.monotonic() - t0, gold_str)


def predict_gpt(
    image: Image.Image | None,
    mode: str,
    question: str,
    gpt_model: str,
    gold_str: str = "",
) -> tuple[str, str]:
    if image is None:
        return "", "upload a 360 panorama image or pick a validation case first"
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return "", "OPENAI_API_KEY secret is not configured on this Space"

    from openai import OpenAI

    t0 = time.monotonic()
    _, img_bytes = _prepare_equirect(image, width=1024, height=512)
    b64 = base64.b64encode(img_bytes).decode("ascii")
    sys_prompt, user_prompt, is_json = _build_prompts(mode, question)

    client = OpenAI(api_key=api_key)
    kwargs: dict[str, Any] = {
        "model": gpt_model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
    }
    if gpt_model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
        kwargs["max_completion_tokens"] = 4096
    else:
        kwargs["max_tokens"] = 768 if is_json else 320
        kwargs["temperature"] = 0.0

    try:
        resp = client.chat.completions.create(**kwargs)
        raw = (resp.choices[0].message.content or "").strip()
        return _format_result(raw, mode, time.monotonic() - t0, gold_str)
    except Exception as e:
        return "", f"error ({type(e).__name__}): {str(e)[:220]}"


def predict_gemini(
    image: Image.Image | None,
    mode: str,
    question: str,
    gemini_model: str,
    gold_str: str = "",
) -> tuple[str, str]:
    if image is None:
        return "", "upload a 360 panorama image or pick a validation case first"

    from google import genai
    from google.genai import types

    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if project and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        location = "global" if ("gemini-4" in gemini_model or "gemini-3" in gemini_model) else "us-central1"
        client = genai.Client(vertexai=True, project=project, location=location)
    elif gemini_api_key:
        client = genai.Client(api_key=gemini_api_key)
    else:
        return "", "Vertex AI / GEMINI_API_KEY secret is not configured on this Space"

    t0 = time.monotonic()
    _, img_bytes = _prepare_equirect(image, width=1024, height=512)
    sys_prompt, user_prompt, is_json = _build_prompts(mode, question)

    is_newer = "gemini-4" in gemini_model or "gemini-3" in gemini_model
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": sys_prompt,
        "temperature": 0.0,
        "max_output_tokens": 16384 if is_newer else (1024 if is_json else 384),
    }
    if is_json:
        cfg_kwargs["response_mime_type"] = "application/json"
    if is_newer:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MEDIUM")
    elif "2.5-flash" in gemini_model:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

    try:
        resp = client.models.generate_content(
            model=gemini_model,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                user_prompt,
            ],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        raw = (resp.text or "").strip()
        return _format_result(raw, mode, time.monotonic() - t0, gold_str)
    except Exception as e:
        return "", f"error ({type(e).__name__}): {str(e)[:220]}"


def _pretty_gold(case: dict[str, Any]) -> str:
    raw = case["target_text"]
    if case["mode"] == "Room Inspection (JSON)":
        try:
            return json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
        except Exception:
            return raw
    return raw


def load_val_case(label: str):
    case = VAL_BY_LABEL[label]
    img = Image.open(APP_DIR / case["image"]).convert("RGB")
    return img, case["mode"], case["question"], _pretty_gold(case), case["target_text"]


def on_custom_upload():
    return "", ""


with gr.Blocks(title="360° Panorama VLM Arena", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 360° Panorama VLM Arena\n"
        "Compare our fine-tuned **Qwen3-VL-8B** (`spacely-daming/qwen3-vl-8b-pano-merged`) "
        "against **OpenAI GPT** and **Google Gemini** on 10 held-out 360° equirectangular indoor panoramas "
        "or your own uploaded panorama.\n\n"
        "- **Room Inspection (JSON)** outputs strict JSON (`room_type`, `items` with 360° `sector` + `vertical_zone`).\n"
        "- **Panorama QA (Plain Text)** outputs natural plain-English answers.\n"
        "- Separate API endpoints exposed: `/predict_qwen`, `/predict_gpt`, `/predict_gemini`."
    )

    gold_raw_state = gr.State(VAL_CASES[0]["target_text"])

    with gr.Row():
        with gr.Column(scale=5):
            val_selector = gr.Dropdown(
                choices=VAL_LABELS,
                value=VAL_LABELS[0],
                label="10 Default Validation Panoramas (5 Inspection JSON + 5 Plain-Text QA)",
            )
            img_in = gr.Image(
                type="pil",
                value=str(APP_DIR / VAL_CASES[0]["image"]),
                label="360° Equirectangular Panorama (pick a validation case above or clear & upload your own)",
                height=340,
            )
            mode_in = gr.Radio(
                ["Room Inspection (JSON)", "Panorama QA (Plain Text)"],
                value=VAL_CASES[0]["mode"],
                label="Task Mode",
            )
            q_in = gr.Textbox(
                value=VAL_CASES[0]["question"],
                label="Panorama Question (used in Panorama QA mode)",
                placeholder="e.g. Describe this room and tell me where the windows and air conditioner are located.",
            )

        with gr.Column(scale=4):
            gr.Markdown("### Controls & Reference Ground Truth")
            with gr.Row():
                gpt_model_in = gr.Dropdown(
                    choices=["gpt-6.2-sol", "gpt-4.1"],
                    value="gpt-6.2-sol",
                    label="OpenAI Model",
                )
                gemini_model_in = gr.Dropdown(
                    choices=["gemini-4-neon", "gemini-2.5-flash"],
                    value="gemini-4-neon",
                    label="Gemini Model",
                )
            run_all_btn = gr.Button("Run All 3 Side-by-Side", variant="primary", size="lg")
            with gr.Row():
                run_qwen_btn = gr.Button("Run Qwen3-VL-8B (Ours)")
                run_gpt_btn = gr.Button("Run GPT")
                run_gemini_btn = gr.Button("Run Gemini")
            gold_out = gr.Textbox(
                value=_pretty_gold(VAL_CASES[0]),
                label="Validation Ground Truth (cleared automatically on custom uploads)",
                lines=12,
                interactive=False,
            )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Ours — `Qwen3-VL-8B` (360° Fine-tuned)")
            qwen_status = gr.Textbox(label="Status / Score", interactive=False)
            qwen_out = gr.Textbox(label="Response (JSON or Plain Text)", lines=16, interactive=False)
        with gr.Column():
            gr.Markdown("### OpenAI GPT Endpoint")
            gpt_status = gr.Textbox(label="Status / Score", interactive=False)
            gpt_out = gr.Textbox(label="Response (JSON or Plain Text)", lines=16, interactive=False)
        with gr.Column():
            gr.Markdown("### Google Gemini Endpoint")
            gemini_status = gr.Textbox(label="Status / Score", interactive=False)
            gemini_out = gr.Textbox(label="Response (JSON or Plain Text)", lines=16, interactive=False)

    val_selector.change(
        load_val_case,
        inputs=[val_selector],
        outputs=[img_in, mode_in, q_in, gold_out, gold_raw_state],
        api_name=False,
    )
    img_in.upload(on_custom_upload, inputs=[], outputs=[gold_out, gold_raw_state], api_name=False)
    img_in.clear(on_custom_upload, inputs=[], outputs=[gold_out, gold_raw_state], api_name=False)

    run_qwen_btn.click(
        predict_qwen,
        inputs=[img_in, mode_in, q_in, gold_raw_state],
        outputs=[qwen_out, qwen_status],
        api_name="predict_qwen",
    )
    run_gpt_btn.click(
        predict_gpt,
        inputs=[img_in, mode_in, q_in, gpt_model_in, gold_raw_state],
        outputs=[gpt_out, gpt_status],
        api_name="predict_gpt",
    )
    run_gemini_btn.click(
        predict_gemini,
        inputs=[img_in, mode_in, q_in, gemini_model_in, gold_raw_state],
        outputs=[gemini_out, gemini_status],
        api_name="predict_gemini",
    )

    run_all_btn.click(
        predict_qwen,
        inputs=[img_in, mode_in, q_in, gold_raw_state],
        outputs=[qwen_out, qwen_status],
        api_name=False,
    )
    run_all_btn.click(
        predict_gpt,
        inputs=[img_in, mode_in, q_in, gpt_model_in, gold_raw_state],
        outputs=[gpt_out, gpt_status],
        api_name=False,
    )
    run_all_btn.click(
        predict_gemini,
        inputs=[img_in, mode_in, q_in, gemini_model_in, gold_raw_state],
        outputs=[gemini_out, gemini_status],
        api_name=False,
    )


if __name__ == "__main__":
    _auth_pass = os.environ.get("SPACE_AUTH_PASS", "").strip()
    _auth_user = os.environ.get("SPACE_AUTH_USER", "spacely").strip() or "spacely"
    _launch_kwargs: dict[str, Any] = {"ssr_mode": False}
    if _auth_pass:
        _launch_kwargs["auth"] = (_auth_user, _auth_pass)
        _launch_kwargs["auth_message"] = "Spacely internal demo — sign in with team credentials."
    demo.launch(**_launch_kwargs)
