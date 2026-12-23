"""Gradio Arena for comparing fine-tuned Qwen3-VL-8B vs OpenAI GPT vs Google Gemini
on Floorplan Structured JSON extraction and Spatial QA.

Exposes three independent endpoints (`predict_qwen`, `predict_gpt`, `predict_gemini`)
plus a side-by-side runner, 10 validation set presets with live scoring, and custom image upload.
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

from metrics import multiset_f1, normalize_answer, parse_json_response, REQUIRED_FLOORPLAN_KEYS
from prompts import FLOORPLAN_JSON_USER_PROMPT, SYSTEM_PROMPT, make_qa_user_prompt

try:
    import spaces  # type: ignore

    gpu_decorator = spaces.GPU(duration=90)
except Exception:
    def gpu_decorator(fn):
        return fn

APP_DIR = Path(__file__).resolve().parent
MERGED_MODEL_ID = os.environ.get("MERGED_MODEL_ID", "spacely-daming/qwen3-vl-8b-floorplan-merged")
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


def _prepare_image(image: Image.Image, max_side: int = 640) -> tuple[Image.Image, bytes]:
    img = image.convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        img = img.resize(
            (max(32, int(round(img.width * scale))), max(32, int(round(img.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return img, buf.getvalue()


def _build_user_prompt(mode: str, question: str) -> str:
    if mode == "Spatial QA (JSON)":
        q = question.strip() or "How many rooms does the layout have?"
        return make_qa_user_prompt(q)
    return FLOORPLAN_JSON_USER_PROMPT


def _format_result(raw_text: str, mode: str, latency_sec: float, gold_json_str: str) -> tuple[str, str]:
    parsed, is_strict = parse_json_response(raw_text)
    pretty = json.dumps(parsed, indent=2, ensure_ascii=False) if parsed is not None else raw_text

    parts = [f"latency: {latency_sec:.2f}s", f"valid_json: {parsed is not None}", f"strict: {is_strict}"]
    if parsed is not None and gold_json_str.strip():
        try:
            gold = json.loads(gold_json_str)
            if mode == "Spatial QA (JSON)" and "answer" in gold:
                pred_ans = normalize_answer(parsed.get("answer", ""))
                gold_ans = normalize_answer(gold["answer"])
                ok = pred_ans == gold_ans
                parts.append(f"EM: {'PASS' if ok else 'FAIL'} (gold={gold['answer']!r})")
            elif mode == "Structured Floorplan JSON" and "room_counts" in gold:
                schema_ok = REQUIRED_FLOORPLAN_KEYS.issubset(parsed.keys())
                rf1 = multiset_f1(
                    parsed.get("room_counts") if isinstance(parsed.get("room_counts"), dict) else {},
                    gold["room_counts"],
                )
                errs = []
                for short, k in [("rooms", "total_rooms"), ("walls", "total_walls"), ("doors", "total_doors"), ("win", "total_windows")]:
                    if isinstance(parsed.get(k), (int, float)):
                        errs.append(f"{short}_err={abs(int(parsed[k]) - int(gold[k]))}")
                parts.append(f"schema: {schema_ok}")
                parts.append(f"room_F1: {rf1:.3f}")
                if errs:
                    parts.append(", ".join(errs))
        except Exception:
            pass
    return pretty, " | ".join(parts)


@gpu_decorator
def predict_qwen(
    image: Image.Image | None,
    mode: str,
    question: str,
    gold_json_str: str = "",
) -> tuple[str, str]:
    if image is None:
        return "{}", "upload a floorplan image or pick a validation case first"
    t0 = time.monotonic()
    model, processor = _ensure_local_model_cpu()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if next(model.parameters()).device != device:
        model.to(device)

    img, _ = _prepare_image(image, max_side=640)
    user_prompt = _build_user_prompt(mode, question)
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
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
    max_new = 448 if mode == "Structured Floorplan JSON" else 160
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    out_ids = gen[0][inputs["input_ids"].shape[1] :]
    raw = processor.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return _format_result(raw, mode, time.monotonic() - t0, gold_json_str)


def predict_gpt(
    image: Image.Image | None,
    mode: str,
    question: str,
    gpt_model: str,
    gold_json_str: str = "",
) -> tuple[str, str]:
    if image is None:
        return "{}", "upload a floorplan image or pick a validation case first"
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return "{}", "OPENAI_API_KEY secret is not configured on this Space"

    from openai import OpenAI

    t0 = time.monotonic()
    _, img_bytes = _prepare_image(image, max_side=640)
    b64 = base64.b64encode(img_bytes).decode("ascii")
    user_prompt = _build_user_prompt(mode, question)

    client = OpenAI(api_key=api_key)
    kwargs: dict[str, Any] = {
        "model": gpt_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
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
        kwargs["max_tokens"] = 768 if mode == "Structured Floorplan JSON" else 256
        kwargs["temperature"] = 0.0

    try:
        resp = client.chat.completions.create(**kwargs)
        raw = (resp.choices[0].message.content or "").strip()
        return _format_result(raw, mode, time.monotonic() - t0, gold_json_str)
    except Exception as e:
        return "{}", f"error ({type(e).__name__}): {str(e)[:220]}"


def predict_gemini(
    image: Image.Image | None,
    mode: str,
    question: str,
    gemini_model: str,
    gold_json_str: str = "",
) -> tuple[str, str]:
    if image is None:
        return "{}", "upload a floorplan image or pick a validation case first"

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
        return "{}", "Vertex AI / GEMINI_API_KEY secret is not configured on this Space"

    t0 = time.monotonic()
    _, img_bytes = _prepare_image(image, max_side=640)
    user_prompt = _build_user_prompt(mode, question)

    is_newer = "gemini-4" in gemini_model or "gemini-3" in gemini_model
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "temperature": 0.0,
        "max_output_tokens": 16384 if is_newer else (1024 if mode == "Structured Floorplan JSON" else 384),
        "response_mime_type": "application/json",
    }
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
        return _format_result(raw, mode, time.monotonic() - t0, gold_json_str)
    except Exception as e:
        return "{}", f"error ({type(e).__name__}): {str(e)[:220]}"


def load_val_case(label: str):
    case = VAL_BY_LABEL[label]
    img = Image.open(APP_DIR / case["image"]).convert("RGB")
    pretty_gold = json.dumps(json.loads(case["target_json"]), indent=2, ensure_ascii=False)
    return img, case["mode"], case["question"], pretty_gold, case["target_json"]


def on_custom_upload():
    return "", ""


with gr.Blocks(title="Floorplan VLM Arena", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Floorplan VLM Arena\n"
        "Compare our fine-tuned **Qwen3-VL-8B** (`spacely-daming/qwen3-vl-8b-floorplan-merged`) "
        "against **OpenAI GPT** and **Google Gemini** on 10 held-out validation floorplans or your own uploaded image.\n\n"
        "Separate API endpoints exposed: `/predict_qwen`, `/predict_gpt`, `/predict_gemini`."
    )

    gold_raw_state = gr.State(VAL_CASES[0]["target_json"])

    with gr.Row():
        with gr.Column(scale=5):
            val_selector = gr.Dropdown(
                choices=VAL_LABELS,
                value=VAL_LABELS[0],
                label="10 Default Validation Cases (5 JSON Extraction + 5 Spatial QA)",
            )
            img_in = gr.Image(
                type="pil",
                value=str(APP_DIR / VAL_CASES[0]["image"]),
                label="Floor Plan Image (pick a validation case above or upload your own)",
                height=380,
            )
            mode_in = gr.Radio(
                ["Structured Floorplan JSON", "Spatial QA (JSON)"],
                value=VAL_CASES[0]["mode"],
                label="Task Mode",
            )
            q_in = gr.Textbox(
                value=VAL_CASES[0]["question"],
                label="Spatial Question (used in Spatial QA mode)",
                placeholder="e.g. How many rooms have outer windows on the top facade?",
            )

        with gr.Column(scale=4):
            gr.Markdown("### Controls & Ground Truth")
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
            gold_out = gr.Code(
                value=json.dumps(json.loads(VAL_CASES[0]["target_json"]), indent=2, ensure_ascii=False),
                label="Validation Ground Truth (empty for custom uploads)",
                language="json",
                lines=12,
            )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Ours — `Qwen3-VL-8B` (Fine-tuned)")
            qwen_status = gr.Textbox(label="Status / Score", interactive=False)
            qwen_out = gr.Code(label="JSON Output", language="json", lines=16)
        with gr.Column():
            gr.Markdown("### OpenAI GPT Endpoint")
            gpt_status = gr.Textbox(label="Status / Score", interactive=False)
            gpt_out = gr.Code(label="JSON Output", language="json", lines=16)
        with gr.Column():
            gr.Markdown("### Google Gemini Endpoint")
            gemini_status = gr.Textbox(label="Status / Score", interactive=False)
            gemini_out = gr.Code(label="JSON Output", language="json", lines=16)

    val_selector.change(
        load_val_case,
        inputs=[val_selector],
        outputs=[img_in, mode_in, q_in, gold_out, gold_raw_state],
        api_name=False,
    )
    img_in.upload(on_custom_upload, inputs=[], outputs=[gold_out, gold_raw_state], api_name=False)

    # Individual endpoints (also exposed cleanly as separate Gradio API routes).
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

    # Side-by-side button fires all three endpoints concurrently so GPT/Gemini don't wait on ZeroGPU.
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
