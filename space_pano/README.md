---
title: 360 Panorama VLM Arena
emoji: 🌐
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
suggested_hardware: zero-a10g
---

# 360° Panorama VLM Arena

Compare our fine-tuned **Qwen3-VL-8B** (`spacely-daming/qwen3-vl-8b-pano-merged`) side by side against **OpenAI GPT** (`gpt-6.2-sol` / `gpt-4.1`) and **Google Gemini** (`gemini-4-neon` / `gemini-2.5-flash`) on single equirectangular (`1024x512`) indoor 360° panoramas.

- **Room Inspection (JSON):** strict JSON room type + fixture inventory with 360° horizontal sectors (`center`, `right`, `back`, `left`) and vertical zones (`upper`, `mid`, `lower`).
- **Panorama QA (Plain Text):** natural plain-English answers for spatial localization, affordances, and property inspection summaries.
- **10 built-in held-out validation panoramas** + **custom 360° image upload**.
- **Separate Gradio API endpoints:** `/predict_qwen`, `/predict_gpt`, `/predict_gemini`.
