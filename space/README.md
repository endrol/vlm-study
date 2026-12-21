---
title: Floorplan VLM Arena
emoji: 🏠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
private: true
suggested_hardware: zero-a10g
---

# Floorplan VLM Arena

Compare our fine-tuned **Qwen3-VL-8B** (`spacely-daming/qwen3-vl-8b-floorplan-merged`) side by side against **OpenAI GPT** (`gpt-6.2-sol` / `gpt-4.1`) and **Google Gemini** (`gemini-4-neon` / `gemini-2.5-flash`) on architectural floorplan JSON extraction and spatial QA.

- **10 built-in validation test cases** (5 real architectural floorplans + 5 spatial QA plans from `spacely-daming/floorplan-json-qa-v1`) with ground-truth comparison & live metrics.
- **Custom uploads**: upload any floorplan image and ask any spatial question.
- **Separate Gradio API endpoints**: `/predict_qwen`, `/predict_gpt`, `/predict_gemini`.
