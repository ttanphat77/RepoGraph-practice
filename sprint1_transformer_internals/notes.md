# Sprint 1 Notes — Từ Attention cơ bản → Transformer → LLM Hiện đại

## Challenge
- Kaggle: **LLM - Detect AI Generated Text** (`llm-detect-ai-generated-text`) hoặc **Name That LLM**
- Môi trường: Google Colab GPU + lưu output/checkpoint lên Google Drive.

## Checklist 3 Buổi
### Buổi 1: Attention cơ bản → Transformer Block (2017)
- [ ] Khái niệm Residual Block, Skip Connection, Pre-Norm vs. Post-Norm, RMSNorm.
- [ ] Khái niệm Attention (`Q, K, V`).
- [ ] Khái niệm & code `Scaled Dot-Product Attention` + `Multi-Head Attention` + `Positional Encoding` + `Transformer Block cơ bản`.

### Buổi 2: Nâng cấp lên Llama/Qwen + Baseline Kaggle
- [ ] Nâng từng mảnh lên `src/llama_block.py` (`RMSNorm`, `RoPE`, `GQA + KV Cache`, `SwiGLU`) và pass 4 test trong `tests/test_llama_block.py`.
- [ ] Tải dataset Kaggle trên Colab, tạo `folds.csv` (5-fold Stratified CV) lưu Drive.
- [ ] Chạy Baseline 1 (`Qwen2.5-1.5B` logits + LightGBM) → ghi CV vào `experiments.csv`.

### Buổi 3: Fine-tune, Submit & Gold Writeups
- [ ] Fine-tune `DeBERTa-v3-large` vs. `Decoder + LoRA` (so sánh Pooling), lưu LoRA checkpoint lên Drive.
- [ ] Error Analysis, nộp Late Submission, đọc Top-3 Gold Writeups → ghi `writeup_review.md`.
