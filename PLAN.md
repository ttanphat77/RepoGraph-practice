# Kế hoạch Nghiên cứu LLM Chuyên sâu qua 5 Kaggle Sprints + Capstone RepoGraph (18 Buổi Tối)

> **Bối cảnh thực hiện:** Người học đã có nền tảng Deep Learning (PyTorch), **chỉ học vào buổi tối**, và chạy toàn bộ thực nghiệm trên **Google Colab (T4/L4/A100 GPU)** kết hợp lưu checkpoint/kết quả lên **Google Drive** (chỉ lưu LoRA adapter ~30–100 MB, không lưu full weights; giải nén dataset ra ổ SSD cục bộ `/content/data` để đọc nhanh).

## Tổng quan lộ trình & Liên kết trực tiếp vào RepoGraph

```mermaid
flowchart LR
    S1["Sprint 1 (Buổi 1-3)<br/>Attention -> Transformer -> LLM<br/>Detect AI Text / Name That LLM"] --> S2["Sprint 2 (Buổi 4-6)<br/>Reward & Judge Eval<br/>LMSYS Preference"]
    S2 --> S3["Sprint 3 (Buổi 7-9)<br/>vLLM & Reasoning<br/>AIMO Progress Prize"]
    S3 --> S4["Sprint 4 (Buổi 10-12)<br/>Advanced RAG & Rerank<br/>Eedi Misconceptions"]
    S4 --> S5["Sprint 5 (Buổi 13-15)<br/>MCP & Coding Agent<br/>Konwinski / SWE-bench"]
    S5 --> S6["Sprint 6 (Buổi 16-18)<br/>CAPSTONE: RepoGraph<br/>S4 Agent + MCP + Judge"]
```

| Sprint | Kaggle Challenge | Nút thắt của `RepoGraph` được giải quyết |
| :--- | :--- | :--- |
| **Sprint 1** | *LLM - Detect AI Generated Text* (hoặc *Name That LLM*) | Đi tuần tự từ Attention cơ bản → Transformer (2017) → LLM hiện đại (Llama/Qwen), Tokenizer & Logits |
| **Sprint 2** | *LMSYS Human Preference* (*LLM Classification Finetuning*) | Hiệu chỉnh **LLM-as-a-Judge** (xử lý lỗi 25,1% usefulness ở Judge v6, bias, calibration) |
| **Sprint 3** | *AIMO Progress Prize* | Chạy **vLLM + Quantization + Structured Output** trên GPU (không lệ thuộc quota API Gemini như lượt `v4-L3`) |
| **Sprint 4** | *Eedi Misconceptions* | Nâng cấp tầng truy xuất & **LLM Reranker** (chuyển hóa 72,2% tín hiệu cứu hộ của `DOC ∪ ISSUE` thành tăng trưởng `Top@1 / MRR`) |
| **Sprint 5** | *Konwinski / SWE-bench* | Thiết kế **MCP Server + Agent Harness** + Context Compression để định vị lỗi tự chủ |
| **Sprint 6** | **Capstone: `RepoGraph`** | Cắm thẳng toàn bộ vào đề tài `RepoGraph` để chạy **thực nghiệm S4** & chốt báo cáo luận văn |

## Cấu trúc Repo chuẩn để theo dõi tiến độ

```text
RepoGraph-practice/
├── PLAN.md                          # Kế hoạch chi tiết 18 buổi tối (file này)
├── sprint1_transformer_internals/
├── sprint2_reward_modeling/
├── sprint3_inference_reasoning/
├── sprint4_advanced_rag/
├── sprint5_mcp_coding_agent/
└── sprint6_repograph_capstone/
    ├── notes.md                     # Ghi chú khái niệm, paper + công thức trọng tâm
    ├── src/                         # Code tự cài đặt (PyTorch / vLLM / MCP)
    ├── experiments.csv              # Bảng log Ablation Study (CV vs LB vs Latency)
    └── writeup_review.md            # Bài học rút ra sau khi đọc Top-3 Gold Writeups
```

---

## Sprint 1 (Buổi 1–3): Từ Attention cơ bản → Transformer → LLM Hiện đại
- **Kaggle Challenge:** *LLM - Detect AI Generated Text* (slug: `llm-detect-ai-generated-text`) hoặc *Name That LLM*
- **Môi trường:** 100% Google Colab GPU + lưu checkpoint/output trên Google Drive.
- **Mục tiêu:** Học tuần tự từ gốc lên ngọn: nắm chắc `Attention` và `Transformer cơ bản (2017)` trước, sau đó nâng cấp từng mảnh lên kiến trúc LLM hiện đại (`Llama/Qwen`), rồi thực chiến trên dữ liệu thật Kaggle.
- **Paper trọng tâm:** *Attention Is All You Need* (2017) → *RoFormer* (RoPE), *GQA*.

### Buổi 1: Từ Attention cơ bản → Transformer Block gốc (2017)
- [ ] Hiểu khái niệm và tự code tuần tự từng khối trên Colab:
  1. `Scaled Dot-Product Attention` (`Q, K, V`, chia $\sqrt{d_k}$, Causal Mask).
  2. `Multi-Head Attention (MHA)` (tách nhiều head + ghép qua `W_o`).
  3. `Positional Encoding` + `LayerNorm` + `Residual Connection` + `FFN (ReLU/GELU)`.
  4. Ghép thành **1 Transformer Decoder Block cơ bản** hoàn chỉnh và chạy test kiểm tra shape + gradient flow.

### Buổi 2: Nâng cấp lên LLM hiện đại (Llama/Qwen) + Baseline Kaggle
- [ ] Nâng cấp từng mảnh từ Buổi 1 lên kiến trúc hiện đại (và chạy pass 4 test trong `test_llama_block.py`):
  - `LayerNorm` → `RMSNorm` (Pre-Norm)
  - `Positional Encoding` → `RoPE`
  - `MHA` → `GQA + KV Cache`
  - `FFN` → `SwiGLU`
- [ ] Tải dataset Kaggle ra `/content/data`, dựng `StratifiedKFold(n_splits=5)` (lưu `folds.csv` lên Drive).
- [ ] Chạy **Baseline 1 (Logit Features)**: trích `mean_logprob`, `perplexity`, `token_entropy` qua `Qwen2.5-1.5B` → train LightGBM lấy mốc CV.

### Buổi 3: Fine-tune Encoder vs. Decoder, Submit & Gold Writeups
- [ ] Fine-tune `DeBERTa-v3-large` (Encoder) vs. `Decoder + LoRA` (so sánh `Last-token` vs. `Mean Pooling`), lưu LoRA checkpoint lên Drive.
- [ ] Error Analysis 20 mẫu sai nặng nhất, nộp Late Submission lấy điểm Private LB.
- [ ] Đọc Top-3 Gold Writeups trên Kaggle Discussion → ghi `writeup_review.md`.

---

## Sprint 2 (Buổi 4–6): Reward Modeling & Alignment (RLHF / DPO)
- **Kaggle Challenge:** *LMSYS - Chatbot Arena Human Preference Prediction* (hoặc *LLM Classification Finetuning*)
- **Mục tiêu:** Làm chủ Reward Modeling (Bradley-Terry), QLoRA cho hội thoại dài, khử Position Bias và Calibration (áp dụng trực tiếp cho **Judge v6** của `RepoGraph`).
- **Paper trọng tâm:** *LoRA / QLoRA*, *Direct Preference Optimization (DPO)*.

### Buổi 4: Preference Loss + CV & QLoRA Baseline
- [ ] Ôn nhanh công thức **Bradley-Terry Loss** và **DPO Loss**; phân tích *Position Bias* và *Length Bias*.
- [ ] Dựng `GroupKFold(n_splits=5)` theo `prompt`. Format `[Prompt] + [A] + [B]` với chiến lược cắt giữ đầu + cuối.
- [ ] Train **Baseline QLoRA 4-bit** (`Gemma-2-9B-it` hoặc `Qwen2.5-7B-Instruct`, 3 lớp `A / B / Tie`) trên Fold 0, lưu LoRA checkpoint lên Drive (`save_total_limit=2`).

### Buổi 5: Khử Position Bias (A/B Swap) & Knowledge Distillation
- [ ] Cài đặt **TTA hoán đổi vị trí A/B** trên checkpoint từ Buổi 4, đo trực tiếp mức giảm Log-Loss trên Fold 0.
- [ ] Thử thêm **Swap Augmentation** lúc train hoặc **Knowledge Distillation** (dùng soft-logits model 9B dạy model 2B–3B bằng KL-Divergence + CE).

### Buổi 6: Tối ưu Inference & Gold Writeups
- [ ] Tối ưu inference bằng *length-sorted dynamic padding* để giảm thời gian chạy 2–3x. Nộp Late Submission.
- [ ] Đọc Top-3 Gold Writeups của LMSYS (chú ý kỹ thuật *post-pretraining* và *calibration*) → ghi chú bài học áp dụng cho Judge v6.

---

## Sprint 3 (Buổi 7–9): Inference Systems, Quantization & Reasoning
- **Kaggle Challenge:** *AI Mathematical Olympiad (AIMO) – Progress Prize* (tập public 50 bài AIME/AMC)
- **Mục tiêu:** Làm chủ vLLM, Quantization, Tool-Integrated Reasoning (TIR) và Test-Time Compute Scaling để chạy LLM quy mô lớn không đụng quota API.
- **Paper trọng tâm:** *PagedAttention (vLLM)*, *AWQ*, *DeepSeekMath / DeepSeek-R1* (GRPO).

### Buổi 7: vLLM Profiling & Quantization Benchmark
- [ ] Chạy `Qwen2.5-Math-7B` hoặc `DeepSeek-R1-Distill-Qwen-7B` trên **vLLM**, so sánh `BF16` vs. `AWQ-INT4` về `TTFT`, `TPOT`, throughput và tác động của **Automatic Prefix Caching**.
- [ ] Chạy **Baseline `Pass@1`** (CoT thuần) trên 50 bài toán đánh giá nội bộ.

### Buổi 8: Tool-Integrated Reasoning (TIR) & Majority Voting
- [ ] Tự code vòng lặp **TIR**: chặn block ` ```python ... ``` `, thực thi trong subprocess sandbox (timeout 3–5s), đưa `stdout/stderr` ngược vào prompt để model tự sửa lỗi.
- [ ] Chạy **Ablation Test-Time Compute**: so sánh `CoT@1` → `TIR@1` → `TIR + Majority Voting @8` → `@16`.

### Buổi 9: Mini-GRPO & Gold Writeups
- [ ] Dùng `trl` (`GRPOTrainer`) hoặc `Unsloth` chạy 1 thí nghiệm **GRPO** nhỏ (~200 bước trên GSM8K/MATH với model 1.5B–3B), tự viết Verifiable Reward (`format_reward` + `exact_match`).
- [ ] Đọc writeup của các đội vô địch AIMO (*Project Numina*, *NemoSkills*) về quản lý time-budget động.

---

## Sprint 4 (Buổi 10–12): RAG Chuyên sâu (IR, Hard Negatives & LLM Reranking)
- **Kaggle Challenge:** *Eedi - Mining Misconceptions in Mathematics*
- **Mục tiêu:** Nâng cấp từ Naive/RRF RAG sang **Hard Negative Bi-Encoder + LLM Logit Reranker** (giải quyết bài toán hòa trộn bằng chứng đa nguồn cho `RepoGraph`).
- **Paper trọng tâm:** *DPR*, *ColBERT*, *Self-RAG / HippoRAG*.

### Buổi 10: Dựng CV IR & Hybrid Search Baseline
- [ ] Dựng `GroupKFold(n_splits=5)` theo `QuestionId`; tách riêng 2 metric: **`Recall@25`** (Retriever) và **`MAP@25`** (Full pipeline).
- [ ] Chạy **Baseline Hybrid Search** (`BM25` + `bge-large` / `Qwen-Embedding` + **RRF**) và thử **Query Expansion** (LLM giải thích ngắn nguyên nhân chọn sai trước khi embed).

### Buổi 11: Hard Negative Mining & Fine-tune Bi-Encoder
- [ ] Lấy top-25 kết quả sai từ Retriever Buổi 10 (out-of-fold) làm **Hard Negatives**.
- [ ] Fine-tune Bi-Encoder với **MultipleNegativesRankingLoss (InfoNCE)** trên bộ `(query, positive, hard_negatives)` trên Fold 0, lưu checkpoint lên Drive.

### Buổi 12: LLM Logit Reranker & Gold Writeups
- [ ] Kiểm tra mức tăng `Recall@25` từ Bi-Encoder mới.
- [ ] Xây **Stage-2 LLM Reranker** trên top-25 ứng viên bằng vLLM (chấm điểm qua xác suất logits `P("Yes") / (P("Yes") + P("No"))` hoặc Listwise A/B/C).
- [ ] Chốt bảng Ablation đầy đủ, nộp Late Submission và đọc Top-3 Gold Writeups của Eedi.

---

## Sprint 5 (Buổi 13–15): MCP Protocol & Autonomous Coding Agent
- **Kaggle Challenge:** *Konwinski Prize* (hoặc *The Gemma 4 Developer Agent Competition* — test nhanh trên **10–20 issues của SWE-bench Lite**)
- **Mục tiêu:** Tự cài đặt giao thức **MCP** chuẩn JSON-RPC, Context Engineering, Dynamic Tool Retrieval và bảo mật MCP.
- **Tài liệu trọng tâm:** [MCP Specification](https://modelcontextprotocol.io/specification), *SWE-agent*, *Agentless*.

### Buổi 13: Tự dựng 3 MCP Server (`stdio`)
- [ ] Đọc nhanh luồng `initialize` → `tools/list` → `tools/call` của MCP Spec.
- [ ] Code 3 MCP Server gọn nhẹ:
  1. `code-intel-mcp`: `search_code` (ripgrep), `read_lines`, `get_outline` (AST/Tree-sitter).
  2. `repo-edit-mcp`: `apply_patch`, `git_diff`, `git_reset`.
  3. `test-runner-mcp`: `run_pytest` có timeout và cắt gọn traceback.

### Buổi 14: Workflow vs. ReAct Agent + Context Engineering
- [ ] Viết **MCP Client** kết nối 3 server trên với LLM. Chạy so sánh trên 10 issues SWE-bench Lite:
  - **Kiến trúc A (Agentless Workflow):** Localize → Patch → Test (cố định).
  - **Kiến trúc B (ReAct Agent):** Tự do gọi MCP tools (tối đa 15 bước).
- [ ] Thêm **Context Compression** (nén output dài của tool) và thử nghiệm **Dynamic Tool Retrieval** (chỉ nạp top-5 tool khi có 30+ tool nhiễu).

### Buổi 15: Bảo mật MCP & Tổng kết Tracing
- [ ] Thử nghiệm **Indirect Prompt Injection** (chèn chỉ dẫn độc trong comment code) và **Tool Poisoning** (chỉ dẫn ẩn trong mô tả tool) → viết lớp guardrail/allowlist để chặn.
- [ ] Tổng kết bảng so sánh Kiến trúc A vs. B (`% Resolved`, số bước, token, phân loại lỗi).

---

## Sprint 6 (Buổi 16–18 — Capstone): RepoGraph — Trả lời Câu hỏi S4 & Hiệu chỉnh Judge
- **Dự án đích:** `RepoGraph` (`/Users/pkat/Desktop/RepoGraph`)
- **Mục tiêu chốt luận văn:**
  1. Trả lời **câu hỏi S4 chưa đo**: *"Thông tin ngữ nghĩa từ `DOC`, `HIST`, `ISSUE` có thực sự giúp cùng một Agent định vị lỗi tốt hơn chỉ dùng `AST` không?"*
  2. Hiệu chỉnh **Judge v6** (giảm tỷ lệ lỗi `25,1%` usefulness và đo độ đồng thuận với nhãn người).

### Buổi 16: Đóng gói 4 nguồn RepoGraph thành MCP Server chống rò rỉ
- [ ] Tái sử dụng code Sprint 5, xây `repograph-mcp` (`stdio`) bọc trực tiếp dữ liệu snapshot trong `RepoGraph` thành 4 nhóm tool bật/tắt độc lập:
  - `ast_tools`: `search_ast`, `get_node_code`, `get_neighbors` (`Calls / Defines / Imports / Inherits`).
  - `doc_tools`: `search_docs` (`DocChunk` + cạnh `Documents`).
  - `hist_tools`: `search_commits` (message + hunk diff, cắt chặt tổ tiên snapshot).
  - `issue_tools`: `search_past_issues` (ticket đã đóng trước `created_at` + commit liên kết).
- [ ] Gắn **LLM Reranker** (Sprint 4) + **Context Compression** (Sprint 5), chạy smoke test 10 instance (`django`, `sympy`) để xác nhận 0 leakage.

### Buổi 17: Chạy Thực nghiệm S4 (Controlled Agent Ablation)
- [ ] Chọn tập phân tầng (~100–200 instance từ `django`, `sympy`, `sphinx`, `scikit-learn` gồm cả nhóm `AST` trúng và trượt Top-10).
- [ ] Cấu hình chạy **cùng 1 Agent** (cùng model/vLLM, cùng budget bước & token) trên **5 cấu hình**:
  1. `Agent(AST)`
  2. `Agent(AST + DOC)`
  3. `Agent(AST + HIST)`
  4. `Agent(AST + ISSUE)`
  5. `Agent(AST + ALL)`
- [ ] Test chạy mượt trên 5 instance đầu, sau đó chạy batch toàn bộ tập và lưu log lên Drive.

### Buổi 18: Hiệu chỉnh Judge v6, Kiểm định Thống kê & Cập nhật Luận văn
- [ ] Gán nhãn tay nhanh ~100 phần tử bằng chứng phân tầng (`DOC` và `ISSUE`), đo **Cohen's $\kappa$** với Judge v6 và thử nghiệm **Logit-calibrated / Multi-sample Judge** (từ Sprint 2).
- [ ] Chạy bộ kiểm định chuẩn của `RepoGraph` (**McNemar**, **Bootstrap CI**, hiệu chỉnh **Holm**, **URisk/TRisk**) trên kết quả S4.
- [ ] Ghi số liệu chính thức vào `experiment_log.md` và `research_context.md` của dự án `RepoGraph`.

| Cấu hình S4 (Capstone `RepoGraph`) | Top@1 | Top@10 | MRR | MAP | Cứu ca AST trượt (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `AST` (không Agent, mốc v4-L10) | 23,9* | 54,2 | 0,331 | 0,246 | — |
| `Agent(AST)` | - | - | - | - | - |
| `Agent(AST + DOC)` | - | - | - | - | - |
| `Agent(AST + HIST)` | - | - | - | - | - |
| `Agent(AST + ISSUE)` | - | - | - | - | - |
| `Agent(AST + ALL)` | - | - | - | - | - |

---

## Checklist chuẩn bị trên Google Colab (làm 1 lần)
- [ ] Upload `kaggle.json` lên Google Drive tại `/MyDrive/.kaggle/kaggle.json`.
- [ ] Đưa folder `RepoGraph-practice/` lên Drive (`/MyDrive/RepoGraph-practice/`) hoặc GitHub để mở nhanh từ Colab.
- [ ] Quy tắc lưu Drive: dataset giải nén ra `/content/data`, chỉ lưu `folds.csv`, `.parquet`, `experiments.csv` và **LoRA adapter** lên Drive.
