# Khảo sát Kỹ thuật & Bảng So sánh (Comparison Matrix): Quản trị Thread, Truy xuất Bổ trợ Liên chủ đề & Kiểm tra Độ đầy đủ Ngữ cảnh

> **Nhóm phụ trách**: Nhóm 1, Nhóm 3 — Bám sát số liệu chẩn đoán thực nghiệm từ Baseline HyperMem trên Conv 6 & Conv 7 (`hypermem_baseline_error_analysis.md`) và đồng bộ với Schema Bitemporal của Nhóm 2 (`docs/hypermem_fact_lifecycle_design.md`).

---

## 0. Bằng chứng Định lượng từ Baseline (Conv 6 & Conv 7)

| Nút thắt đo được | Số liệu thực nghiệm trên Conv 6 & Conv 7 | Hậu quả trực tiếp |
| :--- | :--- | :--- |
| **1. Phình & phân mảnh Thread/Topic ở pha ghi** | Stage 2a tốn **5,472,898 tokens (66.2% tổng Write)**; **9 mega-topic (`>10` ep)** phình tới **27–30 episodes** (`26.8k` ký tự); **35/62 topic (56.5%)** bị phân mảnh thành **singleton (1 ep)** | Chi phí ghi $O(E^2)$; mega-topic nuốt nhầm episode gây lỗi lọc sớm L1 (`Conv7 Q#65`) |
| **2. Trùng lặp Fact & mất cầu nối liên chủ đề** | **`25.1%` (Conv 6) – `40.4%` (Conv 7)** Fact Top-30 là bản sao ($\cos \ge 0.88$); **3 episode đầu chiếm `57.4%`** slot Fact; Recall Multi-Hop rớt **`87.8%` (L2) → `68.3%` (L3)** (`-19.5%`) | Chiếm **31.3%** lỗi thực Baseline (nhóm `c`); bỏ lỡ cầu nối liên chủ đề (`C7 Q#65`, `C7 Q#77`) |
| **3. Ngữ cảnh đọc cố định, phình nhưng thiếu tự kiểm chứng** | Mọi câu hỏi nạp cố định `kE=25, kF=30` → **`7,803` từ/câu (~`13,168` Read tokens/câu)** | Lãng phí token Đọc trên Single-Hop dễ (`99%` Recall); không phát hiện thiếu hop trên câu khó |

---

## 1. Comparison Matrix 1 — Quản trị Thread nhẹ ở Pha Ghi (`Split / Merge / Prune`)

| Phương án | Cơ chế lõi | Giảm LLM Calls | Giảm Write Tokens | Chống Mega-Topic | Chống Singleton | Độ phức tạp | Khả thi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T0. Baseline** | LLM mỗi tin nhắn S1; batch-10 toàn bộ Topic S2a + summary không giới hạn + re-score toàn bộ | `0%` | `0%` | ❌ *(max 30 ep)* | ❌ *(56.5%)* | Có sẵn | — |
| **T1. Dual-Signal Boundary Gate (S1)** | Chỉ gọi `should_end` khi time-gap $\ge 15$p hoặc $\cos < \tau_{\text{seg}}$; sửa sort `session_key` số nguyên | **-60% → -75% (S1)** | **-15% → -18%** | ⚪ | ⚪ | **Thấp** | ⭐⭐⭐⭐⭐ |
| **T2. Centroid Pre-Filter + Rolling Summary (S2a)** | Vector tâm $\boldsymbol{\mu}_T$; chỉ đưa Top-3 thread ($\cos \ge 0.55$) vào LLM match; auto-attach ($\ge 0.85$); summary $\le 350$ từ; chấm trọng số gia tăng | **-65% → -80% (S2a)** | **-55% → -68%** | 🟡 | 🟡 | **Thấp–TB** | ⭐⭐⭐⭐⭐ |
| **T3. Lifecycle Governance (`Split/Merge/Prune`)** | **Split** khi $|E|>10$ hoặc coherence $<0.55$; **Merge** 2 thread nhỏ ($\cos \ge 0.80$); **Prune** episode trọng số $w < 0.30$ | **-5% → -10%** | **-10% → -15%** | ✅ **Rất tốt** | ✅ **Rất tốt** | **Trung bình** | ⭐⭐⭐⭐⭐ |
| **T4. Pure Unsupervised Clustering** | HDBSCAN/Leiden thuần 0 LLM | -95% | -70% | ✅ | 🟡 | Trung bình | ⭐⭐⭐ |

**Chọn**: **`T1 + T2 + T3`** — giảm ~65–75% Write tokens (`8.26M` → `~2.2M`) và chặn hoàn toàn mega-topic.

---

## 2. Comparison Matrix 2 — Truy xuất Bổ trợ & Cầu nối Liên chủ đề

| Phương án | Cơ chế lõi | Tăng Multi-Hop L3 Recall (`68.3%`) | Giảm trùng lặp (`33%`) | Cứu lỗi mất L1 Topic | Chi phí API / Latency | Độ phức tạp | Khả thi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0. Baseline** | Top-down RRF `15/25/30` độc lập | ❌ | ❌ | ❌ | 0 API / `1,629ms` | Có sẵn | — |
| **R1. MMR + Quota Cap ($m=3$)** | $\lambda \tilde{s}_{\text{RRF}} - (1-\lambda)\max\cos$ ($\lambda=0.7$), trần $\le 3$ Fact/Episode, lọc hard-dup $\ge 0.90$ | ✅ **+12% → +18%** | ✅ **< 5% dup** | ❌ | **0 API / +5 ms** | **Rất thấp** | ⭐⭐⭐⭐⭐ |
| **R2. Submodular Facility Location** | Tối ưu tham lam coverage $F(S)$ (bảo đảm $1-1/e$) | ✅ **Rất cao** | ✅ **Rất cao** | ❌ | **0 API / +20 ms** | Trung bình | ⭐⭐⭐⭐ |
| **R3. Conditional Sub-Intent Decomposition** | Tách $q \to \{q_1, \dots, q_r\}$ chỉ cho câu Multi-Hop/List/Comparison | ✅ **Rất cao** | 🟡 *(kèm R1)* | ✅ **Cao** | +1 small LLM (~25% QA) / +1.2s | Thấp–TB | ⭐⭐⭐⭐⭐ |
| **R4. Global Rescue Bypass** | Dành `r_E=5`, `r_F=6` slot từ tìm kiếm toàn cục bỏ qua L1 pruning | ✅ TB–Cao | ⚪ *(kèm R1)* | ✅ **Rất cao** | **0 API / +10 ms** | **Rất thấp** | ⭐⭐⭐⭐⭐ |
| **R5. Hypergraph PPR + Typed 1-Hop** | PPR kiểu HippoRAG 2 trên ma trận liên thuộc lưỡng phân + Hub Episodes + cạnh `FactRelationEdge` (Nhóm 2) | ✅ **Rất cao** | ⚪ *(kèm R1)* | ✅ **Cao** | **0 API / +20 ms** | Trung bình | ⭐⭐⭐⭐⭐ |

**Chọn**: **`R1 + R4 + R5`** (lõi 0-API cho mọi câu) + **`R3`** có điều kiện (câu phức hợp hoặc khi Trụ cột 3 kích hoạt leo thang) + cache 1× `query_vec`.

---

## 3. Comparison Matrix 3 — Kiểm tra Độ đầy đủ Ngữ cảnh Thích nghi (`Adaptive Sufficiency Check`)

| Phương án | Cơ chế lõi | Tiết kiệm Read Tokens | Tăng Recall/Acc câu khó | Chi phí thêm | Độ trễ thêm | Khả thi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **S0. Baseline** | Cố định `kE=25, kF=30` (`~13.2k` tok/câu) | ❌ `0%` | ❌ | 0 | `0 ms` | — |
| **S1. Zero-LLM Heuristic Gate** | Pass 1 `kE=10, kF=15`; kiểm tra entity coverage + top-1 sim + margin + mốc ngày | ✅ **-50% → -60%** | 🟡 TB | **0 API** | **+3 ms** | ⭐⭐⭐⭐ |
| **S2. CRAG Cross-Encoder** | Reranker/NLI phân loại `Correct/Ambiguous/Incorrect` | ✅ -40% | ✅ Cao | Cần model 4B/NLI | +2–5s (CPU) | ⭐⭐⭐ |
| **S3. Full LLM Sufficient-Context** | Gọi LLM kiểm tra đủ ngữ cảnh trên 100% câu | 🟡 TB | ✅ Rất cao | +1 LLM call / 100% QA | +2–3s / mọi câu | ⭐⭐⭐ |
| **S4. Hybrid Two-Stage Gate** *(S1 → Selective 600-tok Fact Judge)* | Pass 1 `kE=10, kF=15` + S1 pass nhanh ~60% Single-Hop; chỉ ~40% câu khó gọi LLM **trên đúng 15 Fact (~600 tok)** để duyệt `SUFFICIENT` hoặc sinh `gap_queries` (tối đa 1 vòng) | ✅ **-45% → -55%** | ✅ **Rất cao** | **~0.35 small call (~600 tok)** | **+0.4s TB** | ⭐⭐⭐⭐⭐ |

**Chọn**: **`S4 (Hybrid Two-Stage Adaptive Sufficiency Gate)`**.

---

## 4. Tóm tắt Phân công Triển khai

- **Nhóm 1**: `T1 + T2 + T3` (Dual-Signal Stage 1 + Centroid Top-3 + Rolling Summary + `Split/Merge/Prune` ở `stage1_memory_extraction.py`, `topic_extractor.py`, `stage2_hypergraph_extraction.py`).
- **Nhóm 2**: Schema Bitemporal + `conflict_resolver.py` + `FactRelationEdge` (`docs/hypermem_fact_lifecycle_design.md`).
- **Nhóm 3**: `R1 (MMR + Cap m=3) + R4 (Global Rescue) + R5 (Hypergraph PPR + Typed 1-Hop)` + `S4 (Adaptive Sufficiency Gate)` + cache `query_vec` ở `stage4_hypergraph_retrieval.py` & `stage5_response.py`.
