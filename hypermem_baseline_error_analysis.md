# Báo cáo Baseline HyperMem & Phân tích Lỗi Định tính (Error Analysis)

> **Phạm vi**: Nhóm 1, Nhóm 2, Nhóm 3, Nhóm 4 — Tập con 2 hội thoại dài nhất của LoCoMo-10 (**Conv 6**: James & John, `689` tin nhắn, `31` sessions; **Conv 7**: Deborah & Jolene, `681` tin nhắn, `30` sessions; tổng `1,370` tin nhắn & `341` QA, ưu tiên phân tích sâu toàn bộ **`117` câu Multi-Hop + Temporal**).

---

## 1. Bảng Số liệu Baseline Tổng hợp

### 1.1. Cấu hình thực nghiệm
- **Siêu tham số HyperMem (chuẩn bài báo ACL 2026)**: $(k^T, k^E, k^F) = (15, 25, 30)$, $\lambda = 0.5$, `aggregate_type = "sum"`, RRF ($k=60$), `output_type = "011"`, `use_reranker = false`.
- **Mô hình**: Write LLM (Stage 1–2): `gpt-4.1-mini` (OpenAI API); Embedding (Stage 3–4): local `Qwen/Qwen3-Embedding-0.6B` (`1024`-dim, `max_seq_length=2048`, CPU); Read/Answer LLM (Stage 5): `gemini-3.1-flash-lite` (102 câu) & `gemini-3-flash-preview` (15 câu đầu); Judge LLM (Stage 6): `gemini-3.1-flash-lite`.
- **Dữ liệu log đầy đủ**:
  - Log truy xuất từng tầng không cắt ngắn (`341` câu): `results/HyperMem-baseline-subset_sum_alpha0.5_RRF_fix-100-15-25-30_r011_wo-rerank_cot/detailed_retrieval_logs.json` (`47.92 MB`)
  - Ngữ cảnh truy xuất: `results/HyperMem-baseline-subset_sum_alpha0.5_RRF_fix-100-15-25-30_r011_wo-rerank_cot/search_results.json` (`16.29 MB`)
  - Câu trả lời CoT & kết quả chấm điểm (`117` câu ưu tiên): `responses_gemini.json`, `judged_gemini.json`
  - Thống kê từng stage: `stage_metrics.json`, `stage56_gemini_summary.json`

### 1.2. Chi phí Token (Ghi / Đọc) & Thời gian xử lý

| Giai đoạn | Conv 6 (`689` msgs) | Conv 7 (`681` msgs) | Tổng 2 hội thoại | Ghi chú trọng yếu |
| :--- | :---: | :---: | :---: | :--- |
| **Stage 1 (Write — Episode `should_end`)** | `931,724` tok (`752` calls, `1,334s`) → `87` ep | `928,585` tok (`740` calls, `1,272s`) → `82` ep | **1,860,309 tok** (`1,492` calls) | 22.5% tổng Write tokens |
| **Stage 2a (Write — Gom Topic)** | `2,368,958` tok (`476` calls, `4,335s`) → `34` top | `3,103,940` tok (`453` calls, `6,015s`) → `28` top | **5,472,898 tok** (`929` calls) | **66.2% tổng Write tokens** (nút thắt $O(E^2)$) |
| **Stage 2b (Write — Trích Fact)** | `453,553` tok (`69` calls, `1,933s`) → `657` fact | `475,122` tok (`59` calls, `2,518s`) → `615` fact | **928,675 tok** (`128` calls) | 11.2% tổng Write tokens |
| **Tổng Chi phí GHI (Stage 1+2)** | `3,754,235` tok (`0` link err) | `4,507,647` tok (`0` link err) | **8,261,882 tok** (`2,549` calls) | `62` Topics, `169` Episodes, `1,272` Facts |
| **Stage 3 (Index BM25 + Emb Prop, CPU)** | `778` nút (`744` cập nhật, `987s`) | `725` nút (`697` cập nhật, `868s`) | `1,503` nút (`1,855s`) | 0 API token (local CPU) |
| **Stage 4 (Retrieval `15/25/30`)** | `150` câu (`229.8s`, `1,530 ms/q`) | `191` câu (`326.2s`, `1,706 ms/q`) | `341` câu (`556.0s`, `1,629 ms/q`) | Context TB **`7,803` từ/câu** |
| **Stage 5 (Read — CoT Answer, 117 câu ưu tiên)** | — | — | **1,540,624 tok** (`13,168` tok/câu) | Multi-Hop: `558,299`; Temporal: `982,325`; TB `7,240 ms/câu` |

### 1.3. Độ chính xác & Phễu Recall Bằng chứng theo Tầng (L1 → L2 → L3)

| Nhóm câu hỏi | Số câu Stage 4 | L1 Topic All-Ev Recall | L2 Episode All-Ev Recall | L3 Fact All-Ev Recall | Stage 5+6 Accuracy (Judge) | Accuracy hiệu chỉnh *(bỏ 3 ca lỗi nhãn LoCoMo)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Hop (Cat 1) ★** | 41 | `95.1%` | `87.8%` | **`68.3%`** *(-19.5% từ L2→L3)* | **`34 / 41` (`82.93%`)** | **`35 / 41` (`85.37%`)** |
| **Temporal (Cat 2) ★** | 76 | `97.4%` | `96.1%` | `96.1%` | **`64 / 76` (`84.21%`)** | **`66 / 76` (`86.84%`)** |
| **Tổng ưu tiên (Cat 1+2)** | **117** | **`96.6%`** | **`93.2%`** | **`86.3%`** | **`98 / 117` (`83.76%`)** | **`101 / 117` (`86.32%`)** |
| Single-Hop (Cat 4) | 201 | `99.5%` | `99.0%` | `98.5%` | *(chưa chạy Stage 5)* | — |
| Open Domain (Cat 3) | 23 | `82.6%` | `73.9%` | `73.9%` | *(chưa chạy Stage 5)* | — |
| **Toàn tập 2 hội thoại (Cat 1–4)** | **341** | **`97.4%`** | **`95.3%`** | **`92.7%`** | — | — |

---

## 2. Bảng Thống kê Tỷ lệ % Nguyên nhân Gốc rễ (Error Analysis)

| Nhóm nguyên nhân gốc rễ | Số ca | % trên 19 ca `WRONG` | % trên **16 lỗi thực** của HyperMem | Phân bổ Multi-Hop / Temporal | Danh sách Case (Conv, Q#) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **(c) Fact lặp ý thiếu bổ trợ / tắc nghẽn L2→L3** | **5** | **26.3%** | **31.3%** | 4 Multi-Hop, 1 Temporal | `C6 Q#5`, `C6 Q#40`, `C7 Q#19`, `C7 Q#43`, `C7 Q#88` |
| **(a) Lỗi cắt Episode & chuẩn hóa thời gian tầng Episode** | **4** | **21.1%** | **25.0%** | 0 Multi-Hop, 4 Temporal | `C6 Q#10`, `C6 Q#59`, `C6 Q#66`, `C7 Q#71` |
| **(d) Xung đột trạng thái cũ–mới / tách thực thể** | **3** | **15.8%** | **18.8%** | 0 Multi-Hop, 3 Temporal | `C6 Q#23`, `C6 Q#32`, `C7 Q#45` |
| **(e) Lỗi suy luận của LLM** *(đủ bằng chứng trong context)* | **3** | **15.8%** | **18.8%** | 2 Multi-Hop, 1 Temporal | `C6 Q#48`, `C7 Q#20`, `C7 Q#77` |
| **(b) Mất bằng chứng do lọc sớm tầng Topic (L1 top-down)** | **1** | **5.3%** | **6.3%** | 0 Multi-Hop, 1 Temporal | `C7 Q#65` *(trên đủ 341 câu có 9 câu rớt L1)* |
| *(f) Nhiễu/sai nhãn Gold của chính bộ LoCoMo* | *3* | *15.8%* | *(loại trừ)* | *1 Multi-Hop, 2 Temporal* | `C6 Q#11`, `C6 Q#31`, `C7 Q#87` |
| **Tổng cộng** | **19** | **100.0%** | **100.0% (16 ca)** | **7 Multi-Hop, 12 Temporal** | — |

---

## 3. 10 Case Minh họa Chi tiết (Kèm Truy vết L1–L3 & Tin nhắn Gốc)

### Case 1 — Nhóm `(a)`: Lệch ngày do gối đầu Episode + chuyển múi giờ `+08:00` → UTC (`Conv6 Q#59` — Temporal)
- **Câu hỏi**: *"When did John and his gaming friends organize the charity tournament?"*
- **Gold**: `On the night of October 30 to 31, 2022` | **HyperMem trả lời**: `October 29, 2022`
- **Bằng chứng gốc `D29:1`** (`session_29 @ 12:37 am on 31 October, 2022`): *"I held a gaming tourney with my buddies last night."*
- **Truy vết gốc rễ**: Do `smart_mask_flag` gối đầu `D28:35` (`21 Oct`) sang `session_29` (`sessions=['session_28', 'session_29']`), đồng thời `stage1_memory_extraction.py` gán múi giờ `+08:00` rồi `_generate_episode_memory` chuyển về UTC (`12:37 AM 31 Oct` → `October 30, 2022 at 11:40 PM UTC`, lệch lùi 1 ngày), LLM tính `"last night"` thành **`October 29, 2022`** và đóng cứng vào toàn bộ **10/30 Fact** lọt Top-30.

### Case 2 — Nhóm `(a)`: Quy đổi thời gian tương đối sai ngay trong Stage 1 Episode (`Conv6 Q#10` — Temporal)
- **Câu hỏi**: *"When did James adopt Ned?"*
- **Gold**: `first week of April 2022` | **HyperMem trả lời**: `March 28, 2022`
- **Bằng chứng gốc `D5:1`** (`session_5 @ 9:52 am on 12 April, 2022`): *"I adopted a pup from a shelter in Stamford last week... I named it Ned."*
- **Truy vết gốc rễ**: Episode `03fd926c` trộn 2 session (`['session_4', 'session_5']`). Khi sinh `episode_description` ở Stage 1, LLM quy đổi `"last week"` thành ngày cố định sai **`March 28, 2022`**, rồi Stage 2 nhân bản vào **9 Fact** (xếp hạng `#1, #2, #3`).

### Case 3 — Nhóm `(a)`: Không giải mã `"weekend"` thành ngày lịch cụ thể (`Conv6 Q#66` — Temporal)
- **Câu hỏi**: *"When did John work with a game developer on a project?"*
- **Gold**: `November 5-6, 2022` | **HyperMem trả lời**: *"John revealed on November 7, 2022, that he had worked with a game developer..."*
- **Bằng chứng gốc `D31:2`** (`session_31 @ 8:57 pm on 7 November, 2022`, thứ Hai): *"I had a super fun weekend - I worked with a game developer on a project..."*
- **Truy vết gốc rễ**: Stage 1 bỏ qua quy đổi `"weekend"` → `November 5-6, 2022`; Stage 2 gắn cứng `temporal: "November 7, 2022"` cho tất cả 5 Fact (Fact #8 viết *"collaboration on November 7, 2022"*).

### Case 4 — Nhóm `(b)`: Lọc sớm tầng Topic cắt đứt hoàn toàn bằng chứng (`Conv7 Q#65` — Temporal)
- **Câu hỏi**: *"Which country was Jolene located in during the last week of August 2023?"*
- **Gold**: `Brazil` | **HyperMem trả lời**: *"The provided memories do not contain information specifying the country..."*
- **Bằng chứng gốc `D23:1`** (`session_23 @ 30 August, 2023`): *"Yesterday my partner and I got back from an awesome trip to Rio de Janeiro - we checked out some cool yoga classes."*
- **Truy vết gốc rễ**: Episode `1439925d` chỉ gắn duy nhất với mega-topic `topic_06` (*"Deborah's Yoga Teaching Goals and Inspiration"*, ~53k ký tự). Vì câu hỏi không có từ khóa *"yoga"* hay *"Deborah"*, `topic_06` bị loại ngoài Top-15 (`L1_rank = None`) → toàn bộ bằng chứng về Rio de Janeiro biến mất khỏi L2 & L3.

### Case 5 — Nhóm `(c)`: Fact lặp ý chiếm sạch Top-30, đẩy rớt Hop thứ 2 (`Conv6 Q#5` — Multi-Hop)
- **Câu hỏi**: *"What are John and James' favorite games?"*
- **Gold**: `John: CS:GO, James: Apex Legends` | **HyperMem trả lời**: chỉ nêu `Apex Legends`, bỏ sót `CS:GO`.
- **Truy vết gốc rễ**: Episode `1cbb8a69` (`D3:11`, `CS:GO`) lọt Top-25 (`L2_rank=13`) nhưng có **`0 Fact` trong Top-30** vì 1 episode khác chiếm 10/30 slot + 3 Fact lặp ý y hệt về `Apex Legends` (`Fact #1, #5, #6`) + loạt Fact nhiễu chứa từ `"favorite"` (*books, pizza, football*).

### Case 6 — Nhóm `(c)`: Multi-Hop 4 bằng chứng nhưng 100% Fact hop bơi/frisbee bị chìm ở L3 (`Conv6 Q#40` — Multi-Hop)
- **Câu hỏi**: *"What kind of tricks do James's pets know?"*
- **Gold**: `swimming, catching frisbees, balancing on a skateboard, sit, stay, paw, rollover` | **HyperMem trả lời**: chỉ nêu `sit, stay, paw, rollover`.
- **Truy vết gốc rễ**: Episode `8a72e39a` (`L2_rank=8`, `pro swimmer` & `catching frisbees`) có **`0 Fact` trong Top-30** do 3 episode khác chiếm tới **18/30 slot** (`7 + 6 + 5` Fact lặp ý về `sit/stay/paw/rollover`).

### Case 7 — Nhóm `(c)`: Phình cụm Topic/Episode đồng nhất làm rớt 3/5 Episode hoạt động đa dạng (`Conv7 Q#88` — Multi-Hop)
- **Câu hỏi**: *"What activities does Deborah pursue besides practicing and teaching yoga?"*
- **Gold**: `biking, going to art shows, running, organizing workshops, surfing, gardening` | **HyperMem trả lời**: thiếu 4/6 (`biking`, `art shows`, `surfing`, `gardening`).
- **Truy vết gốc rễ**: Cả 5 bằng chứng đều vượt L1 (`L1_rank = 1, 3, 5, 10`), nhưng 3/5 Episode (`D12:1`, `D15:1`, `D29:1`) bị rớt L2; `D28:11` (`surfing`, `L2_rank=8`) chỉ có 1 Fact hạng #29 lại không chứa từ `"surfing"`; 2 episode lặp ý (`23b29949` & `e162554e`) chiếm **14/30 slot Fact**.

### Case 8 — Nhóm `(d)`: Xung đột trạng thái cũ–mới giữa "công việc IT cũ" và "dream job mới" (`Conv6 Q#23` — Temporal)
- **Câu hỏi**: *"When will John start his new job?"*
- **Gold**: `In July, 2022` | **HyperMem trả lời**: *"originally planned to start in July 2022, however revealed on August 6, 2022 that he left that IT job... consequently he is no longer starting"*
- **Truy vết gốc rễ**: Context đưa đồng thời `Fact #1–2` (`June 13`: *dream job* bắt đầu `July 2022`) và `Fact #4–5–17` (`August 6`: nghỉ *IT job* đã làm 3 năm). Không có quan hệ vòng đời trạng thái nên LLM trộn 2 công việc khác nhau thành một.

### Case 9 — Nhóm `(d)`: Trạng thái chuyến đi sau (Greenland) ghi đè nhầm lịch trình ngày 12/7 (Toronto) (`Conv6 Q#32` — Temporal)
- **Câu hỏi**: *"Where was James at on July 12, 2022?"*
- **Gold**: `Toronto, Canada` | **HyperMem trả lời**: `Nuuk, Greenland`
- **Truy vết gốc rễ**: Context có `Fact #1` (`July 9`: mua vé **Toronto**, đi tối `July 11`) nhưng bị áp đảo bởi **5 Fact lặp lại** (`July 22`) về việc ghé **Nuuk, Greenland** ngày `July 21` → LLM hiểu nhầm Greenland thay thế lịch trình Toronto ngày 12/7.

### Case 10 — Nhóm `(e)`: Đủ 100% bằng chứng 2 hop nhưng LLM thất bại bắc cầu không–thời gian (`Conv7 Q#77` — Multi-Hop)
- **Câu hỏi**: *"Where did Jolene and her partner find a cool diving spot?"*
- **Gold**: `Phuket` | **HyperMem trả lời**: *"did not specify the name or the geographic location of this dive spot"*
- **Truy vết gốc rễ**: Cả 2 hop đều có trong context (`Memory 24`: *"for a few weeks in Phuket"* từ Sept 2–3; `Memory 1`: học lặn Sept 15). Nhưng `Fact #1` ghi `Location: scuba diving location unspecified` còn `Fact #15` rút gọn thành `"from September 2-3, 2023"` nên LLM không bắc cầu được Sept 15 vẫn ở Phuket.

> **Ghi nhận 3 ca nhiễu nhãn gốc của LoCoMo**: `Conv7 Q#87` (Bali thuộc Indonesia nhưng gold ghi Thailand), `Conv6 Q#31` (July 11→20 là 9 ngày nhưng gold ghi 19 ngày), `Conv6 Q#11` (`D6:7` là April 18 nhưng câu hỏi hỏi April 10).

---

## 4. Hàm ý Cải tiến Trực tiếp cho Giai đoạn Tiếp theo

| Vấn đề đo được ở Baseline | Tác động thực nghiệm | Hướng cải tiến đề xuất |
| :--- | :--- | :--- |
| **Ghi Topic $O(E^2)$ (Stage 2a)** | Chiếm **66.2%** tổng token ghi (`5.47M` tok), tạo mega-topic 53k ký tự làm hỏng L1 Recall (`Case 4`) | Giới hạn kích thước summary Topic, tách Topic lớn quá ngưỡng (`>10` episodes), pre-filter bằng embedding trước khi gọi LLM match |
| **Fact lặp ý & tắc nghẽn L2→L3 (nhóm c)** | Rớt **-19.5%** Recall trên Multi-Hop (`87.8% → 68.3%`), chiếm **31.3%** lỗi thực; context phình `7,803` từ/câu | **MMR / Diversity-aware Retrieval** (giới hạn số Fact tối đa mỗi Episode + khử trùng lặp cosine > 0.88) + nén context Stage 5 |
| **Lỗi cắt Episode & thời gian (nhóm a)** | Chiếm **25.0%** lỗi thực (4/10 lỗi Temporal); lỗi sort `session_10` trước `session_2` & lệch múi giờ UTC+8 | Sửa sort `session_key` theo số nguyên; bỏ dịch múi giờ lệch ngày ở Stage 1; chuẩn hóa tường minh biểu thức thời gian (`weekend`, `last week`, `for a few weeks`) |
| **Xung đột trạng thái cũ–mới (nhóm d)** | Chiếm **18.8%** lỗi thực (3/10 lỗi Temporal) | Bổ sung `valid_interval` (`start_date`, `end_date`, `status: planned/completed/superseded`) và đồng tham chiếu thực thể xuyên thời gian |
