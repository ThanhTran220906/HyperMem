# Báo cáo Khảo sát Mã nguồn & Sơ đồ Luồng Dữ liệu HyperMem

> **Phạm vi**: Nhóm 1, Nhóm 3 — Dựng môi trường chạy HyperMem & phân tích chuyên sâu 4 điểm cốt lõi trong mã nguồn ([HyperMem](file:///d:/UET/#lab/hypermem_improve/HyperMem)).

---

## 1. Sơ đồ Luồng Dữ liệu Tổng thể (End-to-End Pipeline)

Toàn bộ đường ống 6 giai đoạn được điều phối bởi [eval.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/eval.py) và cấu hình tập trung tại [config.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/config.py).

```mermaid
flowchart TD
    RAW["data/locomo10.json (Raw Dialogues + QA)"]
    S1["Stage 1: stage1_memory_extraction.py\nSliding Buffer + LLM should_end + Episode Memory"]
    EP["results/exp/episodes/episode_list_conv_i.json"]
    S2A["Stage 2a: TopicExtractor\nBatched LLM Match (batch=10) -> Create/Update Topic\n+ Assign Episode Role/Weight -> EpisodeHyperedge"]
    TOP["results/exp/topics/topics_conv_i.json"]
    S2B["Stage 2b: FactExtractor\nPer-Topic Fact Extraction + Fact Role/Weight\n-> FactHyperedge"]
    FAC["results/exp/facts/facts_conv_i.json"]
    S2C["Stage 2c: HypergraphExtractor\nBuild 3-Layer Hypergraph (L1-L2-L3)\n+ Validate Bidirectional Links"]
    HG["results/exp/hypergraphs/hypergraph_conv_i.json"]
    S3A["Stage 3a: BM25Okapi Index\nUnified Fact + Episode + Topic\n(NLTK Stem + Field Repetition)"]
    S3B["Stage 3b: Vector Index + Propagation\n1. Embed Nodes h_v\n2. Softmax Weighted Hyperedge h_e\n3. Update h'_v = h_v + alpha * Agg(h_e)"]
    IDX["bm25_index/*.pkl & vectors/*.pkl"]
    S4["Stage 4: stage4_hypergraph_retrieval.py\nTop-Down Coarse-to-Fine Retrieval\nL3 Topic (kT=15) -> L2 Episode (kE=25) -> L1 Fact (kF=30)\nBM25 + Dense + RRF (k=60) + Format (011)"]
    SR["results/exp/search_results.json & retrieval_logs.json"]
    S5["Stage 5: stage5_response.py\nLLM CoT Answer Generation"]
    S6["Stage 6: stage6_eval.py\nLLM-as-a-Judge (3 rounds avg)"]

    RAW --> S1 --> EP
    EP --> S2A --> TOP --> S2B --> FAC
    EP --> S2C
    TOP --> S2C
    FAC --> S2C --> HG
    HG --> S3A --> IDX
    HG --> S3B --> IDX
    HG --> S4
    IDX --> S4
    RAW --> S4
    S4 --> SR --> S5 --> S6
```

### Cấu trúc Siêu đồ thị 3 tầng ([structure.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/structure.py#L324-L647))

| Tầng | Nút (Node) | Siêu cạnh (Hyperedge) | Liên kết 2 chiều (Bidirectional Links) |
| :--- | :--- | :--- | :--- |
| **L3 (Topic)** | `TopicNode` (`title`, `summary`, `keywords`, `episode_ids`) | — | `TopicNode.episode_hyperedge_id` ↔ `EpisodeHyperedge.topic_node_id` |
| **L2 (Episode)** | `EpisodeNode` (`subject`, `summary`, `episode_description`, `original_data`) | `EpisodeHyperedge` (`relation: ep_id -> EpisodeRole`, `weights: ep_id -> [0,1]`, `coherence_score`) | `EpisodeNode.hyperedge` ↔ `EpisodeHyperedge.relation`; `EpisodeNode.fact_hyperedge_id` ↔ `FactHyperedge.episode_node_id` |
| **L1 (Fact)** | `FactNode` (`content`, `query_patterns`, `keywords`, `temporal`, `spatial`) | `FactHyperedge` (`relation: fact_id -> FactRole`, `weights: fact_id -> [0,1]`, `extraction_confidence`) | `FactNode.hyperedge` ↔ `FactHyperedge.relation` |

---

## 2. Phân tích Chi tiết 4 Điểm Cốt lõi trong Mã nguồn

### Điểm 1: Bộ đệm cắt ranh giới Episode (`should_end` & `smart_mask_flag`)

- **Tệp nguồn**:
  - [stage1_memory_extraction.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage1_memory_extraction.py#L120-L219)
  - [conv_episode_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/conv_episode_extractor.py#L168-L391)
  - [conv_prompts.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/prompts/conv_prompts.py#L2-L66)

#### Cơ chế hoạt động của bộ đệm trượt (`history_raw_data_list`)

```mermaid
flowchart TD
    IN["Tin nhan moi raw_data (idx)"]
    C1{"len(history) <= 1 ?"}
    APP1["Append raw_data vao history\n(Khong goi LLM)"]
    C2{"smart_mask=True va\nlen(history) > 5 ?"}
    M1["smart_mask_flag = True\n_detect_boundary(history[:-1], [raw_data])"]
    M0["smart_mask_flag = False\n_detect_boundary(history, [raw_data])"]
    LLM1["LLM JSON (CONV_BOUNDARY_DETECTION_PROMPT)\n-> should_end, confidence, topic_summary"]
    C3{"should_end == True ?"}
    APP2["Khong cat: history.append(raw_data)"]
    GEN["Tao Episode tu TOAN BO history\nGoi LLM lan 2 (_generate_episode_memory)\n-> subject, summary, episode_description"]
    RST{"smart_mask_flag ?"}
    R1["Reset buffer co overlap:\nhistory = [history[-1], raw_data]"]
    R0["Reset buffer khong overlap:\nhistory = [raw_data]"]
    END["Het hoi thoai: Flush phan con lai trong history\nthanh Episode cuoi cung"]

    IN --> C1
    C1 -- "Co" --> APP1
    C1 -- "Khong" --> C2
    C2 -- "Co" --> M1 --> LLM1
    C2 -- "Khong" --> M0 --> LLM1
    LLM1 --> C3
    C3 -- "False" --> APP2
    C3 -- "True" --> GEN --> RST
    RST -- "True" --> R1
    RST -- "False" --> R0
```

#### Chi tiết kỹ thuật & điểm cần lưu ý cho nhóm cải tiến
1. **Điều kiện khởi động buffer**: Khi `len(history_raw_data_list) <= 1` ([stage1_memory_extraction.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage1_memory_extraction.py#L150-L152)), tin nhắn được nạp thẳng mà không gọi LLM.
2. **Cơ chế `smart_mask_flag` (che tin nhắn cuối + gối đầu 1 tin)**:
   - Khi `len(history) > 5` (`smart_mask=True` mặc định), `ConvEpisodeExtractor.extract_episode` ([conv_episode_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/conv_episode_extractor.py#L338-L342)) chỉ truyền `history[:-1]` vào `_detect_boundary` (ẩn tin nhắn cuối cùng `history[-1]` khi so sánh với `raw_data`, nên `_calculate_time_gap` cũng tính khoảng cách thời gian giữa `history[-2]` và `raw_data`).
   - Nếu `should_end=True`, `Episode` mới vẫn chứa **đầy đủ** `history_message_dict_list` (gồm cả `history[-1]`), đồng thời buffer cho episode tiếp theo được reset thành `[history[-1], raw_data]` ([stage1_memory_extraction.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage1_memory_extraction.py#L181-L184)) — tức `history[-1]` xuất hiện gối đầu ở cả hai episode liên tiếp.
3. **2 lần gọi LLM khi cắt Episode**:
   - Lần 1: `_detect_boundary` dùng `CONV_BOUNDARY_DETECTION_PROMPT` kèm `time_gap_info` (`seconds / minutes / hours / days`) trả về JSON `{reasoning, should_end, confidence, topic_summary}`. Lưu ý trường `should_wait` không có trong prompt nên luôn mặc định `True` và bị bỏ qua ở caller.
   - Lần 2: Ngay khi `should_end=True`, `_generate_episode_memory` ([conv_episode_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/conv_episode_extractor.py#L269-L313)) gọi LLM lần nữa bằng `EPISODE_GENERATION_PROMPT` (retry tối đa 3 lần) để sinh `subject` (title), `summary`, và `episode_description` (content).
4. **Chi phí LLM**: Gọi tuần tự gần như 1 LLM call/tin nhắn trong một hội thoại (có `asyncio.gather` chạy song song giữa các hội thoại).

---

### Điểm 2: Bước gom Topic (`TopicExtractor`) & Xây dựng Siêu đồ thị

- **Tệp nguồn**:
  - [stage2_hypergraph_extraction.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage2_hypergraph_extraction.py#L412-L528)
  - [topic_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/topic_extractor.py#L255-L904)
  - [topic_prompts.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/prompts/topic_prompts.py#L5-L348)
  - [hypergraph_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/hypergraph_extractor.py#L60-L214)

#### Luồng gom Topic trực tuyến (Streaming Incremental Aggregation)

```mermaid
flowchart TD
    E0["episodes[0] (Episode dau tien)"]
    NEW0["_extract_new_topic([ep0])\n+ _build_episode_hyperedge(t0, [ep0])"]
    LOOP["Voi moi ep_i (idx = 1..N-1)"]
    BATCH["_llm_match_topics(ep_i, existing_topics)\nChia batch_size=10 -> TOPIC_MATCH_PROMPT\nTra ve matched_topic_ids (co the >= 2)"]
    CM{"matched_topic_ids rong?"}
    CREAT["_extract_new_topic([ep_i])\n+ _build_episode_hyperedge(t_new, [ep_i])"]
    UPD["Voi moi topic khop trong matched_topics:\n1. _update_existing_topic (noi summary & keywords)\n2. _build_episode_hyperedge (gan LAI role & weight\n   cho TOAN BO episode cua topic do)"]
    MAP["Cap nhat topic_map & hyperedge_map"]
    FACT["FactExtractor.extract_facts(topic, topic_episodes)\nTrich xuat Fact + gan FactRole & weight\n-> FactHyperedge theo tung episode_id"]
    HG["HypergraphExtractor.build_hypergraph()\nGop FactHyperedge neu 1 episode thuoc nhieu topic\n+ validate_bidirectional_links()"]

    E0 --> NEW0 --> MAP --> LOOP
    LOOP --> BATCH --> CM
    CM -- "Co (0 match)" --> CREAT --> MAP
    CM -- "Khong (>=1 match)" --> UPD --> MAP
    MAP --> FACT --> HG
```

#### Điểm quan trọng phát hiện trong mã nguồn
1. **Sai khác giữa docstring/flag và thực thi thực tế**:
   - Trong `stage2_hypergraph_extraction.py` ([L901](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage2_hypergraph_extraction.py#L901)), `extractor_type` được gán `TopicExtractorType.RETRIEVAL` và khởi tạo `EmbeddingProvider`, **nhưng** hàm `extract_topics_for_episodes` ([L437-L441](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage2_hypergraph_extraction.py#L437-L441)) luôn dùng `TopicExtractor(llm_provider=llm_provider, topic_match_batch_size=10)` thuần LLM matching, bỏ qua hoàn toàn `embedding_provider`!
2. **Multi-topic membership (tạo giao nhau thực sự cho siêu đồ thị)**:
   - Một episode mới được so khớp theo từng batch 10 topic hiện có (`TOPIC_MATCH_PROMPT`), sử dụng ID đơn giản `topic_1..topic_k` để tránh LLM sai UUID ([topic_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/topic_extractor.py#L754-L787)).
   - Một episode có thể khớp **nhiều topic cùng lúc** (`An episode CAN match multiple topics`). Khi đó, `EpisodeNode` tham gia nhiều `EpisodeHyperedge`, tạo ra bậc nút (node degree) > 1 — cơ sở cho bước lan truyền embedding `sum` nhấn mạnh hub node ở Stage 3.
3. **Tính lại role & weight toàn bộ topic mỗi lần cập nhật**:
   - Mỗi khi thêm 1 episode vào topic cũ, `_build_episode_hyperedge` ([topic_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/topic_extractor.py#L888-L900)) gọi `_assign_episode_roles_and_weights` để LLM gán lại `EpisodeRole` (8 loại: `initiating`, `developing`, `climax`, `concluding`, `recurring`, `background`, `key_moment`, `transition`), trọng số $w \in [0, 1]$, và `coherence_score` cho **tất cả** episode trong topic đó.
4. **Rủi ro vòng lặp vô hạn**: Các hàm `_extract_new_topic`, `_update_existing_topic`, `_assign_episode_roles_and_weights` (và tương tự trong `FactExtractor`) dùng `while True:` với phản hồi lỗi (`last_feedback`) mà không có giới hạn `max_attempts` nội bộ.
5. **Gộp `FactHyperedge`**: Vì `FactExtractor` chạy theo từng `Topic`, nếu 1 `Episode` thuộc nhiều `Topic`, [hypergraph_extractor.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/extractors/hypergraph_extractor.py#L146-L162) hợp nhất (`update`) các `relation` và `weights` vào chung một `FactHyperedge` cho episode đó.

---

### Điểm 3: Bước lan truyền Embedding $h'_v = h_v + \alpha \cdot \mathrm{Agg}(h_e)$ & Dựng chỉ mục

- **Tệp nguồn**:
  - [stage3_hypergraph_index.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage3_hypergraph_index.py#L83-L327) (BM25)
  - [stage3_hypergraph_index.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage3_hypergraph_index.py#L448-L809) (Dense Embedding & Propagation)
  - [config.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/config.py#L20-L28)

#### Công thức & triển khai chính xác từng bước

1. **Bước 1 — Mã hóa vector nút ban đầu $\mathbf{h}_v$** ([L497-L614](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage3_hypergraph_index.py#L497-L614)):
   - Ghép văn bản cho từng loại nút (không lặp từ như BM25):
     - **Fact**: `content` + `query_patterns` + `keywords` + `background` + `temporal` + `spatial` + `impact`
     - **Episode**: `subject` + `summary` + `episode_description`
     - **Topic**: `title` + `summary`
   - Gọi `EmbeddingProvider.embed(batch_texts)` với `batch_size = 256` (mô hình `Qwen3-Embedding-4B`).

2. **Bước 2 — Tính embedding siêu cạnh $\mathbf{h}_e$ bằng attention trọng số Softmax** ([L616-L680](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage3_hypergraph_index.py#L616-L680)):
   - Áp dụng độc lập cho cả `fact_hyperedges` ($\mathcal{E}^F$) và `episode_hyperedges` ($\mathcal{E}^E$):
   $$\alpha_{e,v} = \mathrm{softmax}(w_{e,v}) = \frac{\exp(w_{e,v})}{\sum_{u \in V(e)} \exp(w_{e,u})}, \qquad \mathbf{h}_e = \sum_{v \in V(e)} \alpha_{e,v} \mathbf{h}_v$$
   - Trong code: dùng `torch.softmax(torch.tensor(weights, dtype=torch.float32), dim=0).numpy()` rồi cộng có trọng số vào `edge_embedding`.

3. **Bước 3 — Lan truyền từ siêu cạnh ngược về nút $\mathbf{h}'_v$** ([L682-L729](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage3_hypergraph_index.py#L682-L729)):
   - Xây bảng kề ngược `node_to_hyperedges[(node_type, node_id)]` cho Fact và Episode.
   - Tổng hợp các siêu cạnh kề $e \in \mathcal{N}(v)$:
     - `aggregate_type == "sum"` (**mặc định trong `config.py`**): $\mathrm{Agg}(\{\mathbf{h}_e\}) = \sum_{e \in \mathcal{N}(v)} \mathbf{h}_e$ — khuếch đại các nút hub thuộc nhiều siêu cạnh.
     - `aggregate_type == "mean"`: $\mathrm{Agg}(\{\mathbf{h}_e\}) = \frac{1}{|\mathcal{N}(v)|} \sum_{e \in \mathcal{N}(v)} \mathbf{h}_e$.
   - Cập nhật nút với `alpha = ExperimentConfig.node_emb_update_weight = 0.5` (tham số $\lambda$ trong bài báo):
   $$\mathbf{h}'_v = \mathbf{h}_v + \alpha \cdot \mathrm{Agg}_{e \in \mathcal{N}(v)}(\mathbf{h}_e)$$
   - **Lưu ý quan trọng**:
     - Nút **Topic** không nằm trong `node_to_hyperedges`, do đó **embedding của Topic giữ nguyên** ($\mathbf{h}'_t = \mathbf{h}_t$). Chỉ nút **Fact** và **Episode** được lan truyền!
     - Vector $\mathbf{h}'_v$ **không được chuẩn hóa L2 khi lưu** xuống `.pkl`; chuẩn hóa L2 được thực hiện lúc truy vấn ở Stage 4.
     - Kết quả lưu ra 2 tệp: `hypergraph_embedding_index_conv_{id}.pkl` (dạng list phẳng dùng cho Stage 4) và `hypergraph_embedding_index_enhanced_conv_{id}.pkl` (dạng dict kèm embedding siêu cạnh & metadata).

4. **Chỉ mục BM25 song song** ([L83-L327](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage3_hypergraph_index.py#L83-L327)):
   - Dùng `BM25Okapi` gộp **chung 1 corpus** cho cả `fact` + `episode` + `topic`, xử lý bằng NLTK (`word_tokenize` + `PorterStemmer` + bỏ English stopwords + giữ từ chữ cái độ dài ≥ 2).
   - **Chiến lược trọng số lặp trường (Field Repetition)**:
     - Fact: `content` ×3, `query_patterns` ×2, `keywords/temporal/spatial` ×1
     - Episode: `subject` ×3, `summary` ×2, `episode_description/keywords` ×1
     - Topic: `title` ×3, `keywords` ×2, `summary` ×1

---

### Điểm 4: Đường ống Truy xuất Top-k ($k^T=15, k^E=25, k^F=30$)

- **Tệp nguồn**:
  - [stage4_hypergraph_retrieval.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage4_hypergraph_retrieval.py#L43-L1008)
  - [config.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/config.py#L30-L81)
  - [run_eval.sh](file:///d:/UET/#lab/hypermem_improve/HyperMem/scripts/run_eval.sh#L9-L15)

#### Kiến trúc truy xuất phân tầng từ trên xuống (Coarse-to-Fine Top-Down)

```mermaid
flowchart TD
    Q["Cau hoi truy van q\n(bo qua category 5 trong LoCoMo)"]
    CFG["Chon cau hinh top-k\nfix: kT=15, kE=25, kF=30\n(hoac adaptive theo detect_question_type)"]

    subgraph L1["Tang 1: Topic Retrieval (Toan bo Topic)"]
        T_BM25["BM25 (doc_type=topic, top_n)"]
        T_VEC["Cosine Sim voi h_t (top_n)"]
        T_RRF["RRF Fusion (k=60) + Optional Reranker (summary)\n-> Giu top kT = 15 Topics"]
        T_BM25 --> T_RRF
        T_VEC --> T_RRF
    end

    EXP1["Mo rong do thi con: get_connected_episodes()\nQuet episode_hyperedges co topic_node_id in top-kT"]

    subgraph L2["Tang 2: Episode Retrieval (Trong connected_episodes)"]
        E_BM25["BM25 global top (2 * top_n)\nroi loc id in connected_episodes"]
        E_VEC["Loc emb_index in connected_episodes\nroi Cosine Sim voi h'_e"]
        E_RRF["RRF Fusion (k=60) + Optional Reranker (episode_description)\n-> Giu top kE = 25 Episodes"]
        E_BM25 --> E_RRF
        E_VEC --> E_RRF
    end

    EXP2["Mo rong do thi con: get_connected_facts()\nQuet fact_hyperedges co episode_node_id in top-kE"]

    subgraph L3["Tang 3: Fact Retrieval (Trong connected_facts)"]
        F_BM25["BM25 global top (2 * top_n)\nroi loc id in connected_facts"]
        F_VEC["Loc emb_index in connected_facts\nroi Cosine Sim voi h'_f"]
        F_RRF["RRF Fusion (k=60) + Optional Reranker (content)\n-> Giu top kF = 30 Facts"]
        F_BM25 --> F_RRF
        F_VEC --> F_RRF
    end

    FMT["format_hierarchical_results(input_type='011')\nChi dua Episodes (kE) + Facts (kF) vao Context\n(Khong chen Topic vao prompt tra loi)"]

    Q --> CFG --> T_BM25
    CFG --> T_VEC
    T_RRF --> EXP1 --> E_BM25
    EXP1 --> E_VEC
    E_RRF --> EXP2 --> F_BM25
    EXP2 --> F_VEC
    F_RRF --> FMT
```

#### Công thức hợp nhất RRF & các chi tiết triển khai đáng chú ý
1. **Reciprocal Rank Fusion** ([L44-L91](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage4_hypergraph_retrieval.py#L44-L91)):
   $$\mathrm{RRF}(d) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{1}{60 + \mathrm{rank}_m(d) + 1}$$
   (với `rank` đánh số từ `0`, nên mẫu số là `60 + rank + 1`).
2. **Sai lệch tham số mặc định giữa 3 nơi (Cần lưu ý khi chạy thực nghiệm!)**:
   | Nguồn cấu hình | `initial_candidates` | `topic_top_k` ($k^T$) | `episode_top_k` ($k^E$) | `fact_top_k` ($k^F$) |
   | :--- | :---: | :---: | :---: | :---: |
   | Bài báo ACL 2026 & [README.md](file:///d:/UET/#lab/hypermem_improve/HyperMem/README.md#L131-L134) | `100` | **`15`** | **`25`** | **`30`** |
   | Mặc định trong [config.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/config.py#L35-L40) | `100` | `15` | **`20`** | `30` |
   | Mặc định trong [run_eval.sh](file:///d:/UET/#lab/hypermem_improve/HyperMem/scripts/run_eval.sh#L11-L14) | `100` | **`10`** | **`10`** | `30` |
   > Vì vậy để chạy đúng cấu hình $(k^T, k^E, k^F) = (15, 25, 30)$, **bắt buộc** set biến môi trường `HYPERMEM_TOPIC_TOP_K=15`, `HYPERMEM_EPISODE_TOP_K=25`, `HYPERMEM_FACT_TOP_K=30`.
3. **Điểm tinh tế & cơ hội tối ưu (cho Nhóm 1 / Nhóm 3 nghiên cứu cải tiến)**:
   - **Không dùng trọng số siêu cạnh lúc tính điểm retrieval**: `get_connected_episodes` và `get_connected_facts` có tính `max(weight)` nhưng `search_episodes_*` và `search_facts_*` cố tình bỏ qua trọng số này (vì trọng số đã được mã hóa vào $\mathbf{h}'_v$ qua bước lan truyền Stage 3).
   - **Hiệu ứng lọc sau (post-filtering) của BM25 ở Tầng 2 & 3**: `search_episodes_bm25` và `search_facts_bm25` lấy top `2 * top_n` trên **toàn đồ thị** rồi mới lọc theo `connected_episodes` / `connected_facts` ([L670-L685](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage4_hypergraph_retrieval.py#L670-L685), [L784-L800](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage4_hypergraph_retrieval.py#L784-L800)). Nếu tập ứng viên từ tầng trên không nằm nhiều trong top `2*k` toàn cục của BM25, nhánh BM25 sẽ bị hụt ứng viên!
   - **Gọi Embedding API lặp 3 lần/câu hỏi**: `embedding_provider.embed([query])` bị gọi lại ở cả 3 tầng (Topic, Episode, Fact) thay vì cache 1 lần cho mỗi `query`.
   - **Cờ `temporal_enhancement = True` chưa được sử dụng**: `is_temporal` được phát hiện ở [L545](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/main/stage4_hypergraph_retrieval.py#L545) nhưng không có logic xử lý tiếp theo trong `hierarchical_retrieval`.
   - **Định dạng đầu ra `011`**: Tầng Topic chỉ dùng để khoanh vùng (pruning); context đưa vào Stage 5 chỉ gồm `episodes` (`episode_description` + `timestamp`) và `facts` (`content` + `temporal` + `spatial`).

---

## 3. Lưu ý Kỹ thuật khi Dựng Môi trường & Chạy Thật

1. **Lỗi thiếu hậu tố `/embeddings` trong `config.py`**:
   - [embedding_provider.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/llm/embedding_provider.py#L62-L66) gửi `POST` trực tiếp tới `self.base_url`.
   - Tuy nhiên [config.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/config.py#L26) để mặc định `http://localhost:11810/v1` (thiếu `/embeddings`). Cần đặt rõ `EMBEDDING_BASE_URL=http://localhost:11810/v1/embeddings` trong `.env`.
2. **Ràng buộc tên mô hình `Qwen3` trong `EmbeddingProvider` & `RerankerProvider`**:
   - [embedding_provider.py](file:///d:/UET/#lab/hypermem_improve/HyperMem/hypermem/llm/embedding_provider.py#L55-L56) kiểm tra cứng `if 'Qwen3' not in self.model_name: raise ValueError(...)` và chưa gửi header `Authorization`. Nếu nhóm muốn dùng OpenAI/OpenRouter embedding API hoặc mô hình embedding khác trên máy cá nhân (GPU RTX 4060 8GB VRAM không đủ chạy `Qwen3-Embedding-4B` FP16 qua vLLM 4-GPU như script gốc), cần mở rộng nhẹ `EmbeddingProvider` (hoặc chạy server local `Qwen3-Embedding-0.6B` / quantized 4-bit).
3. **Dữ liệu LoCoMo**: Thư mục `HyperMem/data/` chưa có sẵn `locomo10.json` — cần tải bộ dữ liệu LoCoMo-10 đặt vào `HyperMem/data/locomo10.json` trước khi chạy `eval.py`.

---

## 4. Kết quả Dựng Môi trường & Kiểm thử Xác minh

| Hạng mục | Trạng thái | Chi tiết |
| :--- | :---: | :--- |
| Môi trường ảo Python | ✅ Thành công | `HyperMem/.venv` (CPython 3.11.9, tạo bằng `uv`) |
| 80 gói phụ thuộc ([requirements.txt](file:///d:/UET/#lab/hypermem_improve/HyperMem/requirements.txt)) | ✅ Thành công | `torch 2.15.0`, `transformers 5.24.1`, `sentence-transformers 6.3.0`, `openai 3.60.0`, `rank-bm25 0.2.2`, `nltk 3.10.4`, `pydantic 2.14.4`, `json-repair 0.64.9`, ... |
| Tài nguyên NLTK | ✅ Thành công | Đã tải `punkt`, `punkt_tab`, `stopwords`, `wordnet` vào `HyperMem/.venv/nltk_data` |
| File mẫu cấu hình API | ✅ Đã tạo | [.env.example](file:///d:/UET/#lab/hypermem_improve/HyperMem/.env.example) (đã cấu hình sẵn $k^T=15, k^E=25, k^F=30$ và hậu tố `/v1/embeddings`) |
| CLI pipeline (`eval.py --list`) | ✅ Exit code 0 | Liệt kê đủ 6 stage (`stage1`..`stage6`) |
| Kiểm thử End-to-End 4 điểm cốt lõi ([verify_hypermem_env.py](file:///d:/UET/#lab/hypermem_improve/verify_hypermem_env.py)) | ✅ Exit code 0 | • **Core 1 (`should_end`)**: Tách 7 tin nhắn → 3 episodes<br>• **Core 2 (`TopicExtractor` + `HypergraphExtractor`)**: Gom 3 episodes → 2 topics (có kiểm chứng nhánh merge topic cũ), dựng siêu đồ thị `{'facts': 3, 'fact_hyperedges': 3, 'episodes': 3, 'episode_hyperedges': 2, 'topics': 2}`, `link_errors=0`<br>• **Core 3 (Lan truyền Embedding)**: `alpha=0.5`, `aggregate_type='sum'`, `num_nodes=8`, `num_hyperedges=5`, `num_updated_nodes=6` (chỉ Episode + Fact được cập nhật, 2 Topic giữ nguyên)<br>• **Core 4 (Truy xuất Top-k RRF)**: Cấu hình `fix-100-15-25-30`, `output_type='011'`, truy xuất chính xác top fact `"Alice ran 10km in Central Park to train for the April marathon."` |
