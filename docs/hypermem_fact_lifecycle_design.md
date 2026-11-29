# Ghi chú Kỹ thuật: Cơ chế Quản lý Xung đột & Vòng đời Fact trong Siêu đồ thị Bộ nhớ

> **Nhóm phụ trách**: Nhóm 2 — Thiết kế cơ chế bitemporal lifecycle (`valid_from` / `valid_until` / `invalid_at` / `expired_at`) và cạnh định kiểu xuyên Episode (`supersedes` / `corrects` / `causes` / `fulfills` / `corefers` / `temporal_overlap`) tích hợp vào HyperMem.  
> **Mã nguồn Schema đã kiểm thử**: `docs/schemas/fact_lifecycle_schema.py` (Pydantic v2, đã pass unit test trên các case lỗi thực tế từ Baseline).

---

## 1. Khảo sát & So sánh các Hướng tiếp cận Hiện đại

| Hệ thống / Kiến trúc | Mô hình thời gian | Cơ chế xử lý xung đột & cập nhật | Quan hệ xuyên Episode | Ưu điểm | Hạn chế khi áp dụng trực tiếp vào HyperMem |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HyperMem gốc** *(ACL 2026)* | Đơn trục yếu: `temporal: Optional[str]` tự do; `Fact.timestamp = datetime.now()` | **Append-only** (không phát hiện trùng lặp, không đánh dấu hết hiệu lực) | Chỉ gián tiếp qua `EpisodeHyperedge` cùng Topic | Cấu trúc siêu đồ thị 3 tầng giàu ngữ cảnh | Gây lỗi nhóm **(a), (c), (d)**: 55%+ lỗi thực Baseline đến từ trùng Fact, lệch ngày và xung đột trạng thái cũ–mới |
| **Zep / Graphiti** *(Rasmussen et al., 2025)* | **Bitemporal 4 mốc** trên `EntityEdge`: Real-World (`valid_at`, `invalid_at`) + System (`created_at`, `expired_at`) | **Soft Invalidation** (không xóa lịch sử): tìm cạnh ứng viên qua hybrid search + LLM invalidation đặt `invalid_at` & `expired_at` cho cạnh cũ | Cạnh thực thể nối trực tiếp giữa các nút Entity qua nhiều Episode | Phân biệt rạch ròi *"hiện tại là gì"* vs *"tại thời điểm $t$ là gì"*; bảo toàn lịch sử 100% | Đồ thị thực thể dạng nhị nguyên (triple) làm mất cấu trúc siêu cạnh bậc cao (n-ary) của HyperMem |
| **Mem0 / Mem0g** *(Chhikara et al., 2025)* | Đơn trục (timestamp ingestion) | **4 phép toán CRUD qua LLM**: `ADD`, `UPDATE`, `DELETE`, `NOOP` trên top-$s$ ký ức tương đồng | Nối cạnh `(src, rel, dst)` trong Mem0g, xóa/thay cạnh mâu thuẫn | Giảm mạnh Fact trùng lặp (`NOOP`/`UPDATE`), giữ kho gọn | `DELETE` / ghi đè trực tiếp làm **mất dấu lịch sử**, gây sai trên câu hỏi hồi cố |
| **A-MEM** *(Xu et al., 2025)* | Timestamp tạo note | **Zettelkasten Memory Evolution**: note mới kích hoạt cập nhật ngữ cảnh/tag và tạo liên kết 2 chiều tới note cũ | Liên kết ngữ nghĩa 2 chiều giữa các note xuyên phiên | Tự thích nghi ngữ cảnh, tăng kết nối Multi-Hop | Không có trục bitemporal & trạng thái hết hiệu lực → dễ pha trộn trạng thái cũ–mới |
| **Đề xuất HyperMem-v4 (Nhóm 2)** | **Bitemporal 2 trục** (`BitemporalSpan`) + độ phân giải `granularity` + `FactStatus` | **Hybrid Mem0 + Graphiti**: Fast-path gộp trùng lặp (`cos ≥ 0.92`) + Soft Invalidation không xóa lịch sử + **Entity-Slot Scoping** | **Cạnh định kiểu có hướng xuyên Episode** (`FactRelationEdge`: 9 loại quan hệ) | Giữ nguyên siêu đồ thị 3 tầng HyperMem; giải quyết đồng thời **(a), (c), (d), (e)** | Cần thêm 1 bước đối chiếu nhẹ ở cuối Stage 2b & mở rộng 1-hop ở Stage 4 |

---

## 2. Kiểm toán Lỗ hổng Vòng đời Fact trong Mã nguồn HyperMem Hiện tại

1. **Ghi đè `timestamp = datetime.now()` ở Stage 2b** (`hypermem/extractors/fact_extractor.py#L433`): lưu thời gian máy thay vì thời điểm hội thoại.
2. **Không tách trục Thực tế ($T$) và Hệ thống ($T'$)** (`hypermem/structure.py#L45-L57`): `temporal` là chuỗi tự do → gây lỗi `Conv6 Q#66`, `Conv6 Q#10`, `Conv7 Q#71`.
3. **Thiếu `FactStatus` và `invalid_at` / `expired_at`**: không phân biệt `PLANNED`, `ACTIVE`, `COMPLETED`, `SUPERSEDED`, `RETRACTED` → gây lỗi `Conv6 Q#23`, `Conv6 Q#32`, `Conv6 Q#48`.
4. **Không có cạnh định kiểu xuyên Episode / xuyên Topic**: gây tách thực thể `Conv7 Q#45` và mất bắc cầu thời gian–không gian `Conv7 Q#77`.
5. **Cờ `temporal_enhancement = True` bị bỏ trống trong Stage 4** (`hypermem/main/stage4_hypergraph_retrieval.py#L545-L547`).

---

## 3. Schema Biểu diễn `BitemporalFactNode` & `FactRelationEdge`

Xem cài đặt Pydantic v2 hoàn chỉnh và tự kiểm thử tại `docs/schemas/fact_lifecycle_schema.py`.

### 3.1. Các trường Bitemporal (`BitemporalSpan`)
- **Real-World Time ($T$)**: `valid_from`, `valid_until`, `invalid_at`, `is_ongoing`, `granularity` (`exact_timestamp | day | week | month | year | interval | unspecified`), `raw_temporal_expr`.
- **System / Provenance Time ($T'$)**: `source_utterance_time`, `ingested_at`, `expired_at`.

### 3.2. Danh mục 9 loại Cạnh Định kiểu (`FactRelationType`)
- **Xung đột & Vòng đời**: `supersedes`, `corrects`, `cancels`, `fulfills`.
- **Bắc cầu Multi-Hop & Xuyên Episode**: `causes`, `elaborates`, `corefers`, `temporal_overlap`, `precedes`.

### 3.3. Quy trình Ghi (Write-Time Reconciliation) & Đọc (Read-Time Bitemporal Retrieval)
- **Write-time**: Trích `subject_entity` + `attribute_slot` + `BitemporalSpan` → tìm Top-5 Fact ứng viên xuyên Topic (entity-slot match hoặc cosine $\ge 0.72$) → **Fast-Path** `cos >= 0.92` gộp trùng lặp (0 LLM call) + quy tắc tự động nối `TEMPORAL_OVERLAP` (0 LLM call) → **Batched LLM Conflict Judge** chọn `ADD / MERGE_DUPLICATE / SUPERSEDE / RETRACT_AND_ADD / LINK_TYPED`.
- **Read-time (Stage 4)**: Kích hoạt `temporal_enhancement` theo 3 chế độ (`point_in_time`, `current`, `evolution`) + mở rộng 1-hop theo `fact_relations` + render thẻ `[STATUS | VALID | STATED | SUPERSEDED_BY | Relations]` cho Stage 5.

---

## 4. Lộ trình Tích hợp Vào Mã nguồn HyperMem

1. Hợp nhất schema vào `hypermem/structure.py` & `hypermem/types.py` (tương thích ngược 100%).
2. Cập nhật `hypermem/prompts/fact_prompts.py` & `hypermem/extractors/fact_extractor.py` (bổ sung slot + sửa `timestamp`).
3. Thêm `hypermem/extractors/conflict_resolver.py` chạy sau Stage 2b.
4. Kích hoạt lọc bitemporal + 1-hop expansion trong `hypermem/main/stage4_hypergraph_retrieval.py`.
