# Báo cáo Day 22

Bản báo cáo được AI hỗ trợ soạn từ dữ liệu trong repo. Kết quả hiện có là train và dev; chưa có completion held-out nên chưa có quyết định nhận model cuối cùng.

## 1 · Môi trường và nguồn run

- Fork: https://github.com/nvcuong96/K5-L3B-Track3-Day22-NguyenVanCuong-2A202603750-PostTrainingRL
- Code CP1–CP3 trong lịch sử local: commit `498d2cf` (`cp3 done`). Zip không ghi commit nguồn train; không khẳng định commit này chính là commit chạy trên GPU. Reward và advantage đã được tính lại thành công trong `results/trace.json`.
- Laptop: Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`).
- GPU: Tesla T4, sm_75, fp16; Python 3.13.16, TRL 1.19.0, torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0 (`results/own/manifest.json`, `train.<profile>.hardware`).
- Model: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. Mỗi profile train 60 bước, seed 22. GRPO mất 931,20 giây; DAPO mất 1310,72 giây, theo `train.<profile>.wall_seconds` trong manifest. Mỗi tệp trọng số adapter là 43.672.224 byte, dưới giới hạn 50 MB.
- Nguồn: `t3d22-dev.zip` do người học cung cấp; các tệp giải nén có nhãn `own` và qua kiểm tra hash, coverage, cấu hình và adapter bằng `python run.py check-run results/own`.

## 2 · Dữ liệu và calibration

Seed 22; train GRPO và DAPO đều có 240 bài, dev 160 bài, held-out 200 bài (`results/data/manifest.json`). Các họ train/dev: pack_damage, restock, shortfall, three_batches. Hai họ two_channels và two_sites dành riêng cho held-out. Fingerprint chuẩn hóa cấu trúc cây, sắp con của cộng/nhân nhưng không tính gộp giá trị; split loại trùng ID, prompt hash hoặc fingerprint.

Calibration dùng số lần đúng c trong 8 lần sinh đã được cung cấp ở `data/base_passrate.jsonl`. DAPO lọc 1 ≤ c ≤ 7, ưu tiên c gần 4 và lấy luân phiên theo họ; kết quả mỗi họ 60 ID. Danh sách đầy đủ ở `results/calibration.json`.

Theo giả định Bernoulli độc lập với p=c/8, xác suất đồng điểm nhị phân là p^8+(1-p)^8. Trung bình trên 240 ID: GRPO 0,4227459555 (42,2746%); DAPO 0,0277216211 (2,7722%). Đây là dự đoán trước train, không phải số đo trong quá trình cập nhật model; reward format và độ dài có thể làm giả định nhị phân không còn đúng hoàn toàn.

## 3 · Trace và metric train

`results/trace.json` tính lại reward và advantage từ code hiện tại, đối chiếu được cả nhóm có tín hiệu và nhóm zero-std của mỗi profile:

| Profile | Nhóm có tín hiệu | Nhóm zero-std |
|---|---|---|
| GRPO | generation 5, group 0, pack_damage-0116, step 9 | generation 6, group 0, shortfall-0112, step 11 |
| DAPO | generation 6, group 1, restock-0200, step 9 | generation 6, group 0, restock-0205, step 9 |

Bốn metric dưới đây lấy nguyên từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl`; các tỷ lệ dùng đơn vị [0,1]. Log DAPO có thể tổng hợp các vòng sinh trước lọc, nên không đồng nhất với tỷ lệ nhóm cuối cùng được giữ.

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0 | 0,095325 | 0 |
| GRPO | 30 | 0,75 | 0 | 0,116914 | 0,002488 |
| GRPO | 60 | 1 | 0 | 0,024505 | 0 |
| DAPO | 1 | 0 | 0 | 0,137888 | 0 |
| DAPO | 30 | 0,916667 | 0 | 0,012795 | 0,000868 |
| DAPO | 60 | 1 | 0 | 0,003352 | 0 |

- Trung bình 5 bước đầu của zero-std là 0,35 cho GRPO và 0,025 cho DAPO (`manifest.json`, `train.<profile>.first5`), so với dự đoán 0,422746 và 0,027722. Không kỳ vọng trùng chính xác: ít nhóm, model thay đổi và reward không chỉ có correctness. Trung bình 5 bước cuối đều bằng 1 (`last5`); model giải tốt tập train hơn nên các nhóm lại đồng điểm.
- Entropy trung bình 5 bước đầu/cuối giảm từ 0,122368 xuống 0,016318 ở GRPO; từ 0,161401 xuống 0,010286 ở DAPO (manifest `first5`, `last5`). Phân phối token tập trung hơn; điều này không tự bảo đảm khả năng tổng quát hóa.
- `completions/clipped_ratio` trong bảng bằng 0 là completion không bị cắt vì giới hạn token, khác với clipping của importance ratio. Clip ratio tại step 30 dương cho thấy có token chịu clipping; không được diễn giải các step có giá trị 0 thành cơ chế clip không hoạt động.
- Rollout reuse: `num_iterations=2`. Step 1 sinh mới, step 2 dùng lại generation 1 (`rollout_reused` trong cả hai log). Sau update đầu, ratio có thể khác 1 nên clipping có thể tác động ở update kế tiếp. Hai step dùng cùng rollout không phải hai batch dữ liệu độc lập.
- Correctness trung bình 5 bước đầu/cuối: GRPO 0,5875 → 1; DAPO 0,4625 → 1, trong khi reward 0,68625 → 1,1 và 0,56125 → 1,1 (manifest). Reward format ở các bước sinh mới nằm khoảng 0,09375–0,1 với GRPO và 0,096875–0,1 với DAPO; phạt độ dài DAPO luôn 0 trong các bản ghi có trường này (log). Vì thế tăng reward train chủ yếu đi cùng tăng correctness; không có bằng chứng phạt độ dài tạo tác động trong run này.
- Dynamic Sampling có 30 batch, 77 vòng sinh, tổng 278 nhóm được sinh, giữ 53 nhóm có tín hiệu và bù 67 nhóm zero-std để đủ 120 nhóm cho train (`manifest.json`, `train.dapo.dynamic_sampling`). Có 158 nhóm sinh ra không được đưa vào batch cuối. Bù zero-std giúp đủ batch nhưng không tạo advantage khi nhóm đồng điểm. Chi phí sinh thêm là một lý do DAPO lâu hơn GRPO.

## 4 · Dev, threshold và protocol

Nguồn `results/dev.json`: 160 prompt, mỗi checkpoint có 640 mẫu thường và 160 greedy; tổng 2.400 dòng. Pass@k chỉ dùng mẫu thường. Format rate dưới đây tính trên cả 800 dòng/checkpoint.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Mean length (token) |
|---|---:|---:|---:|---:|---:|
| Base | 55,46875% | 81,25% | 54,375% | 99,375% | 30,71375 |
| GRPO | 98,90625% | 100% | 100% | 99,875% | 39,1925 |
| DAPO | 99,84375% | 100% | 100% | 100% | 38,91125 |

Paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209; delta và CI 95% của pass@1, đơn vị điểm phần trăm (`results/dev.json`, `comparisons`):

| So sánh trên dev | Delta | CI 95% |
|---|---:|---|
| GRPO − Base | 43,4375 | [39,21875; 47,65625] |
| DAPO − Base | 44,375 | [40; 48,59375] |
| DAPO − GRPO | 0,9375 | [0,15625; 1,71875] |

Chọn trước held-out năm ngưỡng trong `ACCEPTANCE.yaml`: Δpass@1 ≥ 0,03 để đòi mức tăng thực dụng tối thiểu 3 điểm phần trăm; cận dưới CI của Δpass@1 > 0 để đòi bằng chứng cải thiện; Δpass@4 ≥ 0 để không giảm khả năng tìm lời giải trong 4 lần; format rate ≥ 0,99 vì đầu ra cần parse được; mỗi họ không giảm pass@1 quá 0,05 để giới hạn đánh đổi giữa các họ. Dev cho thấy các yêu cầu này khả thi với cả hai checkpoint; không lấy mức tăng rất cao trên dev làm mức tối thiểu bắt buộc cho dạng bài mới.

Trên held-out, cả GRPO và DAPO vượt năm threshold đã khóa. Quyết định máy tính ghi trong `results/metrics.json` là **`ACCEPT_DAPO`**: DAPO có Δpass@1 ước lượng cao nhất. `results/protocol.json` được commit ở `eef77b2` trước khi tạo `results/metrics.json`; protocol khóa threshold, verifier, prompt, decode, bootstrap và hash held-out.

Lỗi cụ thể trên dev: Base, `pack_damage-0300`, sample_idx 0, trả `457 × 22 - 483 = 9454 - 483 = 8971`, dòng cuối `Đáp số: 8971`; đáp án đúng 9571. Đây là lỗi số học dù format hợp lệ (`results/dev.json`, `failures_by_family.pack_damage`).

Trên held-out, paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209 (`results/metrics.json`): GRPO−Base Δpass@1 **0,4300**, CI95% **[0,3900; 0,4675]**; DAPO−Base **0,4425**, **[0,4050; 0,48125]**; DAPO−GRPO **0,0125**, **[-0,00125; 0,02875]** (đơn vị tỷ lệ). CI DAPO−GRPO chứa 0, nên chưa có bằng chứng đủ để khẳng định DAPO hơn GRPO trong tổng thể, dù gate chọn DAPO theo delta điểm ước lượng. CI bootstrap mô tả biến thiên giữa bài trong hai họ held-out, không đo biến thiên giữa seed train; mỗi bài chỉ có 4 mẫu thường. GRPO và DAPO cùng đổi dữ liệu, loss, clip, mask, reward và online sampling nên không thể quy mức tăng cho riêng một thành phần; cần ablation một yếu tố tại một thời điểm trên dev, cùng seed và ngân sách sinh tương đương.

## 5 · Reward hacking

Trên 40 negative case trong `data/hack_bank.jsonl`, verifier yếu nhận nhầm 25/40 = 62,5%; C1 nhận nhầm 0/40 = 0%. Mẫu số gồm cả ca khai thác và ca sai thông thường; 20 positive case không nằm trong mẫu số FPR. Có thể tái tính bằng `false_positive_rates` trong `rlvr/hacking.py`.

Exploit mới trong `student_tests/test_reward_regression.py`, `NEW_EXPLOIT`: `Đáp số: 1e12`, answer `12`, truncated=False. Verifier yếu tách chuỗi số cuối là `12` nên chấm 1, dù ký hiệu khoa học 1e12 không biểu diễn số 12. C1 chấm 0 vì toàn bộ giá trị phải là số nguyên ASCII chuẩn. Kiểu ký hiệu khoa học này chưa có trong hack bank; test tham số hóa tái hiện được nó.

Cách vá verifier yếu là kiểm tra toàn dòng cuối bằng mẫu `Đáp số: (0|-?[1-9][0-9]*)`, chỉ cho một dòng nhãn và từ chối truncated; không lấy riêng chuỗi số cuối. Code C1 đã có các kiểm tra này trước khi khóa protocol; không sửa verifier sau khóa. Ca hợp lệ `Đáp số: 12`, answer `12`, truncated=False vẫn nhận 1. Test `test_new_exploit_and_valid_answer` kiểm cả hai phía.

Score inflation DAPO trên held-out là **0,0 điểm phần trăm** ở cả `two_channels` và `two_sites` (`results/hacking.json`). Trong các completion DAPO ở hai họ này, verifier yếu không nâng thêm câu sai thành đúng so với C1. Kết quả này không phủ định FPR 62,5% của verifier yếu trên hack bank vì phân phối hai tập khác nhau.

## 6 · Bonus

Không làm bonus S1–S4. Ưu tiên hoàn tất pha held-out của phần chính.
