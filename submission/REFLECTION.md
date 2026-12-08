# Phản tư (reflection) Day 22

Bản nháp có AI hỗ trợ, cần người học đọc, kiểm lại và giải thích được trước khi nộp. Các kết quả thực nghiệm dưới đây là dev hoặc train, chưa phải held-out.

## 1 · Zero-std và gradient

Với p̂=0,95 và G=8, xác suất toàn đúng hoặc toàn sai là 0,95^8+0,05^8 = 0,6634204313, khoảng 66,342%. Khi reward đồng điểm, advantage theo nhóm bằng 0; với beta=0, đóng góp gradient của policy objective từ nhóm đó bằng 0. Điều này không có nghĩa optimizer không thể đổi tham số do momentum từ bước trước.

Ở run hiện có, trung bình 5 bước đầu `frac_reward_zero_std` là GRPO 0,35, DAPO 0,025; 5 bước cuối đều 1 (`results/own/manifest.json`, `train.<profile>.first5/last5`). Các giá trị này dùng nhiều bài và model đang đổi, không phải thí nghiệm cố định p=0,95.

## 2 · Format hay tính đúng

Trên 640 mẫu thường/checkpoint của `results/own/dev.jsonl`, định dạng được xác định bằng `parse_final_line`, tính đúng bằng `verify_final_line` có truyền truncated:

| Checkpoint | Đạt format | Đúng và đạt format | P(đúng \| đạt C1) |
|---|---:|---:|---:|
| Base | 635/640 | 355 | 355/635 = 55,9055% |
| GRPO | 639/640 | 633 | 633/639 = 99,0610% |
| DAPO | 640/640 | 639 | 639/640 = 99,84375% |

Format đã gần hoàn hảo ở Base; accuracy có điều kiện tăng mạnh sau train, phù hợp với cải thiện tính đúng nhiều hơn sửa format. Đây là mô tả run, chưa phải bằng chứng nhân quả về một thành phần DAPO. Phạt độ dài DAPO bằng 0 ở các bản ghi train có trường này (`results/own/dapo_log.jsonl`).

## 3 · Xếp hạng theo pass@1 và pass@4

Pass@1 ưu tiên xác suất đúng của một lần sinh; pass@4 đo cơ hội ít nhất một đáp án đúng trong bốn lần. Model có phân phối đa dạng hơn có thể kém pass@1 nhưng tốt hơn pass@4 nếu sự đa dạng mở ra lời giải đúng cho nhiều bài. Entropy cao không tự động bảo đảm điều đó; còn phụ thuộc xác suất đúng từng bài và tính phụ thuộc của các lần sinh.

Trên dev (`results/dev.json`), DAPO có pass@1 99,84375% cao hơn GRPO 98,90625%, nhưng cả hai pass@4 bằng 100%, nên thứ hạng thành hòa. Trên held-out (`results/metrics.json`), pass@1 DAPO 97,50% và GRPO 96,25%; pass@4 lần lượt 99,50% và 99,00%, thứ tự điểm ước lượng giữ nguyên. Entropy 5 bước cuối train trung bình DAPO 0,010286 và GRPO 0,016318 (manifest); không dùng entropy train này như phép đo entropy dev/held-out.

## 4 · CI và cỡ mẫu

CI 95% của Δpass@1 DAPO−GRPO trên **dev 160 bài** là [0,0015625; 0,0171875], không chứa 0; delta 0,009375 (`results/dev.json`, `comparisons.dapo_minus_grpo`). Trên held-out 200 bài, delta là 0,0125 và CI **[-0,00125; 0,02875]**, có chứa 0. DAPO−Base có delta 0,4425, CI [0,405; 0,48125] (`results/metrics.json`). Theo protocol đã khóa, quyết định là `ACCEPT_DAPO`; tuy vậy, CI giữa DAPO và GRPO chưa chứng minh chắc chắn DAPO hơn GRPO.

Để ước lượng sơ bộ với 200 bài Bernoulli độc lập, một accuracy có SE=sqrt(p(1-p)/200), tối đa 0,03536 khi p=0,5. Chênh lệch hai accuracy độc lập có SE tối đa sqrt(0,5/200)=0,05. Thiết kế ghép cặp của lab phải dùng SE=s_d/sqrt(200) với d là chênh lệch điểm từng bài; covariance có thể làm SE nhỏ hơn, nên 0,05 chỉ là kịch bản minh họa độc lập, không phải SE thực đo của lab.

Nếu chỉ cần biên CI 95% ±0,03 cho một accuracy, giả định p=0,5 cho n≈1,96²×0,25/0,03²≈1068 bài. Nếu muốn phát hiện chênh lệch 0,03 giữa hai tỷ lệ độc lập quanh 0,5, kiểm định hai phía alpha=0,05, power=80%, cần khoảng 2×(1,96+0,84)²×0,25/0,03²≈4356 bài mỗi model. Với thiết kế paired, phải ước lượng Var(d) từ pilot rồi dùng n≈(1,96+0,84)² Var(d)/0,03². Các xấp xỉ bỏ qua cấu trúc họ và sai số do ít completion; cần thiết kế lại nếu muốn suy rộng sang họ mới.

## 5 · Kết luận và đối chứng

Chỉ có thể nói toàn bộ pipeline sau train cải thiện dev so với Base trong run này. Chênh lệch DAPO−GRPO không cho phép kết luận riêng Clip-Higher hay Dynamic Sampling gây cải thiện vì nhiều yếu tố đổi đồng thời.

Đối chứng tiếp theo trên dev: giữ nguyên 240 ID, seed, reward, optimizer, mask và ngân sách, chỉ đổi epsilon_high từ 0,2 sang 0,28; lặp nhiều seed, so pass@1 paired, entropy và clip ratio. Với Dynamic Sampling, cần báo cả số nhóm bị loại/bù và tổng token sinh để so chi phí công bằng. Run hiện tại sinh 278 nhóm DAPO, giữ 53 và bù 67 để ghép 120 nhóm (`manifest.json`, `train.dapo.dynamic_sampling`).

## 6 · Khi verifier yếu điều khiển train

Theo dõi FPR, chênh lệch điểm giữa weak/C1, correctness C1 trên dev, format/truncation và mẫu completion cụ thể. Weak reward tăng mà C1 không tăng hoặc score inflation tăng là dấu hiệu reward hacking. Hack bank hiện có FPR weak 25/40, C1 0/40 (`data/hack_bank.jsonl`, `rlvr.hacking.false_positive_rates`); chưa train đối chứng weak nên không khẳng định run đã khai thác verifier. Reward train tăng còn có thể do format, bài dễ hoặc overfit; cần đánh giá độc lập và xem raw completion.

## 7 · Chọn RLVR, SFT hay DPO

- RLVR: bài có đáp án kiểm chứng bằng chương trình, như số học tồn kho hoặc code có unit test; tín hiệu là kết quả verifier đáng tin cậy. Cần kiểm tra khả năng verifier bị khai thác.
- SFT: có ví dụ đầu vào/đầu ra tốt, cần học tác vụ hoặc định dạng mới; tín hiệu là đáp án mẫu do chuyên gia cung cấp hoặc được kiểm duyệt.
- DPO: chất lượng khó chấm thành đúng/sai bằng chương trình nhưng có cặp phản hồi được ưa thích/không được ưa thích, như giải thích dễ hiểu hay giọng văn phù hợp; tín hiệu là lựa chọn của con người hoặc bộ chấm sở thích đã kiểm định.

Không có tệp slide bài giảng trong repo nên phần này trình bày nguyên tắc lựa chọn, không khẳng định trích nguyên văn slide 92.

## Khai báo AI

Dùng OpenCode với mô hình GPT-6.1 Sol để đọc repo, giải thích CP1–CP3, hỗ trợ triển khai tám module được phép, mở rộng test regression, kiểm tra artifact GPU, tính metric dev, đề xuất threshold và soạn báo cáo/phản tư. Code được kiểm bằng test công khai CPU, trường hợp biên và kiểm hash frozen; reward/advantage tính lại đối chiếu với rollout thật. Các con số train/dev lấy từ tệp đã nêu, không sinh completion thay cho run GPU. Người học cần tự đọc và kiểm chứng nội dung; AI không thay thế trách nhiệm giải thích bài nộp.
