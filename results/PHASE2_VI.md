# Giai đoạn 2: 7 vùng, hiệu chỉnh theo chất lượng, cập nhật trực tuyến, fine-tune

> Ghi chú 29/12/2026: các số InstanceGM trong file này dùng sai đơn vị cho trạm gia tốc, và một số kết luận (nguyên nhân độ lệch, lợi ích của ACI, fine-tuning) đã được sửa. Kết quả hiện hành nằm trong `results/review/`.

Số liệu đọc từ `results/phase2/*.csv`. Hai mô hình: AQ2009GM (train trên dư chấn L'Aquila) và InstanceGM (Ý 2005–2020).
Bảy vùng thử: miền Trung Ý 2016, miền Trung Ý chỉ máy gia tốc, Ridgecrest 2019, Marche 2022, Marradi 2023,
Calipatria 2021, Kawerau 2023 (New Zealand, GeoNet). InstanceGM không được thử trên miền Trung Ý 2016 vì dữ liệu train có chứa năm đó.
Nhãn là độ lớn địa phương của từng cơ quan (ML; MLv với GeoNet).

## 1. Độ lệch khi sang vùng mới lặp lại ở cả 7 vùng, và dấu phụ thuộc mô hình

Độ lệch trung bình khi chưa có dữ liệu địa phương (dùng tất cả trạm):

| Vùng | AQ2009GM | InstanceGM |
|---|---:|---:|
| Miền Trung Ý 2016 | −0,50 | – |
| Miền Trung Ý (HN) | −0,37 | – |
| Ridgecrest 2019 | −0,22 | +0,25 |
| Marche 2022 | −0,20 | +0,21 |
| Marradi 2023 | −0,31 | +0,24 |
| Calipatria 2021 | −0,30 | +0,28 |
| Kawerau 2023 | −0,63 | +0,12 |

AQ2009GM luôn báo thấp, InstanceGM luôn báo cao, trên cùng các vùng. Độ lệch đến từ "thang ML" của dữ liệu train,
không phải từ đặc điểm vật lý của từng vùng. Khi chưa hiệu chỉnh, khoảng 95% chỉ chứa đúng giá trị 0–39% số lần
(`transfer`, phương pháp `naive`).

## 2. Hiệu chỉnh tĩnh bằng 30 trận đầu: đủ ở phần lớn vùng nhưng không ổn định

Với 30 trận địa phương đầu tiên (`fewshot30`), baseline độ rộng cố định theo k (`const_mondrian_bc`) đạt độ phủ 0,86–1,00.
Ở một số vùng khoảng bị quá rộng (độ phủ 1,00), ở vùng khác lại hụt (Marche với InstanceGM 0,87; miền Trung Ý HN 0,88),
vì sai số thay đổi dần trong chuỗi dư chấn.

## 3. Kết quả phương pháp: cập nhật trực tuyến đạt khoảng 95% ở cả 12 cấu hình, với khoảng hẹp hơn

Theo dõi độ lệch bằng trung bình trượt (EWMA) và điều chỉnh độ rộng bằng adaptive conformal (ACI), cập nhật sau mỗi trận.
Độ phủ ở nửa sau chuỗi và độ rộng trung bình, dùng tất cả trạm (`online.csv`, k = all):

| Mô hình / vùng | Tĩnh: độ phủ | Tĩnh: độ rộng | EWMA-ACI: độ phủ | EWMA-ACI: độ rộng |
|---|---:|---:|---:|---:|
| AQ2009GM / Marradi 2023 | 1,00 | 1,43 | 0,95 | 0,50 |
| AQ2009GM / Marche 2022 | 1,00 | 1,71 | 0,94 | 0,70 |
| AQ2009GM / Ridgecrest | 0,98 | 1,17 | 0,95 | 0,81 |
| AQ2009GM / Calipatria 2021 | 0,98 | 0,97 | 0,95 | 0,84 |
| AQ2009GM / miền Trung Ý (HN) | 0,90 | 0,63 | 0,96 | 0,88 |
| InstanceGM / Ridgecrest | 0,99 | 1,83 | 0,95 | 1,05 |
| InstanceGM / Marche 2022 | 0,84 | 0,97 | 0,94 | 0,80 |
| InstanceGM / Marradi 2023 | 1,00 | 1,18 | 0,95 | 0,64 |

Ở cả 12 cấu hình mô hình × vùng, EWMA-ACI cho độ phủ 0,94–0,96 ở nửa sau chuỗi. Khi hiệu chỉnh tĩnh quá rộng, khoảng
hẹp lại 20–65%. Khi hiệu chỉnh tĩnh bị hụt (miền Trung Ý HN, Marche với InstanceGM), độ phủ được kéo về khoảng 95%.
Biến thể AgACI cho một số khoảng vô hạn nên không dùng.

## 4. Fine-tune với N trận không tốt hơn hiệu chỉnh đơn giản

Sai số tuyệt đối trung bình (MAE) của độ lớn cả trận, AQ2009GM, tất cả trạm (`finetune_vs_recalibration.csv`):

| Vùng | Chỉ dịch độ lệch, 30 trận | Fine-tune, 30 trận | Chỉ dịch độ lệch, 100 trận | Fine-tune, 100 trận |
|---|---:|---:|---:|---:|
| Calipatria 2021 | 0,171 | 0,207 | 0,167 | 0,188 |
| Miền Trung Ý 2016 | 0,139 | 0,174 | 0,138 | 0,138 |
| Kawerau 2023 | 0,126 | 0,162 | 0,131 | 0,122 |
| Marradi 2023 | 0,120 | 0,102 | 0,113 | 0,103 |
| Ridgecrest | 0,163 | 0,125 | 0,167 | 0,151 |
| Marche 2022 | 0,300 | 0,137 | 0,183 | 0,126 |

Với 30 trận, fine-tune kém hơn ở 3/6 vùng. Nó chỉ thắng rõ ở Marche, nơi độ lệch thay đổi trong chuỗi.
Cần GPU và train lại, trong khi dịch độ lệch chỉ là một phép trừ.

## 5. Khoảng theo chất lượng từng trận (cond_cqr, cond_norm): chỉ có ích khi đủ dữ liệu

Với 30 trận, các phương pháp này quá ít dữ liệu để học nên trả về khoảng rất rộng (độ phủ 0,98–1,00, interval score gấp 2–3 lần).
Với 100 trận và 2 trạm, cond_cqr tốt hơn baseline ở Kawerau (1,31 so với 1,70 với AQ2009GM; 1,17 so với 1,52 với InstanceGM),
Marche, Ridgecrest và Calipatria với InstanceGM, nhưng kém hơn ở một số vùng với AQ2009GM. Kết quả phụ thuộc mô hình.

## Kết luận giai đoạn 2

- Độ lệch khi chuyển vùng là hiện tượng ổn định trên 7 vùng và 3 cơ quan, có dấu do dữ liệu train quyết định.
- Đóng góp phương pháp rõ nhất: **cập nhật trực tuyến (EWMA + ACI)** giữ độ phủ khoảng 95% ở mọi cấu hình, đồng thời hẹp hơn hiệu chỉnh tĩnh ở phần lớn vùng.
- Với mạng mới, hiệu chỉnh đơn giản rẻ và tốt ngang fine-tune; fine-tune chỉ đáng khi chuỗi thay đổi theo thời gian.
- Khoảng theo chất lượng từng trận cần khoảng 100 trận địa phương mới bắt đầu có lợi.
