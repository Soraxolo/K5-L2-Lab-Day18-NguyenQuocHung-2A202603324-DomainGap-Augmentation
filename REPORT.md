# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603324
Link fork GitHub: https://github.com/Soraxolo/K5-L2-Lab-Day18-NguyenQuocHung-2A202603324-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, GPU NVIDIA GeForce RTX 4060 Laptop 8 GB, Python 3.12, ultralytics 8.4.214

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Lệnh `labels` báo tập test 108 car và 26 person, so với nhãn gán sẵn thì giữ nguyên 132 box, chỉnh 1, thêm 1 và xóa 10; tập train 134 car và 11 person, giữ nguyên 142 box, chỉnh 2, thêm 1 và xóa 33. Lỗi gán nhãn lớn nhất là một lỗi hệ thống chứ không phải lỗi lẻ tẻ: YOLO26x vẽ box `car` ôm trọn dải capo và cần gạt nước của chính chiếc xe quay phim ở đáy ảnh, dải này nằm ở khoảng y 267–300, rộng gần 270 pixel, và lặp lại ở 16 trên 30 ảnh train, thường hai box chồng nhau mỗi ảnh. Riêng loại này đã chiếm 28 trong 33 box tôi xóa ở tập train, ví dụ rõ nhất là r047 với hai box `[76,269,344,300]` và `[0,269,243,300]`, hay r062 với hai box gần như cùng kích thước ở cùng độ cao. Nếu giữ lại thì model sẽ học rằng mọi ảnh đều có một chiếc xe nằm chắn ngang đáy khung. Lỗi hệ thống thứ hai nằm ở tập test: model gán `person` cho người đang đạp xe, gặp ở r029, r031, r033 và r034, trong khi quy tắc của lab yêu cầu bỏ người đi xe đạp và xe máy, nên tôi xóa cả bốn box này. Ngoài ra r012 có một box `person` thực ra là cột tối bên lề đường, r019 và r030 cũng dính box capo xe ego, còn r031 có một box `car` đặt lên tấm biển hiệu màu xanh bên phải đường. Trường hợp khó quyết định nhất là r030 với box `car` kích thước 10×19 ở toạ độ `[341,150,351,169]`: vật thể nằm nửa sau thân cây, đúng khoảng cách thì một chiếc xe ở đó sẽ có cỡ ấy, nhưng phóng to lên thì không thấy bánh, kính hay đèn nào, chỉ là một khối sáng dọc giống cột hoặc biển báo, nên tôi chọn xóa và chấp nhận rủi ro mất một vật thể thật. Hai chỗ tôi thêm box mới là r016 với chiếc xe tải trắng đậu xa bên trái bị bỏ sót hoàn toàn, và r053 với một xe tải thùng trắng đậu sát lề trái mà phần dưới bị bụi cây che. Hai chỗ tôi chỉ chỉnh toạ độ là r013, nơi box lấn sang mũi xe phía sau nên tôi siết lại đúng phần nhìn thấy của chiếc xe trắng, và r045, nơi box ôm cả chiếc SUV đen lẫn nửa chiếc xe bạc đứng sau.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.2 | 63.8 | 26.7 | 88.1 |
| synth_only | 32.7 | 41.8 | 23.6 | 95.6 |

Lượt `synth_only` đạt 95,6 AP50 trên 24 ảnh mô phỏng nhưng chỉ còn 32,7 trên 24 ảnh thật, tức là tụt 62,9 điểm khi đổi miền ảnh, dù nó được học từ 448 ảnh mô phỏng, nhiều gấp gần mười lăm lần so với 30 ảnh thật của `real_only`. Recall ở ngưỡng tin cậy 0,25 nói rõ hơn con số AP: `synth_only` chỉ đạt 31,3 phần trăm trong khi `real_only` đạt 53,0, còn precision thì hai bên gần bằng nhau, 75,0 so với 76,3. Nghĩa là model học từ ảnh mô phỏng không đoán bừa, nó đơn giản là không nhìn thấy phần lớn vật thể. Ảnh bỏ sót nặng nhất là r028, bãi đỗ xe với 17 vật thể trong nhãn mà `synth_only` bỏ sót 16; kế đến là r020 bỏ sót 9 trên 13, r032 bỏ sót 9 trên 10 và r011 bỏ sót 9 trên 10. Mở `results/synth_only_misses.jpg` thì thấy gần như toàn khung đỏ, chỉ vài khung xanh rơi vào những chiếc xe to và gần máy ảnh, ví dụ chiếc bán tải trắng chắn giữa đường ở r011 và chiếc xe đen ngay trước mũi ở r020. Một lần bỏ sót đáng chú ý là hàng xe đậu nối nhau bên phải r015: những chiếc xe này bị cắt một phần bởi nhau và bởi mép ảnh, chỉ lộ ra nắp capo hoặc mảng cửa, và model học từ ảnh mô phỏng không bắt được chiếc nào. Khác biệt dễ thấy nhất giữa hai nguồn ảnh là mật độ và cách vật thể chồng lấn: theo `data/synth.csv`, phần lớn ảnh từ simulator chỉ có một hoặc hai vật thể đứng tách rời nhau giữa khung hình trống trải, trong khi ảnh đường thật thường có cả chục xe xếp chồng lên nhau theo chiều sâu, bị cây, cột đèn và xe khác che một phần. Model chưa bao giờ gặp cảnh chen chúc ấy lúc học nên thua đúng ở đó. Khác biệt thứ hai là kết cấu bề mặt: ảnh mô phỏng sạch, viền vật thể sắc và không có nhiễu, còn ảnh thật bị loá nắng, bóng cây loang lổ và vết bẩn trên kính chắn gió.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi chạy chín thử nghiệm, mỗi lượt chỉ đổi một yếu tố so với lượt trước rồi mới gộp các thay đổi có ích. Không lượt nào dùng `synth.exclude`; ảnh mô phỏng được lấy theo thứ tự mặc định với seed 0, số lượng là biến duy nhất tôi điều khiển ở hai lượt đầu.

Ở `thu1` tôi giả thuyết rằng thêm 200 ảnh mô phỏng vào 30 ảnh thật sẽ bù số mẫu còn thiếu. Kết quả 55,8 AP50, hơn `real_only` 10,6 điểm, và điều đáng chú ý là AP50 của lớp person nhảy từ 26,7 lên 45,6 trong khi car chỉ nhích từ 63,8 lên 66,1. Hợp lý, vì nhãn thật chỉ có 11 box person cho 30 ảnh train còn ảnh mô phỏng thì gần như ảnh nào cũng có người. Quyết định tiếp theo là thử xem 200 ảnh có quá nhiều không.

Ở `thu2` tôi hạ xuống 100 ảnh mô phỏng, giả thuyết là 200 ảnh lấn át 30 ảnh thật. Kết quả 53,9, thấp hơn `thu1` 1,9 điểm nên giả thuyết không đúng ở chiều tôi nghĩ, nhưng chênh lệch nhỏ và hai lượt khác nhau cả về số epoch, 14 so với 24, nên tôi giữ cả hai mức để thử tiếp với augmentation.

Ở `thu3` tôi bật riêng `fliplr` 0,5 trên nền `thu2` để đo tác động của một phép lật ngang. Kết quả 48,0, tụt 5,9 điểm so với `thu2`. Đây là kết quả tôi không ngờ và nó dạy rằng một phép biến đổi đứng một mình, với tập train chỉ 130 ảnh và 24 epoch, có thể làm nhiễu nhiều hơn làm lợi. Quyết định là không bỏ lật ngang mà ghép nó vào một gói rộng hơn để xem nó có hợp với các phép khác không.

Ở `thu4` tôi dùng gói augmentation đơn giản gồm `fliplr` 0,5, `hsv_v` 0,4, `hsv_s` 0,5, `translate` 0,1 và `scale` 0,4 trên nền 100 ảnh mô phỏng. Kết quả 57,8, cao nhất trong nhóm chưa dùng augmentation nâng cao và hơn `thu2` 3,9 điểm. Xem `results/thu4_batch.jpg` thì ảnh vào model bị đổi sáng tối và phóng to thu nhỏ khá mạnh nhưng box vẫn bám đúng vật thể, không có box nào trôi ra ngoài khung hay ôm nền trống.

Ở `thu5` tôi thử augmentation nâng cao bằng `mosaic` 0,8 và `mixup` 0,15. Kết quả 53,6, thấp hơn `thu4` 4,2 điểm. Mở `results/thu5_batch.jpg` thì thấy lý do: mosaic ghép bốn ảnh vào một khung 480 pixel nên xe và người ở xa vốn đã nhỏ nay chỉ còn vài pixel, gần như không còn nhận ra được, và với ảnh đường phố cỡ nhỏ thì cách ghép này lợi bất cập hại.

Ở `thu6` tôi thử đổi phong cách bằng `offline.style` đặt là `"hist"`, áp lên riêng ảnh mô phỏng với `copies` bằng 1, giả thuyết là mượn màu từ ảnh thật sẽ thu hẹp khác biệt miền. Kết quả 54,0, thấp hơn `thu4`. Ảnh `results/thu6_augmented.jpg` cho thấy bản sao đúng là ngả về tông màu ảnh thật, nhưng kết cấu bề mặt vẫn sạch và phẳng kiểu simulator, nên phần khác biệt thật sự giữa hai miền không nằm ở màu.

Ở `thu7` tôi gộp 200 ảnh mô phỏng của `thu1` với gói augmentation của `thu4`. Kết quả 51,6, thấp hơn cả hai thành phần. Hai thay đổi có ích riêng lẻ không cộng được vào nhau, nhiều khả năng vì cùng một ngân sách 400 bước mà tập train to hơn thì chỉ còn 14 epoch thay vì 24, mỗi ảnh được nhìn ít lần hơn hẳn.

Ở `thu8` tôi nhắm vào điểm yếu rõ nhất là lớp person, lúc đó mới đạt 45,7 so với 69,8 của car, bằng cách bật `offline.paste_person` 3 và `paste_car` 2 với `apply_to` là `"real"` và `copies` bằng 1, trên nền 200 ảnh mô phỏng cộng gói augmentation đơn giản. Kết quả 58,6, cao nhất toàn bài, và AP50 person lên 52,6, tăng 6,9 điểm so với `thu4`, đúng chiều giả thuyết. Mở `results/thu8_augmented.jpg` xem kỹ thì vật dán vẫn lộ là ghép: người dán vào ảnh đầu tiên có màu cam rực không ăn với ánh sáng chiều của ảnh nền, chiếc xe dán ở ảnh thứ ba thì mờ và nhạt hơn hẳn những chiếc xe thật xung quanh. Dù vậy box bao quanh vật dán nằm khít đúng phần vật thể, nên nhãn không bị sai, và cái model cần ở đây là thêm mẫu người ở nhiều vị trí và kích cỡ chứ không phải mẫu người đẹp.

Ở `thu9` tôi kiểm tra nốt một khả năng: hạ số ảnh mô phỏng của `thu8` từ 200 xuống 100 vì mức 100 từng tốt hơn ở nhánh `thu4`. Kết quả 58,2, thấp hơn `thu8` 0,4 điểm, tức là ngang nhau trong phạm vi nhiễu. Đáng chú ý là `thu9` phân bố khác hẳn: recall 59,7 cao nhất trong mọi lượt và AP50 car 68,5 cao hơn `thu8`, nhưng person chỉ 48,0 so với 52,6. Tôi chọn `thu8` làm cấu hình cuối vì nó cân hai lớp tốt hơn và lớp person mới là chỗ `real_only` yếu nhất.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.2 | 63.8 | 26.7 | 53.0 | 76.3 | 88.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.7 | 41.8 | 23.6 | 31.3 | 75.0 | 95.6 |
| thu8 | 30+200+30 | 400 | 480 | 10 | 58.6 | 64.6 | 52.6 | 53.7 | 73.5 | 100.0 |
| thu9 | 30+100+30 | 400 | 480 | 10 | 58.2 | 68.5 | 48.0 | 59.7 | 71.4 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 57.8 | 69.8 | 45.7 | 56.0 | 79.8 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 55.8 | 66.1 | 45.6 | 53.0 | 76.3 | 99.7 |
| thu6 | 30+100+100 | 400 | 480 | 10 | 54.0 | 68.4 | 39.5 | 55.2 | 77.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 53.9 | 67.4 | 40.4 | 54.5 | 77.7 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 53.6 | 66.1 | 41.1 | 53.7 | 73.5 | 99.8 |
| thu7 | 30+200+0 | 400 | 480 | 10 | 51.6 | 66.0 | 37.3 | 50.0 | 74.4 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 48.0 | 63.2 | 32.9 | 53.7 | 75.0 | 99.8 |

Cấu hình tôi chọn là `thu8`: 30 ảnh thật lặp 1 lần, 200 ảnh mô phỏng, gói augmentation đơn giản `fliplr` 0,5 cùng `hsv_v` 0,4, `hsv_s` 0,5, `translate` 0,1 và `scale` 0,4, cộng augmentation nâng cao dán vật thể với `paste_person` 3 và `paste_car` 2 áp lên riêng ảnh thật, 400 bước, `imgsz` 480 và `freeze` 10. Cấu hình này đạt 58,6 AP50 trên 24 ảnh thật, hơn `real_only` 13,4 điểm. Phần lớn mức tăng ấy đến từ lớp person, từ 26,7 lên 52,6 tức là gần gấp đôi, còn lớp car gần như đứng yên, từ 63,8 lên 64,6. Điều đó khớp với cấu trúc dữ liệu: nhãn thật chỉ có 11 box person trên 30 ảnh train nên lớp này đói mẫu, và cả ảnh mô phỏng lẫn vật thể dán đều đổ thẳng vào chỗ đói đó. Đáng lưu ý là `real_only` chỉ đạt 88,1 AP50 trên ảnh mô phỏng còn mọi lượt có trộn synthetic đều đạt 99,7 trở lên, nên hướng chuyển giao giữa hai miền rõ ràng là một chiều: ảnh thật dạy được ảnh mô phỏng dễ hơn nhiều so với chiều ngược lại.

Giới hạn lớn nhất của kết luận này là tôi chọn cấu hình trên đúng 24 ảnh thật đã dùng để so tất cả mười một lượt. Với tập nhỏ như vậy, một vật thể bắt được hay trượt cũng đủ dịch AP50 vài điểm, nên khoảng cách 0,4 điểm giữa `thu8` và `thu9` hay 0,8 điểm giữa `thu9` và `thu4` không nói lên điều gì chắc chắn; chỉ khoảng cách so với `real_only` là đủ lớn để tin. Chọn đi chọn lại trên cùng một tập cũng là một dạng khớp quá mức ở mức cấu hình: tôi đã nhìn 24 ảnh ấy mười một lần và chọn con số cao nhất, nên 58,6 gần như chắc chắn là ước lượng lạc quan cho ảnh mới. Giới hạn thứ hai là tôi chỉ chạy mỗi cấu hình với một seed duy nhất là 0, mà seed quyết định cả nhóm ảnh mô phỏng được chọn lẫn thứ tự học, nên chưa tách được phần nào của chênh lệch là do cấu hình và phần nào là do may rủi khi lấy mẫu. Giới hạn thứ ba nằm ở chính nhãn: tôi tự rà 24 ảnh test nên nếu tôi đọc sai một trường hợp khó, ví dụ box đáng ngờ ở r030 hay ranh giới giữa người đi bộ và người dắt xe, thì mọi con số trong bảng đều lệch theo cùng một hướng.
