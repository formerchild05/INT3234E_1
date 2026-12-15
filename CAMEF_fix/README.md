# CAMEF_fix

CAMEF_fix là bản chạy local của **CAMEF-return Full** dùng trong báo cáo cuối kỳ. Mô hình đọc thông báo kinh tế và chuỗi OHLC trước sự kiện để dự báo bốn kênh OHLC return sau sự kiện. Ví dụ, **35→35** dùng 35 quan sát trước mốc sự kiện để dự báo 35 quan sát tiếp theo. Mỗi kênh return được tính theo `X[t] / Close[t-1] - 1`, trong đó `X` là Open, High, Low hoặc Close.

## Bắt đầu từ đâu?

| Bạn muốn làm gì? | Dùng file nào? |
|---|---|
| Tạo chuỗi OHLC return từ CSV giá | [`tools/build_return_series.py`](tools/build_return_series.py) |
| Kiểm tra dữ liệu có đọc được và chia đúng tập | [`CAMEF/train.py --check-data`](CAMEF/train.py) |
| Tạo checkpoint MOMENT từ một file chuỗi | [`CAMEF/model/pretrain_moment.py`](CAMEF/model/pretrain_moment.py) |
| Huấn luyện CAMEF-return Full | [`CAMEF/train.py`](CAMEF/train.py) |
| Chạy lại dự báo từ checkpoint đã train | [`CAMEF/test.py`](CAMEF/test.py) |

## 1. Chuẩn bị môi trường và dữ liệu

Mở terminal Bash tại **thư mục gốc repo** vừa clone, tức thư mục chứa `CAMEF_fix/`. Các bước dưới đây bắt đầu từ máy Linux x86_64 chưa cài Conda.

### Cài Miniforge

Miniforge cung cấp lệnh `conda` để tạo môi trường Python riêng cho dự án. Tải bộ cài Linux x86_64 và cài vào thư mục cá nhân. [Hướng dẫn Miniforge](https://github.com/conda-forge/miniforge#install)

```bash
curl -fL https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
  -o /tmp/Miniforge3-Linux-x86_64.sh
bash /tmp/Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda --version
```

### Tạo môi trường và cài thư viện

```bash
conda create -y -n camef-fix python=3.11 pip
conda activate camef-fix
python -m pip install torch==2.3.0 numpy==1.25.2 pandas==2.2.2 \
  scikit-learn==1.5.0 transformers==4.43.1 huggingface-hub==0.24.0 \
  accelerate==1.9.0 safetensors==0.4.3 sentencepiece==0.2.0 tqdm==4.66.4
python -m pip install --no-deps momentfm==0.1.4
```

Lệnh cuối giữ phiên bản Transformers đã cài ở trên. Metadata của `momentfm==0.1.4` yêu cầu một phiên bản Transformers khác, nên cài trực tiếp từ [`moment.yml`](CAMEF/moment.yml) có thể bị báo xung đột. Các phiên bản trên lấy từ môi trường dùng để kiểm tra code local.

### Kiểm tra sau khi cài

```bash
python -c 'import torch, pandas, sklearn, transformers, momentfm; print("CUDA:", torch.cuda.is_available())'
```

Nếu lệnh chạy và in `CUDA: True`, có thể dùng `--device cuda`. Với `CUDA: False`, dùng `--device cpu` để kiểm tra dữ liệu. Train đầy đủ nên chạy trên GPU. Mỗi lần mở terminal mới, chạy lại `source "$HOME/miniforge3/etc/profile.d/conda.sh"` và `conda activate camef-fix` trước khi chạy các lệnh bên dưới.

Khi tạo model, script ưu tiên các snapshot local trong `dataset/.model_cache/`. Có thể truyền snapshot qua `--bert-model`, `--gpt-model` và `--moment-model`.

### Dữ liệu của lượt chạy cuối kỳ

[Tải dataset trên Google Drive](https://drive.google.com/file/d/1AeXQIliLNaPx6x4QiPmBzXw4Ld41s5vn/view?usp=sharing)

| Đầu vào | Đường dẫn mặc định |
|---|---|
| Văn bản sự kiện | `dataset/events/processed_events_and_counterfactuals/` |
| Chuỗi INDU return | `dataset/time-sersseries-returns/INDU.csv` |

CSV chuỗi có các cột `date,date_int,Open,High,Low,Close`. Mỗi thư mục sự kiện chứa bản tóm tắt thật và các file `*_report_sentN.txt`, là các phiên bản counterfactual dùng trong contrastive loss.

Có thể chỉ định đường dẫn bằng `--event-dir` và `--return-csv`. `train.py` và `test.py` kiểm tra SHA-256 của CSV INDU return cuối kỳ và kiểm tra số mẫu theo split. Để tái lập báo cáo, dùng đúng tập văn bản ở bảng trên. Bản export `dataset_clean` lấy văn bản từ working đã bổ sung sự kiện. Khi dùng bản đó ở H35, loader đếm được `486/224/178` và dừng vì số mẫu khác protocol cuối kỳ.

### Tự tạo CSV return từ CSV giá INDU

Dùng [`build_return_series.py`](tools/build_return_series.py) nếu bạn có CSV giá gốc và muốn tạo lại file return. Ví dụ này lưu kết quả vào `CAMEF_fix/outputs/build_indu/`.

```bash
python CAMEF_fix/tools/build_return_series.py \
  --input dataset/time-sersseries/INDU.csv \
  --clean-output-dir CAMEF_fix/outputs/build_indu/price \
  --output-dir CAMEF_fix/outputs/build_indu/return
```

Script bỏ các dòng trùng hoàn toàn và các dòng có OHLC không dương, rồi tính `X[t] / Close[t-1] - 1` cho từng kênh. Kết quả gồm CSV giá sạch trong `price/`, CSV return trong `return/` và `INDU_return_manifest.json` ghi số dòng cùng mã SHA-256. Có thể truyền file `return/INDU.csv` vào `pretrain_moment.py` bằng `--csv` hoặc vào `train.py` bằng `--return-csv`.

### Kiểm tra dữ liệu trước khi train

```bash
python CAMEF_fix/CAMEF/train.py --horizon 35 --check-data
```

Với H35 và H70, kết quả mong đợi là **405 train / 134 validation / 135 test**. H140 có **404 / 134 / 135** vì cửa sổ dài hơn làm mất một sự kiện ở đầu chuỗi. Các sự kiện cùng ngày nằm cùng tập. Scaler chỉ học từ train. Script vẫn kiểm tra dữ liệu được khi dòng thông báo checkpoint MOMENT ghi `missing`.

## 2. Pretrain MOMENT nếu cần checkpoint mới

MOMENT là bộ mã hóa chuỗi thời gian. Ở bước này, script che một số đoạn OHLC rồi huấn luyện MOMENT khôi phục giá trị bị che. Trọng số được chọn bằng tập validation và xuất để dùng tiếp trong CAMEF.

Chọn trực tiếp file chuỗi qua `--csv`. Lệnh sau tạo checkpoint cho cửa sổ 35 quan sát:

```bash
python CAMEF_fix/CAMEF/model/pretrain_moment.py \
  --csv dataset/time-sersseries-returns/INDU.csv \
  --window 35 --device cuda \
  --output-dir CAMEF_fix/outputs/moment_indu_h35
```

Đổi đường dẫn `--csv` để đọc chuỗi khác. CSV ở bước này cần cột `date` và bốn cột OHLC, với timestamp duy nhất và tăng dần. Thêm `--check-data` để đếm số cửa sổ trước khi tải model. Các tham số thường dùng gồm `--window 35|70|140`, `--stride`, `--batch-size` và `--epochs`. Thư mục chạy chứa:

- `moment_indu_h35_shared_state.pth` chứa trọng số MOMENT dùng tiếp trong CAMEF.
- `pretrain_protocol.json` ghi CSV, split, horizon và SHA-256 của checkpoint.
- `best_reconstruction.pth` và `history.json` lưu model reconstruction tốt nhất và loss qua các epoch.

Nếu máy đã có checkpoint MOMENT cuối kỳ đúng horizon, có thể sang bước train ngay. Nếu dùng checkpoint vừa tự tạo, giữ `pretrain_protocol.json` cạnh file trọng số. Checkpoint đầu vào của **CAMEF-return Full** phải tương ứng với CSV INDU return và horizon chạy downstream.

## 3. Train CAMEF-return Full

Ví dụ train **35→35**, seed 42, bằng checkpoint MOMENT đã có trong đường dẫn mặc định:

```bash
python CAMEF_fix/CAMEF/train.py \
  --horizon 35 --seeds 42 --device cuda \
  --output-dir CAMEF_fix/outputs/camef_h35
```

Nếu dùng trọng số vừa tạo ở bước 2, chạy:

```bash
python CAMEF_fix/CAMEF/train.py \
  --horizon 35 --seeds 42 --device cuda \
  --moment-checkpoint CAMEF_fix/outputs/moment_indu_h35/moment_indu_h35_shared_state.pth \
  --output-dir CAMEF_fix/outputs/camef_h35_local_moment
```

Để chạy cấu hình 70→70 hoặc 140→140, đổi `--horizon` và dùng checkpoint MOMENT có `--window` tương ứng. Để chạy đủ 10 seed của báo cáo, truyền `--seeds 40 41 42 43 44 45 46 47 48 49`. Mặc định mỗi seed chạy 10 epoch với batch size 10. Dùng một đường dẫn `--output-dir` mới cho mỗi lượt.

### Đọc kết quả train

| File | Dùng để làm gì? |
|---|---|
| `results.csv` | Một dòng mỗi seed, gồm epoch tốt nhất và MSE/MAE trên tập test. |
| `protocol.json` | Ghi cấu hình chạy, thứ tự các tập, thông số scaler và danh sách negative. |
| `seed_42/best_model.pth` | Trọng số CAMEF ở epoch có MSE validation thấp nhất. |
| `seed_42/lastest_model.pth` | Trọng số CAMEF của epoch cuối. |
| `seed_42/tokenizer/` | Tokenizer đi cùng checkpoint. Giữ cùng thư mục khi sao chép checkpoint. |
| `seed_42/test_predictions.npz` | Hai mảng `prediction_return` và `truth_return`, có shape `[số mẫu, 4, horizon]`. |
| `seed_42/log.txt` và `seed_42/run.json` | Log huấn luyện và số liệu tóm tắt của seed. |

## 4. Test một checkpoint đã train

```bash
python CAMEF_fix/CAMEF/test.py \
  --checkpoint CAMEF_fix/outputs/camef_h35/seed_42/best_model.pth \
  --device cuda
```

`test.py` lấy horizon từ `protocol.json` của lượt train nếu file này có sẵn. Khi chuyển checkpoint sang thư mục khác, giữ `tokenizer/` cạnh checkpoint và truyền `--horizon` nếu cần chạy H70 hoặc H140. Nếu đã dùng `--event-dir`, `--return-csv` hoặc snapshot model riêng khi train, truyền lại các đường dẫn tương ứng khi test.

Kết quả mặc định nằm trong thư mục `evaluation_*` cạnh checkpoint, gồm `metrics.json` và `test_predictions.npz`. Hai số `test_mse_raw_return` và `test_mae_raw_return` đo sai số sau khi hoàn chuẩn hóa về đơn vị return.

## Mỗi file code làm gì?

| File | Vai trò |
|---|---|
| [`tools/build_return_series.py`](tools/build_return_series.py) | Làm sạch CSV giá và chuyển bốn kênh OHLC thành return với Close của dòng trước. |
| [`CAMEF/data/dataloader.py`](CAMEF/data/dataloader.py) | Mở file văn bản và CSV, tìm mốc thời gian sự kiện, lấy cửa sổ trước và sau mốc đó. Nó đưa các mẫu vào batch để model xử lý. |
| [`CAMEF/model/pretrain_moment.py`](CAMEF/model/pretrain_moment.py) | Huấn luyện riêng bộ mã hóa chuỗi MOMENT. Cho file CSV vào, nhận checkpoint MOMENT để dùng ở bước train CAMEF. |
| [`CAMEF/model/CAMEF.py`](CAMEF/model/CAMEF.py) | Chứa model Full. RoBERTa đọc văn bản, MOMENT đọc chuỗi, fusion ghép hai biểu diễn, GPT-2 và lớp đầu ra tạo dự báo. File cũng chứa contrastive loss và các hàm train, validation, lưu và nạp model. |
| [`CAMEF/train.py`](CAMEF/train.py) | Điều phối toàn bộ lượt train. Nó thiết lập split theo ngày, fit scaler trên train, lấy negative khác loại từ train, nạp MOMENT và gọi model train cho từng seed. |
| [`CAMEF/test.py`](CAMEF/test.py) | Nạp checkpoint CAMEF, dựng lại tập test theo protocol và xuất dự báo cùng MSE/MAE. |
| `CAMEF/data/__init__.py`, `CAMEF/model/__init__.py` | Đánh dấu hai thư mục là package Python để các script import loader và model. |
| [`CAMEF/moment.yml`](CAMEF/moment.yml) | Bản cấu hình môi trường Conda cũ để tham khảo. Các lệnh ở bước 1 xử lý xung đột phiên bản của MOMENT. |

Các lệnh trong README chạy bản **Full**. Chú thích xAI trong `CAMEF.py` chỉ vị trí fusion và các embedding dùng để phân tích. Các thử nghiệm xAI và ablation chạy qua script và notebook riêng của dự án.

## Báo cáo

- [Báo cáo cuối kỳ – Cải tiến và khắc phục hạn chế của mô hình CAMEF](report/camef_final_BuiManhNam_23020556.pdf)
- [Báo cáo dự án – Dự báo tài chính hướng sự kiện đa phương thức tăng cường nhân quả](report/camef_BuiManhNam_23020556.pdf)
- [Kết quả từng seed của Full CAMEF-return 35→35, seed 40–49](report/per_seed_metrics.csv)
