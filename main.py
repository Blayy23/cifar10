import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN & THAM SỐ ĐỀ BÀI
# ==========================================
INPUT_DIR = "dataset_goc"
OUTPUT_DIR = "dataset_ket_qua"

D0_LIST = [10, 30, 60]
BLPF_ORDERS = [2, 4]

# 3 thư mục đầu ra tương ứng 3 bộ lọc
OUT_ILPF = os.path.join(OUTPUT_DIR, "1_Ideal_LPF")
OUT_BLPF = os.path.join(OUTPUT_DIR, "2_Butterworth_LPF")
OUT_GLPF = os.path.join(OUTPUT_DIR, "3_Gaussian_LPF")

for folder in [OUT_ILPF, OUT_BLPF, OUT_GLPF]:
    os.makedirs(folder, exist_ok=True)


# ==========================================
# HÀM ĐỌC / GHI ẢNH HỖ TRỢ ĐƯỜNG DẪN TIẾNG VIỆT
# ==========================================
def read_gray_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def save_image(path, img_uint8):
    ext = os.path.splitext(path)[1]
    success, encoded = cv2.imencode(ext, img_uint8)
    if success:
        encoded.tofile(path)


# ==========================================
# BƯỚC 2: DFT & DỊCH TÂM PHỔ
# ==========================================
def compute_dft_shifted(img):
    F = np.fft.fft2(img.astype(np.float64))
    return np.fft.fftshift(F)


# ==========================================
# BƯỚC 3: CÀI ĐẶT 3 BỘ LỌC LÀM MỊN
# ==========================================
def distance_matrix(shape):
    M, N = shape
    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    V, U = np.meshgrid(v, u)
    return np.sqrt(U**2 + V**2)


def ideal_lpf(D, D0):
    return (D <= D0).astype(np.float64)


def butterworth_lpf(D, D0, n):
    return 1.0 / (1.0 + (D / D0) ** (2 * n))


def gaussian_lpf(D, D0):
    return np.exp(-(D**2) / (2 * (D0**2)))


def apply_frequency_filter(F_shift, H):
    G_shift = F_shift * H
    G = np.fft.ifftshift(G_shift)
    img_back = np.real(np.fft.ifft2(G))
    return np.clip(img_back, 0, 255).astype(np.uint8)


# ==========================================
# BƯỚC 1, 4, 5: ĐỌC 15 ẢNH, XỬ LÝ VÀ LƯU DATASET MỚI
# ==========================================
def main():
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    if not os.path.exists(INPUT_DIR):
        print(f"Chưa thấy thư mục '{INPUT_DIR}'. Hãy tạo thư mục và chép 15 ảnh vào!")
        return

    image_files = sorted(
        f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_exts)
    )

    if len(image_files) == 0:
        print(f"Thư mục '{INPUT_DIR}' đang trống. Hãy thêm 15 ảnh vào!")
        return

    print(f"Tìm thấy {len(image_files)} ảnh. Bắt đầu xử lý...")

    sample_results = None  # Lưu kết quả của ảnh đầu tiên để vẽ minh họa

    for idx, filename in enumerate(image_files, start=1):
        img_path = os.path.join(INPUT_DIR, filename)
        img = read_gray_image(img_path)
        if img is None:
            print(f"[Bỏ qua] Không đọc được ảnh: {filename}")
            continue

        base_name = os.path.splitext(filename)[0]

        # Bước 2: DFT & dịch tâm phổ
        F_shift = compute_dft_shifted(img)
        D = distance_matrix(img.shape)

        # Lưu phổ biên độ (log scale) để minh họa cho ảnh đầu tiên
        if idx == 1:
            spectrum = np.log(1 + np.abs(F_shift))
            sample_results = {"name": filename, "orig": img, "spectrum": spectrum, "ilpf": {}, "blpf_n2": {}, "blpf_n4": {}, "glpf": {}}

        # Bước 4 & 5: Lặp qua 3 giá trị D0 = 10, 30, 60
        for D0 in D0_LIST:
            # 1) Ideal Low-pass
            H_i = ideal_lpf(D, D0)
            out_i = apply_frequency_filter(F_shift, H_i)
            save_image(os.path.join(OUT_ILPF, f"{base_name}_ILPF_D0_{D0}.png"), out_i)

            # 2) Butterworth Low-pass (n = 2, 4)
            for n in BLPF_ORDERS:
                H_b = butterworth_lpf(D, D0, n)
                out_b = apply_frequency_filter(F_shift, H_b)
                save_image(os.path.join(OUT_BLPF, f"{base_name}_BLPF_n{n}_D0_{D0}.png"), out_b)
                if idx == 1:
                    sample_results[f"blpf_n{n}"][D0] = out_b

            # 3) Gaussian Low-pass
            H_g = gaussian_lpf(D, D0)
            out_g = apply_frequency_filter(F_shift, H_g)
            save_image(os.path.join(OUT_GLPF, f"{base_name}_GLPF_D0_{D0}.png"), out_g)

            if idx == 1:
                sample_results["ilpf"][D0] = out_i
                sample_results["glpf"][D0] = out_g

        print(f"[{idx:02d}/{len(image_files)}] Đã xử lý xong: {filename}")

    print("\n=== HOÀN TẤT XUẤT DATASET MỚI ===")
    print(f"- {OUT_ILPF}: {len(os.listdir(OUT_ILPF))} ảnh")
    print(f"- {OUT_BLPF}: {len(os.listdir(OUT_BLPF))} ảnh")
    print(f"- {OUT_GLPF}: {len(os.listdir(OUT_GLPF))} ảnh")

    # Vẽ hình minh họa kết quả của ảnh đầu tiên
    if sample_results is not None:
        plot_sample(sample_results)


def plot_sample(res):
    fig, axes = plt.subplots(4, 4, figsize=(13, 12))
    fig.suptitle(f"Minh họa lọc làm mịn miền tần số - Ảnh: {res['name']}", fontsize=13, fontweight="bold")

    # Hàng 0: Ảnh gốc & Phổ tần số dịch tâm
    axes[0, 0].imshow(res["orig"], cmap="gray")
    axes[0, 0].set_title("Ảnh gốc")
    axes[0, 1].imshow(res["spectrum"], cmap="gray")
    axes[0, 1].set_title("Phổ DFT đã dịch tâm")
    axes[0, 2].axis("off")
    axes[0, 3].axis("off")

    # Hàng 1, 2, 3: ILPF, BLPF (n=2 & n=4 ở D0=30), GLPF
    rows = [
        ("ILPF", res["ilpf"]),
        ("BLPF (n=2)", res["blpf_n2"]),
        ("BLPF (n=4)", res["blpf_n4"]),
    ]
    # Hiển thị 3 mức D0 cho ILPF, BLPF n=2, GLPF (cột 4 hiển thị BLPF n=4 tương ứng)
    for col, D0 in enumerate(D0_LIST):
        axes[1, col].imshow(res["ilpf"][D0], cmap="gray")
        axes[1, col].set_title(f"ILPF (D0={D0})")

        axes[2, col].imshow(res["blpf_n2"][D0], cmap="gray")
        axes[2, col].set_title(f"BLPF n=2 (D0={D0})")

        axes[3, col].imshow(res["glpf"][D0], cmap="gray")
        axes[3, col].set_title(f"GLPF (D0={D0})")

    # Cột cuối cho BLPF n=4 ứng với 3 mức D0
    for r_idx, D0 in enumerate(D0_LIST, start=1):
        axes[r_idx, 3].imshow(res["blpf_n4"][D0], cmap="gray")
        axes[r_idx, 3].set_title(f"BLPF n=4 (D0={D0})")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()