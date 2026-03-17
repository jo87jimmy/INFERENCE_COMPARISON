# %%
# ===========================
# 0. GPU 與時間監控功能
# ===========================

import time, threading, torch, subprocess, os

SESSION_LIMIT_HOURS = 20  # Kaggle 預設 GPU 時間限制
start_time = time.time()

def monitor_gpu():
    while True:
        elapsed = time.time() - start_time
        remaining = SESSION_LIMIT_HOURS * 3600 - elapsed
        remaining_h = max(0, remaining // 3600)
        remaining_m = max(0, (remaining % 3600) // 60)

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU"
        try:
            gpu_mem_info = subprocess.check_output(
                "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits", shell=True
            ).decode().strip().split("\n")[0]
            mem_used, mem_total = gpu_mem_info.split(", ")
        except Exception:
            mem_used, mem_total = "?", "?"

        print(f"[GPU監控] GPU: {gpu_name} | 記憶體: {mem_used}/{mem_total} MB | "
              f"已運行: {int(elapsed//3600)}h {int((elapsed%3600)//60)}m | "
              f"剩餘: {int(remaining_h)}h {int(remaining_m)}m")
        if remaining <= 1800:
            print("⚠️ 剩餘時間不足30分鐘，建議停止或儲存進度！")
        time.sleep(300)

threading.Thread(target=monitor_gpu, daemon=True).start()

# %%
# ===========================
# 1. 安裝環境
# ===========================

# Kaggle 預裝 PyTorch + CUDA，通常不需要重裝
# 如果遇到版本不匹配，取消下面兩行的註解：
# !pip uninstall -y torch torchvision torchaudio
# !pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

!pip install -q numpy scipy scikit-learn pillow pandas tqdm
!pip install -q pydrive2 google-auth oauth2client
!pip install -q imgaug
!pip install -q opencv-python-headless

# %%
# ===========================
# 2. 環境變數設定
# ===========================

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import matplotlib.pyplot as plt

# %%
# ===========================
# 3. 下載 INFERENCE_COMPARISON 專案
# ===========================

REPO_DIR = "INFERENCE_COMPARISON"

if not os.path.exists(REPO_DIR):
    !git clone https://github.com/jo87jimmy/INFERENCE_COMPARISON.git
else:
    print(f"✅ '{REPO_DIR}' 已存在，跳過 clone。")

%cd {REPO_DIR}

# %%
# ===========================
# 4. 掛載 MVTec 資料集
# ===========================

CORRECT_DATA_PATH = "/kaggle/input/data-mvtec/mvtec"
LINK_NAME = "mvtec"

if os.path.lexists(LINK_NAME):
    os.remove(LINK_NAME)
    print(f"🗑️ 已移除舊的 '{LINK_NAME}' 連結。")

if os.path.exists(CORRECT_DATA_PATH):
    !ln -s {CORRECT_DATA_PATH} {LINK_NAME}
    print(f"✅ 已成功將 {CORRECT_DATA_PATH} 連結至 ./{LINK_NAME}")
else:
    print(f"❌ 錯誤：找不到 {CORRECT_DATA_PATH}，請確認 Kaggle 資料集是否已正確掛載。")

print("\n--- 檢查 'mvtec' 資料夾內容 ---")
!ls -l mvtec | head -n 10

# %%
# ===========================
# 5. 掛載 Student Model Checkpoints
# ===========================

def create_symlink(src, dst):
    """建立符號連結，若舊的已存在則先刪除"""
    if os.path.lexists(dst):
        os.remove(dst)
        print(f"🗑️ 已移除舊的連結: {dst}")

    if os.path.exists(src):
        os.symlink(src, dst)
        print(f"✅ 已成功將 {src} 連結至 {dst}")
    else:
        print(f"❌ 錯誤：找不到 {src}，請確認 Kaggle 資料集是否已正確掛載。")

# --- Student Model ---
STUDENT_CP_PATH = "/kaggle/input/student-model-checkpoints"
STUDENT_CP_LINK = "student_model_checkpoints"
create_symlink(STUDENT_CP_PATH, STUDENT_CP_LINK)

print("\n--- 檢查 Student Model 檔案 ---")
!ls -lh {STUDENT_CP_LINK}

# %%
# ===========================
# 6. 掛載 DRAEM Checkpoints
# ===========================

DRAEM_CP_PATH = "/kaggle/input/draem-checkpoints/DRAEM_checkpoints"
DRAEM_CP_LINK = "DRAEM_checkpoints"
create_symlink(DRAEM_CP_PATH, DRAEM_CP_LINK)

print("\n--- 檢查 DRAEM Model 檔案 ---")
!ls -lh {DRAEM_CP_LINK}

# %%
# ===========================
# 7. 驗證所有路徑與環境
# ===========================

print("=" * 60)
print("環境驗證")
print("=" * 60)

# 檢查 GPU
print(f"\n🖥️  GPU 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPU 名稱: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA 版本: {torch.version.cuda}")

# 檢查必要檔案
print(f"\n📁 MVTec 資料集: {'✅ 存在' if os.path.exists('mvtec') else '❌ 不存在'}")
print(f"📁 Student checkpoints: {'✅ 存在' if os.path.exists('student_model_checkpoints') else '❌ 不存在'}")
print(f"📁 DRAEM checkpoints: {'✅ 存在' if os.path.exists('DRAEM_checkpoints') else '❌ 不存在'}")
print(f"📄 main.py: {'✅ 存在' if os.path.exists('main.py') else '❌ 不存在'}")

# 列出 MVTec 物件類別
if os.path.exists('mvtec'):
    objs = sorted([d for d in os.listdir('mvtec') if os.path.isdir(os.path.join('mvtec', d))])
    print(f"\n📋 MVTec 物件類別 ({len(objs)} 個): {objs}")

# 列出可用的 checkpoint 檔案
for cp_dir in ['student_model_checkpoints', 'DRAEM_checkpoints']:
    if os.path.exists(cp_dir):
        files = os.listdir(cp_dir)
        print(f"\n📋 {cp_dir} ({len(files)} 個檔案):")
        for f in sorted(files)[:10]:
            print(f"   - {f}")
        if len(files) > 10:
            print(f"   ... 共 {len(files)} 個檔案")

print("\n" + "=" * 60)

# %%
# ===========================
# 8. 執行推論比較
# ===========================

# 測試單一類別 (例如 bottle, obj_id=1)
!python main.py --obj_id 1 --mvtec_root ./mvtec --n_repeat 3

# %%
# ===========================
# 9. (選擇性) 測試全部 15 類
# ===========================

# ⚠️ 全部跑完需要較長時間，建議先用單一類別確認無誤後再執行
# !python main.py --obj_id -1 --mvtec_root ./mvtec --n_repeat 3

# %%
# ===========================
# 10. 顯示結果圖表
# ===========================

import glob
from IPython.display import display, Image as IPImage

results_dir = "./comparison_results"

if os.path.exists(results_dir):
    png_files = sorted(glob.glob(f"{results_dir}/**/*.png", recursive=True))
    print(f"找到 {len(png_files)} 張結果圖表：\n")
    for png_file in png_files:
        print(f"📊 {png_file}")
        display(IPImage(filename=png_file))
        print()
else:
    print("❌ 尚未產生結果，請先執行推論比較。")

# %%
# ===========================
# 11. 下載結果（可選）
# ===========================

# 將結果打包為 zip 方便下載
if os.path.exists(results_dir):
    !zip -r /kaggle/working/comparison_results.zip {results_dir}
    print("✅ 結果已打包至 /kaggle/working/comparison_results.zip")
    print("   可從 Kaggle Output 頁面下載。")
