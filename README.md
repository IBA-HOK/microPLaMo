# MicroPlamo — Nothing Phone (2) 向け PLaMo 3 Translate 0.8B 極限軽量化パッケージ

**Built with PLaMo.**

`pfnet/plamo-3-translate-0.8b` (890M params, BF16 = 1,698 MiB) を Nothing Phone (2)（Snapdragon 8+ Gen 1 / ARMv9 `dotprod` + `fp16`）向けに推論エンジンごと極限まで削ぎ落としたパッケージです。

## モバイル版（Android 9+ / iOS）

- Android ARM64 は基本命令セット ARMv8-A でビルドし、実行時に SDOT 対応なら SDOT、非対応なら通常の NEON を選択します。
- Android は RAM 容量と空きメモリに応じてコンテキストを 1024 / 2048 / 4096 に設定します。実際の値と CPU カーネルはモデル読み込み完了時に表示されます。
- アプリの Download / Get Model から、変換済み Q4 モデル（約 480 MiB）を取得します。端末内の safetensors 変換は不要です。SHA-256 を検証してからインストールします。
- [モデル配布ページ（P3Q v1）](https://github.com/IBA-HOK/microPLaMo/releases/tag/model-p3q-v1) にモデル・SHA-256・原本ライセンスを公開します。モデルは [PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-en) に従います。
- Android 9 は 64 ビット OS・ARM64 ABI の端末が対象です。低 RAM 端末での動作を保証するものではありません。

## 構成ファイル

- `engine/plamo3_nano.h`, `engine/plamo3_nano.cpp` — ゼロ依存・単一ファイル C++17 推論エンジン（`strip` 後 **35 KB (`-Os`) / 59 KB (`-O3`)**）。PLaMo 3 固有の RMSNorm オフセット畳み込み、MQA (16Q:1KV)、14層 SWA (window=2048) + 2層 Full Attention (YaRN RoPE)、INT8 リングバッファ KV キャッシュ (8.25 MiB)、Unigram Viterbi トークナイザ、`mmap` ゼロコピー読み込みを内蔵。
- `tools/plamo3_compress.py` — PyTorch 不要（NumPy のみ）のストリーミング圧縮・量子化・語彙刈り込みツール。MSE 最適クリッピング（Q4_0 / Q3_0）および反復 Lloyd-Max 量子化（Q2_A64）に対応。
- `android_app/` — Android Studio 向け `arm64-v8a` 専用 Kotlin + JNI 動作テストアプリ（外部 UI 依存ゼロ、APK サイズ 2 MB 未満）。
- `webui/plamo3_webui.py` + `build_termux.sh` — Nothing Phone (2) の Termux または Linux 上で即座に動作テストできるモバイル対応 Web アプリ。

## クイックスタート（モデル圧縮 → 動作テスト）

### 1. 元モデルの取得と `.p3q` への変換（PC または Termux 上）

```bash
mkdir -p plamo3_ref
curl -L https://huggingface.co/pfnet/plamo-3-translate-0.8b/resolve/main/config.json -o plamo3_ref/config.json
curl -L https://huggingface.co/pfnet/plamo-3-translate-0.8b/resolve/main/tokenizer.jsonl -o plamo3_ref/tokenizer.jsonl
curl -L https://huggingface.co/pfnet/plamo-3-translate-0.8b/resolve/main/model.safetensors -o plamo3_ref/model.safetensors

# 推奨（日英・英日品質完全維持 + 最速 SIMD）: 479.6 MiB
python3 tools/plamo3_compress.py --model-dir plamo3_ref --out plamo3-q4-full.p3q --preset q4_full

# 軽量実用（64K 日英語彙 + 全面 Q4_0 SIMD）: 407.2 MiB
python3 tools/plamo3_compress.py --model-dir plamo3_ref --out plamo3-q4-jaen64.p3q --preset q4_jaen64

# 実験用極限圧縮（32K 語彙 + Q2/Q3 混在）: 215.6 MiB（※0.8B では品質劣化あり）
python3 tools/plamo3_compress.py --model-dir plamo3_ref --out plamo3-jaen-limit.p3q --preset jaen_limit
```

### 2. Nothing Phone (2) での動作テスト

#### 方法 A: Termux で即テスト（最短）
```bash
pkg install clang python
chmod +x build_termux.sh
./build_termux.sh
python3 webui/plamo3_webui.py --model plamo3-q4-full.p3q --threads 4
# スマホのブラウザで http://127.0.0.1:8080 を開く
```

#### 方法 B: Android ネイティブ APK ビルド
1. `android_app/` を Android Studio で開く（NDK + CMake 3.22.1 が必要）。
2. `Build > Build APK(s)` で `arm64-v8a` 専用の超軽量 APK を生成し、Nothing Phone (2) へインストール。
3. `.p3q` ファイルをスマホに転送し、アプリ内の「`.p3q選択`」ボタンから読み込んで翻訳テスト。


### 3. パソコン（Ubuntu / Linux）でのビルド・実行手順

Ubuntu 22.04 / 24.04 などの Linux PC では、CPU に合わせて AVX-512 / AVX2 / NEON（非対応時はスカラーへ自動フォールバック）を有効化したネイティブバイナリを数秒でビルドして実行できます。

#### ① 必要パッケージのインストール
```bash
sudo apt update
sudo apt install -y g++ python3 python3-numpy curl git
```

#### ② エンジン（CLI）のビルドと単体実行
```bash
git clone https://github.com/IBA-HOK/microPLaMo.git
cd microPLaMo

# CPU最適化ビルド（x86_64 AVX2/AVX512 または ARM64 NEON、自動フォールバック内蔵）
chmod +x build.sh
./build.sh --target-device=desktop

# 使用中の SIMD / スケジューラ / 推奨スレッド数を確認
./plamo3_nano --show-profile

# 単発翻訳（英語 -> 日本語・丁寧語）
./plamo3_nano -m plamo3-q4-full.p3q -s en -t ja -f polite -j 4 -p "Nothing Phone (2) runs local LLMs very fast."

# 4段落同時並列翻訳（Continuous Batching）
./plamo3_nano -m plamo3-q4-full.p3q -s en -t ja -j 4 -B "First paragraph.|||Second paragraph.|||Third paragraph.|||Fourth paragraph."
```

#### ③ 既存の `.p3q` を最速レイアウト（`Q4_0_R4`）へ無劣化再配置する場合
```bash
./plamo3_nano -R old_q4.p3q plamo3-q4-r4.p3q
```

#### ④ ブラウザ UI（WebUI）で使う場合（レイアウト保持 PDF 翻訳対応）
```bash
# レイアウト保持（図表そのまま）日本語PDF書き出しを使う場合は PyMuPDF を導入（未導入時は自動でテキストPDFへフォールバック）
pip install pymupdf

g++ -std=c++17 -O3 -march=native -shared -fPIC -pthread engine/plamo3_nano.cpp -o libplamo3_nano.so -lm
python3 webui/plamo3_webui.py --model plamo3-q4-full.p3q --threads 4
# ブラウザで http://127.0.0.1:8080 を開く
```

### 4. PDF 翻訳の 2 モード（Android / iOS / Ubuntu PC 共通）
「PDF翻訳」から、用途に応じて 2 種類の出力モードを選択できます。
1. **テキスト表示モード**：従来通り翻訳結果を画面にストリーミング／並列表示し、`.txt` として保存できます。
2. **レイアウト保持・日本語PDF出力モード（図表そのまま）**：元 PDF の図・グラフ・写真・表・段組みレイアウトを維持したまま、元のテキスト領域だけを白抜きして翻訳済みの日本語テキストを自動サイズ調整で上書きし、`MicroPlamo_translated.pdf` として保存します（Android 12未満など座標取得に非対応の環境では自動で A4 テキストPDF書き出しへフォールバックします）。

## 実測ベンチマーク（2 vCPU 環境・`plamo3-nano` `-O3`）

| プリセット | ファイルサイズ | 語彙数 | 読み込み | 推論速度 | 日英/英日品質 |
|---|---:|---:|---:|---:|---|
| 公式 BF16 | 1,698.2 MiB | 107,520 | — | — | 基準 |
| 公式 GGUF Q4_K_M | 546.6 MiB | 107,520 | — | — | 高品質 |
| **`q4_full`（推奨）** | **479.6 MiB** | **107,520** | **71 ms** | **19.4–20.8 tok/s** | **劣化ほぼなし・慣用句も自然** |
| **`q4_jaen64`（軽量実用）** | **407.2 MiB** | **64,000** | **43 ms** | **21.2–22.5 tok/s** | **日常・技術文良好（一部専門カタカナで崩れ）** |
| `jaen_balanced` (Q3 MLP) | 326.6 MiB | 48,000 | 28 ms | 7.3–7.9 tok/s | 専門語・慣用句で劣化 |
| `jaen_ultra` (Q2 MLP) | 239.4 MiB | 36,000 | 20 ms | 7.3–7.8 tok/s | 破綻（他言語混入あり） |
| `jaen_limit` (Q2/Q3) | 215.6 MiB | 32,000 | 19 ms | 6.4–6.8 tok/s | 破綻（繰り返しループ） |
