# Pixel-V3 72時間本番学習 運用ガイド

## 1. 任意の中断・再開（コントロールパネル GUI）
- 起動: `PIXEL_RUN_DIR=./runs/flagship_72h python pixel_lab/control_panel.py`
- **「⏸ 一時停止してGPUを解放 (Pause)」**:
  - 現在のステップ完了時（約1〜2秒）にモデル重み・Muon/AdamW状態・累積学習時間・データ読込位置を `<PIXEL_RUN_DIR>/checkpoint_resume.pt` に原子的保存し、**プロセスを終了してGPU VRAMを100%解放**します。
  - 一時停止中は累積学習カウントも完全に止まります。PC再起動や別作業を行っても問題ありません。
- **「▶ 学習を再開する (Resume)」**:
  - 直前のステップ・学習率スケジュール・データ位置から一切のロス無く再開します。
- **「🏁 ここで学習終了＆最終保存」**:
  - 72時間完了前でも、安全に最終モデル（`checkpoint_final`）を書き出して終了できます。

## 2. データ配置とストレージ設計
大容量の学習コーパスやチェックポイントは `PIXEL_DATA_DIR` / `PIXEL_RUN_DIR`（HDD 等も可）に配置できます：
- 学習コーパス: `<PIXEL_DATA_DIR>/packed/`
- チェックポイント・ログ: `<PIXEL_RUN_DIR>/`
  - `checkpoint_resume.pt`（再開用フル状態、原子的上書き）
  - `checkpoint_best/` / `checkpoint_latest/`（Hugging Face 形式 `config.json` + `model.safetensors`）
  - `milestone_06h/`, `milestone_12h/`, ...（6時間ごとのスケーリング記録用スナップショット）
- 学習中はシャードを1つずつバックグラウンドで RAM へシーケンシャル先読みするため、HDD でもランダムシークを発生させず高い GPU 使用率を維持します。

## 3. 途中チェックポイントでの文章生成テスト
```bash
python pixel_lab/test_generate.py --ckpt ./runs/flagship_72h/checkpoint_best
```

## 4. ベンチマーク評価
```bash
python pixel_lab/evaluate.py --ckpt_dir ./runs/flagship_72h/checkpoint_best --data_dir ./data/packed --out_json ./runs/flagship_72h/eval_report.json
```
