# tennis-pose-analysis

テニスの壁打ち動画を、毎回同じ形式でフォーム分析用の素材に分解するための実験プロジェクトです。

## 目的

最初のゴールはフォーム改善の結論を自動で出すことではなく、動画から以下を安定して生成することです。

- 代表フレーム
- 骨格重ね動画
- 関節座標 CSV
- 簡単な分析メモ

後ろからの撮影でも使えるようにしますが、単眼動画のため体の開きや奥行き方向の動きは参考値として扱います。

## セットアップ

```bash
uv sync
```

## 実行

```bash
uv run tennis-pose-analysis analyze videos/my-kabeuchi.mp4
```

初回確認など、短い範囲だけ処理したい場合:

```bash
uv run tennis-pose-analysis analyze videos/my-kabeuchi.mp4 --max-seconds 30
```

出力先は既定で `outputs/<動画ファイル名>/` です。

```text
outputs/my-kabeuchi/
  annotated.mp4
  pose.csv
  timeline.csv
  segments.csv
  labels.json
  summary.md
  frames/
```

## 区間候補の生成

`analyze` 後に、`pose.csv` から候補区間を作れます。

```bash
uv run tennis-pose-analysis segment outputs/my-kabeuchi --force
```

現状の自動分類は、後で手修正するための粗い候補です。サーブは手首が頭上に上がる動き、ストロークは腕の横方向の大きな動き、ボレーは比較的コンパクトな動きとして判定しています。

## ラベリング Web UI

候補区間を動画上で確認しながら修正できます。

```bash
uv run tennis-pose-analysis web outputs/my-kabeuchi --port 8765
```

ブラウザで `http://127.0.0.1:8765` を開きます。

できること:

- 骨格重ね動画の再生
- `serve` / `stroke` / `volley` の 3 レーンタイムライン表示
- `serve:1` / `stroke:3` のような種目別インデックス表示
- `serve` / `stroke` / `volley` / `unknown` の手修正
- 高密度解析したい区間の `代表` マーク
- 現在位置から手動区間を追加
- `segments.csv` と `labels.json` への保存

## 代表区間の高密度解析

Web UI で `代表` にした区間だけ、元動画から切り出して高 fps で再解析できます。

```bash
uv run tennis-pose-analysis analyze-representatives outputs/my-kabeuchi \
  --video videos/my-kabeuchi.mp4 \
  --sample-fps 30 \
  --padding-seconds 1
```

特定の区間だけ呼ぶ場合:

```bash
uv run tennis-pose-analysis analyze-representatives outputs/my-kabeuchi \
  --video videos/my-kabeuchi.mp4 \
  --select serve:1 \
  --select stroke:3 \
  --sample-fps 30
```

出力先:

```text
outputs/my-kabeuchi/deep/
  serve/serve-001/
  stroke/stroke-003/
  volley/volley-001/
```

## メモ

- `videos/` と `outputs/` は Git 管理外です。
- 撮影角度、距離、画角をそろえるほど日ごとの比較がしやすくなります。
