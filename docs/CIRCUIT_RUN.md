# 物理回路から実行する

## 回路の範囲

GrossとTwo-Grossの両方で、待機 (I)、ブロック内測定 (M(Y₁))、ブロック間測定 (C(X₁⊗X₁)) を、長距離・最近接の2接続で生成します。標準のラウンド数はGrossが10、Two-Grossが18です。構成は [Tour de gross, §2.2–2.4・付録A.4–A.5](https://arxiv.org/html/2506.03094v1#S2) に基づく独立再構成です。IBMの未公開回路と同一とはみなしません。

回路生成は検出器と論理観測量を含み、無雑音で全ビットが所定の値をとることを確認します。最近接版のルーティングでは必要に応じてSWAP、CXSWAP、CZSWAPを使用します。(M/C) の最近接版はTFIM感度表のノイズ箇所数に使った貪欲ルートです。歴史的な1%表のGross近距離 (M) は別ルートだったため、このコマンドの結果とは直接同一になりません。

## モデル生成

```sh
python -m pip install -r requirements-circuit.txt
python -m bb_repro.circuit build --code gross --instruction I --architecture long-range --require-archived-counts --double-probe --output results/gross_i_long
```

実行時に `ideal.stim`、検出器誤りモデルから作った多重度付き (H/A) 行列の `model.npz`、回路・モデルの指紋とゲート数を含む `model.json` ができます。元の待機・ゲート等を同じ等確率 (q=p/15) の基本誤りで表し、同じ検出器・観測量を反転させる基本誤りを多重度付きでまとめます。サンプリングでは効果のない基本誤りも含め、復号は圧縮グラフ上で行います。非圧縮Relay-BPと同じ復号結果を保証するものではありません。

- `--ideal-only` は回路と箇所数の確認まで。大きい近距離モデルでは最初にこれを試してください。
- `--write-noisy` は整数多重度を求めるための小さいプローブ確率でのStim回路とDEMも保存します。実際のサンプル確率は次の `decode` で指定します。
- `--require-archived-counts` は、標準ラウンド数で保存済みの箇所数と一致しなければ停止します。これは全ショットの結果一致を意味しません。
- 追加待機が多い標準サイズの最近接回路はRAMを大きく使います。25,000,000以上の待機箇所を持つ回路のモデル生成には明示的に `--allow-large` を指定します。このフラグはメモリに収まることを保証しません。

## 指定した全ショットを復号する

物理誤り率で直接試す場合：

```sh
python -m bb_repro.circuit decode --model results/gross_i_long --p 0.0035072951739618407 --prior-p 0.0015 --shots 517 --output results/gross_i_low
```

上は保存済み1%試験と同じ物理確率・試行回数で**新しい**入力を生成する例です。論文の逐次判定の結果を無条件に再現する例ではありません。独立な誤りから試行ごとの重みを二項分布で選び、同じ重みの誤り配置を一様にサンプルします。復号前の初期事前確率は `--prior-p` で固定でき、省略すると物理誤り率と合わせます。

故障スペクトルを固定重みで測る場合は `--fixed 260:10 --fixed 300:10` のように重みと試行数を指定します。保存済みのTwo-Gross長距離 (M/C) と同じ重み別試行回数すべてを新規に回すには、それぞれ `--cohort M`（723 shot）、`--cohort C`（1,532 shot）を使えます。例：

```sh
python -m bb_repro.circuit build --code two-gross --instruction M --architecture long-range --require-archived-counts --output results/tg_m_long
python -m bb_repro.circuit decode --model results/tg_m_long --cohort M --prior-p 0.0015 --output results/tg_m_fresh
```

同じ出力先・同じ条件で再実行すると、すでにSQLiteに保存したショットを飛ばし、未完了分だけ復号します。複数プロセスで同じ出力先には書き込まないでください。(Hê) がシンドロームに合わない、または (Aê) が観測量の反転に合わないときに失敗と数えます。完了後の `summary.json` には試行数、失敗数と設定が残ります。

同じ入力の再復号には、完成済みの `shots.sqlite` と同じモデルを指定します：

```sh
python -m bb_repro.circuit decode --model results/gross_i_long --replay-run results/gross_i_low/shots.sqlite --prior-p 0.0015 --output results/gross_i_replayed
```

このモードは乱数で入力を作り直さず、保存された全試行の故障番号を使います。LinuxのNVIDIA GPU環境では [CUDA-Q QEC](https://nvidia.github.io/cudaq-qec/components/qec/decoders.html) を `requirements-cudaq.txt` で追加し、`--backend cudaq` を選べます。この分岐はFP64・1ショットずつの参照実装で、このPJを組み直したWindows機では未実測です。CPUとGPUが同じ訂正を返すことは前提にしません。

## 新しいデータで条件付きTFIM推定を更新する

Two-Gross長距離 (M/C) の両ランが完了したら、同じ回路で得た新しい重み別結果から失敗スペクトルを再推定できます：

```sh
python -m bb_repro --fresh-mc results/tg_m_fresh/summary.json results/tg_c_fresh/summary.json --out-dir results/tfim_from_fresh_mc
```

この操作が更新するのはTFIM 99%のTwo-Gross (M/C) 入力です。他の命令、ルーティング箇所数、代表 (I/M) の1%表は既存入力のままです。(U) の新しい復号データ、(T) 状態工場、TFIM全体の一体的な雑音付き実行はこの回路版の範囲外です。

## 歴史的な値との照合

標準ラウンド数の12条件（2符号・3命令・2接続）で、理想回路の決定性と、表の集計に使ったゲート・待機等の箇所数との一致を確認しました。さらに長距離のGross (I/M) とTwo-Gross (M/C) では、再生成した (H/A) の列順・内容と全多重度が保存済みモデルと一致しました。CPUでの試走と保存した入力の再復号は確認済みですが、全条件での大規模復号は実行していません。

Gitに入るのは生成・復号コードと小さな集計入力です。歴史的な全ショットの厳密な再演には、同じ順の故障入力・復号器設定とビルドが必要です。元の生データ、課金・予約用のコード、資格情報は含みません。
