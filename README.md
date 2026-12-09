# one-image-vtuber — 一枚絵から VTuber モデルへ

> **β版です。** 自動で作ったモデルは、作者の 1 体目のモデル（Claude Code の Opus 5.5・思考「超高」に、独自の仕組みで首・口・メガネを 1 つずつ微調整させたもの。下の「作例の記録」）に、まだ及びません。見た目は改善中です。気づいたことは [Issue](../../issues/new/choose) で教えてください。

**English summary.** A free, end-to-end workflow for turning a single anime illustration into a Live2D model you can
stream with, without hand rigging in Cubism Editor: AI layer separation with
[See-through](https://github.com/shitagaki-lab/see-through) on a free Kaggle GPU, a helper that redraws the missing
parts (closed eyes, open mouth, the forehead under the bangs) with PixAI and packs everything into a PSD that
[psd2live](https://github.com/tsunehimatoi/psd2live) rigs as it is, and a finishing tool that fixes how the ears and
the jaw line look when the head turns. Double-click `.bat` files for people who don't code; the same commands
(`python -m redraw`, `python -m finish`) for AI agents. The scripts and the AI harness that fine-tuned the first
model part by part (Claude Opus 5.5, extra-high effort) are kept as a record. Docs are in Japanese. Windows, Python 3. MIT license. **Beta:** the automatic result does not yet match
that AI-fine-tuned first model.

---

一枚絵から、Cubism Editor で手作業のリギングをせずに、配信できる Live2D モデルを作るための手順と道具です。**無料のソフトとサービスだけ**で作れます。

このリポジトリの道具は 2 つです。

- **描き直し補助**（`描き直し1〜3.bat`）：AI のレイヤー分けには無い「閉じた目」「開いた口」「前髪の下のおでこ」を PixAI（または自分の PC の Stable Diffusion）で描き足し、psd2live がそのまま読める PSD にまとめる。
- **仕上げ**（`仕上げ.bat`）：psd2live のモデルで、顔を回したときの耳と、耳の横の輪郭線と、メガネを、Live2D の定番の見え方に直す。

どちらも、コードを書かない人はダブルクリックで、AI エージェント（Claude Code、Codex など）に任せる人は同じコマンドで使えます。

## 作り方の全体

| 順 | すること | 使うもの | 費用 |
|---|---|---|---|
| 1 | 絵を用意する | 正面を向いた 1 人の絵 | — |
| 2 | レイヤーに分ける | See-through（Kaggle の無料 GPU）、[kaggle/](kaggle/) のノートブック | 無料 |
| 3 | 閉じ目・開いた口・おでこを描き足し、PSD にまとめる | PixAI、または自分の PC の Stable Diffusion（GPU がある人）、`描き直し1〜3.bat` | 無料（PixAI は毎日のログインでもらえるクレジット） |
| 4 | 自動でリグを作る | psd2live 3.9.1 以降 | 無料 |
| 5 | 耳・輪郭線・メガネを仕上げる | `仕上げ.bat` | 無料 |
| 6 | 配信する | VTube Studio、または [live_web/](live_web/)（iPhone か Web カメラ → ブラウザ） | 無料（VTube Studio の無料版には制限あり） |

## 用意するもの

- Windows 10 / 11
- [Python 3](https://www.python.org/)。入れるときの最初の画面で「Add python.exe to PATH」に印を付けます。足りない部品（numpy など）は、`.bat` を初めて動かしたときに自動で入ります。
- [psd2live](https://github.com/tsunehimatoi/psd2live/releases) 3.9.1 以降（ポータブル版で動きます）
- [Kaggle](https://www.kaggle.com/) のアカウント。GPU とインターネットを使うには、電話番号の確認が要ります。
- [PixAI](https://pixai.art/) のアカウント（手順 3 で使う。描き直さないなら要りません）
- このリポジトリ：GitHub の「Code → Download ZIP」で落として展開します。

## 1. 絵を用意する

正面を向いた 1 人の絵を用意します（webp・png・jpg）。確かめたのは 1024×1536 の絵です。

### 向いている絵・向かない絵

どんな絵でもうまくいくわけではありません。PixAI で公開されている絵 5 枚で試した結果です（2026 年 12 月）。

| 絵 | 結果 |
|---|---|
| 正面を向き、両目を開け、口を閉じている（小さく笑う程度まで） | ○ 首振り・まばたき・口まで動きます。背景があっても、きれいに消えます |
| 腕を上げている | △ 顔は動きますが、腕が画面の端で途切れます |
| ウインクしている、口を大きく開けている | × 閉じた片目は開きません。開いた口は、描き直さないと、ふだんの顔で消えます。上や下を向くと顔が崩れます |
| 細い髪が何本も目の上を横切っている、手が顔にかかっている | × レイヤーに分ける段階で、目や口がにじみます。ないはずのメガネが作られることもあります（目と目のあいだに前髪の束が下りていても、両目がはっきり見える絵は動きました） |

元の絵は「正面・両目を開ける・口を閉じる・顔に何もかからない」がいちばんうまくいきます。

## 2. レイヤーに分ける（See-through を Kaggle で動かす）

1. Kaggle で「Create → New Notebook」を開き、「File → Import Notebook」で [kaggle/see-through_1280.ipynb](kaggle/see-through_1280.ipynb) を読み込みます。
2. 右側の設定で、Accelerator を「GPU T4 x2」、Internet をオンにします。
3. 「Add Input → Upload」で、手順 1 の絵を上げます（非公開のままで大丈夫です）。
4. 「Save Version → Save & Run All」で実行します。3 つの乱数（シード）で分けるので、1 時間ほどかかります（1 つ約 20 分）。
5. 終わったら、その版の「Output」から `seethrough_out.zip` を落として展開します。`out/seed42/input.psd` など、シードごとに PSD が 1 つずつできます（`input_depth.psd` は使いません）。

目・口・髪の分け方がいちばんきれいなものを 1 つ選びます。迷ったら `seed42` で構いません。

## 3. 閉じ目・開いた口・おでこを描き足す（PixAI）

See-through のレイヤーには、閉じた目・開いた口・前髪の下のおでこがありません。PixAI の「リペイント」で描き足します。

1. **下絵を作る：** 元の絵と、選んだ `input.psd` を、まとめて `描き直し1_下絵.bat` のアイコンの上に落とします。`work/redraw/` に、パーツごとのフォルダ（閉じ目、口「あ」、前髪の下のおでこ）ができます。
2. **描き直す：** 各フォルダの `手順.txt` のとおりに、PixAI の「リペイント」で描き直します。気に入った絵を、そのフォルダの `in` に保存します。
3. **取り込む：** `描き直し2_取り込み.bat` をダブルクリックします。ずれと肌の色を直し、塗った所の中だけを切り出します（`result_<名前>.png`）。並べて比べる画像 `compare_<名前>.png` も出ます。
4. **PSD にまとめる：** `描き直し3_PSDにまとめる.bat` をダブルクリックします。`work/redraw/` に `model.psd` ができます。見比べる画像 `model_preview.png`（元の絵｜PSD｜閉じ目と開いた口）も出ます。

**PixAI の代わりに、自分の PC で自動で描く（GPU がある人）：**

- 用意：[Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge)（無料）を `--api` 付きで起動しておく。アニメ絵のモデル [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0)（6.9 GB、CreativeML Open RAIL++-M）を、Forge のモデルのフォルダに入れる。GPU のメモリ 8 GB で確かめました（描く間は、ほかの重いアプリを閉じてください）。
- 手順 2 の代わりに、`描き直し1b_自動で描き直す.bat` をダブルクリックします。パーツごとに 4 枚ずつ、`in` に `auto_<番号>.png` が入ります。
- そのあとは手順 3・4 と同じです。取り込んだ `result_auto_<番号>.png` のうち、使いたい 1 枚だけを残し、ほかは消してから手順 4 に進みます（`compare_auto_<番号>.png` で見比べられます）。
- 閉じ目と開いた口は PixAI と同じくらいの出来です。おでこは PixAI のほうがきれいなことがあります（変な影や、2 組目の眉が描かれたら、おでこだけ PixAI で描き直してください）。

- 描き直さなかったパーツは入りません。1 と 4 だけでも `model.psd` はでき、閉じ目と開いた口は psd2live が自動で作ります。ただし、自動の口はほとんど開きません。細い口や、もとから開いている口は、ふだんの顔で見えなくなることがあります。口「あ」だけでも描き直すことをすすめます。
- 塗った所の外まで描き直された絵（髪型や顔の位置まで変わった絵）と、肌の色が大きく違う絵は、理由を表示して取り込みません。PixAI の「元画像の色味に合わせる」をオンにして描き直してください。
- フォルダに取り込んだ絵が何枚あっても、いちばん新しい 1 枚を使います。
- 口は「あ」だけを描きます。psd2live は開いた口の絵 1 枚から、い・う・え・お の形を作ります。

`model.psd` でしていること（psd2live 3.9.1 で確かめた。くわしくは [docs/plans/2026-12-06-psd-v1.md](docs/plans/2026-12-06-psd-v1.md)）：

- 元の絵の大きさで作り、見えている画素の色を元の絵に寄せる（See-through は縮めて処理するので、そのままだとぼやける）。
- 両目・両耳・眉を左右のレイヤーに分ける。psd2live の左右はキャラから見た側なので、画面の左が `-r`。
- 黒目を白目の上に並べ替える。See-through は黒目を白目の下に置くので、そのままだと psd2live で目が白く抜ける。
- 閉じ目は `eye close`、口「あ」は `mouth open`、元の口は `mouth close`。どれも肌を抜いて、絵だけにする。
- おでこは、顔のレイヤーの前髪に隠れた所だけを、描き直した絵にする。

## 4. 自動でリグを作る（psd2live）

1. psd2live を開き、`model.psd` をウィンドウに落とします。プリセットは、まず既定のままで構いません。
2. 「レイヤー」パネルで、各レイヤーのタグ（パーツと左右）を見ます。違っていれば、クリックして直します。
3. プレビューに切り替えて、まばたき・口・首振りを見ます。
4. Ctrl+S で `.psd2live` として保存します。

首に白っぽい輪が見えるときは、See-through が服の襟の後ろ側を首の手前に描いています。psd2live で服と首を選び、「前後に分層」で直せます（psd2live の手引き書の「前後に分層」）。

## 5. 耳・輪郭線・メガネを仕上げる

psd2live の自動リグは、顔を回すと奥の耳が出てきて、手前の耳が隠れます（作例 4 体すべて。[調査結果](docs/design/2026-12-05-phase0-findings.md)）。メガネは顔の曲面に貼られるので、横を向くとフレームが曲がって細くなり、上下を向くと目から大きくずれます。仕上げで、Live2D の定番の見え方に直します。

1. psd2live でモデルを開きます。
2. psd2live の 設定 → MCP で「MCP サービスを有効にする」に印を付け、「適用して再起動」を押します。
3. `仕上げ.bat` をダブルクリックします。初回だけ、同じ画面の「アクセストークン」をコピーして貼り付けます。
4. 前後の比較画像が開きます。気に入ったら psd2live で保存します（Ctrl+S）。戻すときは、psd2live の履歴で「仕上げの前」を選びます。

直すもの：奥の耳（頬の裏へ隠す）、手前の耳（輪郭から離さない）、耳の横の輪郭線（手前側で薄くする）、メガネ（曲げずに頭に付け直し、どの角度でも目の上に乗せる）。耳やメガネの無いモデルでは、飛ばしたことを表示します。メガネを直すと、メガネのレイヤーのタグが headwear に変わり、リグを一度作り直します（数分かかります）。

### プラグイン版（試作：奥の耳だけ）

`plugin/` は、奥の耳を隠す psd2live のプラグインです。psd2live の「モディファイア」として入るので、モデルを作り直しても消えず、psd2live の画面でオン・オフと強さを変えられます。手前の耳と輪郭線は、まだ `仕上げ.bat` だけです。

- 組み立てには、完全な JDK 21 と Gradle が要ります。psd2live を `JAVA_HOME` と `GRADLE_HOME` を付けて起動し、psd2live の MCP の `plugin_dev_register` → `plugin_dev_build` → `plugin_dev_export` で配る形の ZIP にします。AI エージェントに頼むと楽です。
- できた ZIP には psd2live の部品（GPL-3.0）が入ります。**ZIP を人に配るときは GPL-3.0** になります。`plugin/` のソース自体は MIT です。
- 確かめた範囲と作り方の詳細：[docs/plans/2026-12-06-plugin-v1.md](docs/plans/2026-12-06-plugin-v1.md)

## 6. 配信する

- **VTube Studio：** psd2live の「ファイル → 形式を指定して書き出し → VTube Studio…」で書き出し、できたフォルダを丸ごと VTube Studio の `Live2DModels` に入れて、VTube Studio を起動し直します。PC 版の無料版は、iPhone からの受信が 5 分で切れます。
- **iPhone か Web カメラ → ブラウザ（無料・時間制限なし）：** [live_web/README.md](live_web/README.md)。iPhone 版 VTube Studio の顔の動き、または PC の Web カメラで読み取った顔の動きを、ブラウザの Live2D に流します。psd2live の Web 書き出しを使い、OBS のブラウザソースで映します。声の口パクにも対応しています。

## AI エージェントから使う

**全部を任せるとき：** エージェントに [skills/one-image-vtuber/SKILL.md](skills/one-image-vtuber/SKILL.md) を読ませ、「この絵からモデルを作って」と頼みます（Claude Code と Codex は、リポジトリの `CLAUDE.md`・`AGENTS.md` から自動でたどります）。エージェントは工程ごとに止まって画像を見せるので、見て「よい」と言ってから次へ進みます。アカウントのログインと PixAI で描く所は、人がします。失敗から分かった決まりは [ノウハウ集](skills/one-image-vtuber/references/knowhow.md) にためています。

`.bat` と同じことをコマンドでできます。リポジトリ直下で実行します（必要な部品：`pip install -r requirements.txt`）。

```powershell
python -m redraw guide <元の絵> <See-throughのPSD>   # 下絵（work/redraw/）
python -m redraw auto --model animagine -n 4        # PixAI の代わりに、Forge（--api）で描き直す
python -m redraw import                               # in フォルダの絵を取り込む
python -m redraw psd                                  # model.psd にまとめる
python -m finish.rig <model.psd> <保存先.psd2live>     # psd2live に取り込み、自動リグを作って保存する（画面を使わない）
python -m finish --token <トークン>                   # 開いているモデルの耳・輪郭線・メガネを仕上げる（環境変数 P2L_TOKEN でも可）
python -m finish --open <モデル> --save <保存先>      # モデルを開いて仕上げ、うまくいったら保存する
python -m finish.review --open <モデル> --orig <元の絵>  # 確認用シート（正面・上下左右・斜め・閉じ目・開いた口を 1 枚に）
```

- どれも `--out <フォルダ>`（置き場所）と `--no-view`（終わったあとフォルダや画像を開かない）が使えます。くわしくは `--help`。
- psd2live は、画面を出さずに起動できます：`PSD2Live.exe mcp --port 23871 --token <英小文字と数字だけの 36 文字> --store <フォルダ> --profile full`。同じトークンを `P2L_TOKEN` に入れます。終わったら止めてください。
- テスト：`python -m unittest discover -s tests`
- Kaggle のノートブックを作り直す：`python kaggle/make_notebook.py`

## うまくいかないとき

| 症状 | 原因と対処 |
|---|---|
| `.bat` を開くと「Windows によって PC が保護されました」と出る | インターネットから落とした ZIP なので、Windows が警告しています。ZIP を展開する前に、ZIP を右クリック →「プロパティ」→ 下の「許可する」に印 →「OK」としてから展開すると、出なくなります |
| 黒い画面に「Python が見つかりません」と出る | Python が入っていません。[python.org](https://www.python.org/) から入れ、最初の画面で「Add python.exe to PATH」に印を付けてから、もう一度ダブルクリックします |
| 描き直した絵が取り込まれない | 表示された理由を見てください。位置のずれ（顔や髪型まで変わった）は、塗る範囲を `手順.txt` のとおりにして描き直す。色のずれは、PixAI の「元画像の色味に合わせる」をオンにする |
| 首に白っぽい輪が見える | See-through の分け方。psd2live の「前後に分層」で直す（手順 4） |
| 閉じ目に、うすいまぶたの線や髪の切れ端が残る | PixAI が描き直した絵の線。気になるときは描き直すか、psd2live の描画モードで消す |
| 仕上げで「psd2live につながりません」 | psd2live の 設定 → MCP でサービスをオンにして「適用して再起動」（ポート 23871） |

## 分かっている課題・確かめた範囲

- 確かめたのは、Windows 11 と psd2live 3.9.1 で、作者のキャラ 1 体と、psd2live の作例 4 体、PixAI で公開されている絵 5 枚です。macOS・Linux は確かめていません。
- 自動の描き直し（Forge）のおでこは、PixAI のほうがきれいなことがあります。開いた口は、舌が大きく見える絵が出ることがあります。
- 自動の描き直し（Forge）は、当たり外れがあります。PixAI の絵 5 枚で、パーツごとに 2 枚ずつ描かせた結果です：開いた口は 4 枚の絵で使える絵が出ました。閉じ目は、目が閉じていない絵、まぶたの色が合わない絵、取り込めない絵が出ました。`compare_auto_<番号>.png` を必ず目で見て、だめなら閉じ目は描き直さず psd2live の自動に任せてください（描き直した絵を `in` から消します）。
- 褐色の肌の絵では、自動で描いた口とおでこが、すべて「肌の色が違いすぎる」とはじかれました。
- 向かない絵（ウインク、顔にかかる髪、上げた腕。上の「向いている絵・向かない絵」）は、描き直しても直りません。
- 閉じ目に、うすいまぶたの線や髪の切れ端が残ることがあります（上の「うまくいかないとき」）。
- 首の白っぽい輪は、自動では直りません。psd2live の「前後に分層」で直します。
- 仕上げの輪郭線は、耳の横が髪に隠れているモデルでは、効き目を目で確かめられていません。
- 仕上げのメガネは、メガネが 1 枚のレイヤー（See-through の `eyewear`）のときだけ直します。確かめたのは作者のキャラ 1 体です。See-through が顔や髪にメガネのうすい跡を残すことがあり、大きく横を向くと、その跡が見えることがあります。
- live_web の Web カメラは、描いた顔（作者のキャラを向きを変えて描いた絵）で、向きと目の左右の符号を確かめました。人の顔の本物のカメラでは、まだ十分に確かめていません。逆に動くときは、画面の「反転」の印で直せます。
- 「作例の記録」のスクリプトは、1 体目のキャラ専用です。そのままでは、ほかのキャラに使えません。

不具合や、うまくいかなかったことは、[Issue](../../issues/new/choose) で教えてください。安全に関わる問題は [SECURITY.md](.github/SECURITY.md) の方法で知らせてください。

## 道具の決めごと（設計）

なぜこの形にしたか、何を確かめたかは `docs/` にあります。

- [docs/design/2026-12-05-recommended-workflow.md](docs/design/2026-12-05-recommended-workflow.md)：推奨ワークフローと 2 つの道具の設計
- [docs/design/2026-12-05-phase0-findings.md](docs/design/2026-12-05-phase0-findings.md)：psd2live 3.9.1 の調査結果（作例 4 体）
- [docs/plans/](docs/plans/)：仕上げ、描き直し、PSD にまとめる部分の、それぞれの計画と結果

## 作例の記録（1 体目を AI に微調整させたとき）

この道具を作る前に、1 体のキャラを、Claude Code（Opus 5.5・思考「超高」）に独自の仕組み（下の「作る AI と判定する AI」）で 1 パーツずつ微調整させて作りました。そのときのスクリプトと記録を残してあります。**キャラ専用の座標や範囲が多く、そのままでは他のキャラに使えません。** 読み物として、または上級者が自分で直して使うためのものです。作例キャラの絵は入っていません。

作業の詳しい記録（数値、ハマったところ、教訓）は [docs/workflow.md](docs/workflow.md) にあります。

| 段階 | 中身 | 主な道具 | このリポジトリ |
|---|---|---|---|
| S1 素材 | 拡大、AI でレイヤー分け、パーツの切り出し、隠れ部分の描き足し、PSD 化 | Real-ESRGAN、See-through、PixAI | `examples/s1_material/`、`harness/tools/psd_writer/` |
| S2 リグ | PSD の名前を psd2live の規則に変換 → 自動リグ → 焼き込み | psd2live 3.8（CLI / MCP サーバー） | `harness/tools/p2l_*.py` |
| S3 調整 | メガネ・鼻・耳・首・口の調整、VTS 用に書き出して修正 | Blender（3D の参考頭）、Cubism Core（VTS に同梱のもの） | `harness/tools/*_fit.py`、`s3_rebuild.py`、`skills/live2d-3d-reference/` |
| 確認 | 確認用シートを作り、別の AI に判定させる | Claude Code のサブエージェント | `harness/QUALITY_BAR.md`、`harness/*review*.py`、`.claude/agents/` |
| 配信 | VTS で配信、または iPhone → ブラウザ | VTube Studio、OBS | `harness/tools/vts_pose.py`、`live_web/` |

### 記録のスクリプトに要るもの

上の「用意するもの」に加えて：

- Python 3.11：`pip install -r requirements.txt`（`render_review.py` は、さらに `playwright install chromium`）
- Node.js（PSD の書き出し用）：`cd harness/tools/psd_writer && npm ci`
- psd2live のポータブル版を `psd2live/app/` に展開（`psd2live/app/PSD2Live.exe`）。別の場所なら環境変数 `P2L_EXE`。動作確認は 3.8.4
- [VTube Studio](https://store.steampowered.com/app/1325860/)（Steam 版）。インストール先が既定と違うときは `VTS_DIR`
- [Blender](https://www.blender.org/)（耳の 3D 測定）：PATH に無ければ `BLENDER` に blender.exe のパス
- [Real-ESRGAN ncnn-vulkan](https://github.com/xinntao/Real-ESRGAN/releases)：`harness/tools/realesrgan/` に展開
- 任意：[Anime2.5DRig](https://github.com/852wa/Anime2.5DRig)（S0 の試作と `render_review.py` のプレビュー。リポジトリ直下に clone）

### フォルダ

```
input/                 元の絵と PixAI の差分を置く（git 管理外）
work/                  作業ファイルと出力（git 管理外）。スクリプトはここに読み書きする
redraw/  finish/       描き直し補助と仕上げ（上の推奨ワークフローの道具）
kaggle/                See-through を Kaggle で動かすノートブック
harness/
  QUALITY_BAR.md       合格基準（判定役の AI に渡すもの）
  render_review.py     PSD の確認用シート（素材・正面の差分・動き）
  p2l_review.py        psd2live 自身の描画で確認用シート
  tools/               S2・S3 のスクリプト（下の表）
examples/s1_material/  S1 の素材スクリプト（作例キャラ専用。読み物として）
skills/one-image-vtuber/      一枚絵からモデルを作る全体の進め方（エージェント用のスキル。確認ポイントとノウハウ集つき）
skills/live2d-3d-reference/   3D の参考頭で見え方を合わせる方法（Claude Code のスキル）
.claude/agents/        作業役と判定役のサブエージェント定義
live_web/              iPhone か Web カメラ → ブラウザの Live2D（OBS のブラウザソース用）
docs/                  設計、計画、作業の記録
```

スクリプトは、どれもリポジトリ直下から実行します。各ファイルの先頭に、使い方と「なぜそうしたか」を書いてあります。

### S1 素材

1. 元の絵を `input/original.webp` に置き、Real-ESRGAN で 2 倍に拡大します（`realesr-animevideov3`）。
2. See-through を Kaggle で回します（上の手順 2）。パーツごとに良いシードを選びます。
3. パーツを切り出し、隠れ部分を描き足します。`examples/s1_material/` が作例での実際の手順です（顔 → 髪 → 口・首・服 → 合成）。
   - **見えている画素は、いつも元の絵から取る。** AI が出した画素は、隠れている部分の描き足しだけに使う。
   - AI 分けの弱点（虹彩の色が変わる、メガネや前髪の影が顔に焼き込まれる、首がシャツの上に来るなど）は [docs/workflow.md](docs/workflow.md) を参照。
4. 結果を `work/s1/model/`（レイヤーの PNG と `layers.json`）にまとめ、PSD にします：`node harness/tools/psd_writer/build_psd.mjs <layers.json> <out.psd>`
5. 確認用シートを作り、判定役に見せます（下の「作る AI と判定する AI」）。

### S2 リグ（psd2live 3.8）

```powershell
# MCP サーバーを起動（トークンは自分で決めて work/s2/.mcp_token に保存）
psd2live/app/PSD2Live.exe mcp --port 23999 --token <トークン> --store work/s2/mcp_store --profile core
```

```powershell
python harness/tools/p2l_export.py                     # work/s1/model → work/s2/p2l_input/model_p2l.psd（名前の変換、左右の入れ替え）
python harness/tools/p2l_build.py work/s2/p2l_input/model_p2l.psd work/s2/model.psd2live
python harness/tools/p2l_neckfix.py work/s2/model.psd2live work/s2/model_baked.psd2live
python harness/p2l_review.py work/s2/p2l_input/model_p2l.psd --project work/s2/model.psd2live
```

- psd2live の左右は「キャラから見た左右」です。`p2l_export.py` で入れ替えます。
- `p2l_export.py` のレイヤー名の対応表（`NAMES`）は、作例の PSD の名前に合わせてあります。

### S3 調整と VTube Studio

素材の合成（S1 の最後）から VTS 用の書き出しまでを、決まった順でやり直すスクリプトがあります（約 25 分。S2 の MCP サーバーを起動しておく）。リグ後の調整は焼き込んだプロジェクトにしか残らないので、作り直すたびに全部やり直します。最初の 2 ステップ（`91_merge_head.py`、`92_merge_full.py`）は作例の素材用です。

```powershell
python harness/tools/s3_rebuild.py                     # 合成 → リグ → 焼き込み → メガネ → 鼻 → 耳（Blender）→ 首 → つる → 口 → VTS 書き出し
python harness/tools/s3_rebuild.py --from p2l_neckfix  # 途中からやり直す（そのステップの名前の一部を指定）
python harness/tools/vts_pose.py deploy work/s3/vts    # VTS のモデルフォルダへコピーして読み込み直す
```

- 耳の 3D 測定には `work/s3/ear3d/poses_grid.json`（リグが実際に回る角度の一覧）が要ります。作り方は [skills/live2d-3d-reference/SKILL.md](skills/live2d-3d-reference/SKILL.md) を参照。
- `vts_pose.py` は VTube Studio の API（設定の「VTube Studio API を起動」、ポート 8001）を使います。初回は VTS 側でプラグインの許可を求められます。

| スクリプト | すること |
|---|---|
| `glasses_fit.py` | メガネのレンズとフレームを、3D の剛体として 5×5 の角度キーに合わせる（鼻・耳にも使う） |
| `neck_fit.py` | 首を頭の回転に合わせてずらす（円柱の輪郭は動かさず、表面だけ） |
| `temple_fit.py` | メガネのつるを手前側だけに出し、耳の付け根で止める。耳の横の輪郭線を消す |
| `mouth_trace.py` `voice_mouth.py` `mouth_inside.py` | 口の開き方、声で動く母音、口の中の塗り |
| `mouth_seam_fit.py` `vowel_fit.py` | iPhone で口を動かす版（閉じ口の段差、母音の形） |
| `p2l_vts_fix.py` | psd2live の VTS 書き出しの修正（物理の ID の切り詰め）と、トラッキングの割り当て |
| `cubism_eval.py` | 書き出した moc3 の頂点を、VTS 同梱の Cubism Core で直接測る |
| `vts_pose.py` `vts_compare.py` | VTS で姿勢を入れて撮影し、psd2live の描画と並べる |

### 作る AI と判定する AI

作業は Claude Code（Opus 5.5・思考「超高」）で進め、品質の判定は別の AI に任せました。

- 判定基準は [harness/QUALITY_BAR.md](harness/QUALITY_BAR.md)（目標は個人勢の上位〜にじさんじ級の 2D）。
- `.claude/agents/vtuber-artist.md`（素材の手直し役）と `.claude/agents/vtuber-qa.md`（判定役）が、そのサブエージェントの定義です。
- 判定役には、確認用シート（`render_review.py` / `p2l_review.py`）、作者の言葉そのまま、受け入れ済みの制約を渡します。
- **AI の合格は、作者の合格ではありません。** 最後は人の目で決めます（耳の話は [docs/workflow.md](docs/workflow.md) の 5 章）。

### psd2live 3.8 で見つけたこと

3.8.0〜3.8.4 で見つけたことです。3.9 以降では直っているかもしれません。

- **プレビューと VTS は違う。** 首の曲げはブレンドシェイプで作られますが、VTS 用の Cubism 5.0 形式にはブレンドシェイプがありません。VTS での見た目は、書き出した moc3 で確かめます（`cubism_eval.py`）。
- **物理の ID。** 書き出しで ID を 64 バイトに切り詰めるのに、物理設定では切り詰めないため、髪が揺れませんでした（`p2l_vts_fix.py` で修正）。
- **首の向き。** 3.8.0 の首モジュールは、首を頭と逆に曲げます。首モジュールをオフにして、首の傾きは `neck_fit.py` で付け直しました。
- **クリッピング。** 舌と歯のクリッピングが無視されます。焼き込みのあとで付け直します（`p2l_neckfix.py`）。

## 使っている外部ツールとライセンス

このリポジトリには、外部ツールの本体は入っていません。各自で入手してください。

| ツール | ライセンス | 使い方 |
|---|---|---|
| [See-through](https://github.com/shitagaki-lab/see-through) | Apache-2.0 | Kaggle のノートブックで実行（ノートブックが実行時に取ってくる） |
| [psd2live](https://github.com/tsunehimatoi/psd2live) | GPL-3.0 | 別のプログラムとして、画面と MCP（HTTP）で使うだけ。コードは含まない。`plugin/` は psd2live の部品を使って組み立てる（組み立てた ZIP は GPL-3.0） |
| [PixAI](https://pixai.art/) | サービスの利用規約 | 部分の描き直し。生成した画像の扱いは PixAI の規約に従う |
| [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) | AGPL-3.0 | 自動の描き直し。別のプログラムとして HTTP の API で呼ぶだけ。コードは含まない |
| [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0) | CreativeML Open RAIL++-M | 自動の描き直しのモデル。各自で入手。使い方はモデルのライセンスに従う |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe)（Tasks Vision 0.10.14、Face Landmarker） | Apache-2.0 | live_web の Web カメラ。`live_web/vendor/mediapipe/` に同梱（ライセンス文も同梱） |
| [psd-tools](https://github.com/psd-tools/psd-tools)、[ag-psd](https://github.com/Agamnentzar/ag-psd) | MIT | PSD の読み書き |
| [VTube Studio](https://denchisoft.com/) | 商用（無料版あり） | 配信。`cubism_eval.py` は VTS に同梱の Live2D Cubism Core を読み込むだけで、コピーや配布はしない |
| [Anime2.5DRig](https://github.com/852wa/Anime2.5DRig) | MIT | 作例の記録：試作と確認用のプレビュー |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | 作例の記録：拡大 |
| [Blender](https://www.blender.org/) | GPL | 作例の記録：3D の参考頭の描画 |

**進め方を参考にしたプロジェクト：** エージェント向けのスキルの形（1 つのスキルと参考資料、工程ごとに止まって人が確かめる、失敗をノウハウ集にためる）は、[Keshin2D](https://github.com/rotejin/Keshin2D)、[vector-avator](https://github.com/grmchn/vector-avator)、[Charakuru](https://github.com/nanocle/Charakuru) の進め方を参考にしました。考え方だけを借りていて、文とコードは持ち込んでいません。

Live2D Cubism Core と Cubism Editor は Live2D 社のソフトウェアです。このリポジトリのスクリプトは Cubism Editor を使いません。

## ライセンス

このリポジトリのスクリプトと文書は [MIT License](LICENSE) です。ただし、`plugin/` を組み立てた ZIP は psd2live（GPL-3.0）の部品を含むので、配るときは GPL-3.0 です。
