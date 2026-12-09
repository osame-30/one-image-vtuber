---
name: one-image-vtuber
description: Use when someone wants a Live2D / VTuber model made from a single character illustration with this repository (one-image-vtuber), or asks an agent to run or continue its steps (See-through layer split on Kaggle, redraw of closed eyes / open mouth / forehead, psd2live auto-rig, finish tool, review sheet, VTube Studio or live_web). Also when a model made this way looks wrong (the mouth vanishes, the face breaks on a turn, ears or glasses float) and needs checking. 一枚絵から VTuber モデルを作りたい、このリポジトリの手順を AI に任せたい、できたモデルの見た目を確かめたい、と言われたとき。
---

# 一枚絵から VTuber モデルを作る：全体の進め方

このリポジトリの道具を、エージェントが順に動かすための手順です。人向けの説明は `README.md` にあります。

## 3 つの決まり

1. **工程ごとに止まって、人に見せる。** 次へ進むのは、人が「よい」と言ってから。「よければ進めて」と任されたときは、重い・中の問題が無いときだけ進む。あれば止まって見せる。
2. **「コマンドが成功した」は完成ではない。** 画像を自分の目で見て、崩れていないか、元の絵に似ているかを確かめる。
3. **見たことだけを報告する。** 確かめていないことは「確かめていない」と言う。うまくいかなかった所を隠さない。

各工程で何を見るか、だめなときにどこへ戻るかは `references/checkpoints.md`。
失敗から分かった決まりは `references/knowhow.md`。工程に入る前に、その工程の節を読む。

## 人がすること・エージェントがすること

| だれ | すること |
|---|---|
| 人 | Kaggle・PixAI のアカウントとログイン。psd2live を入れる。PixAI で描く。各工程の画像を見て決める。配信ソフトで動かす |
| エージェント | 絵の下見、コマンドの実行、画像の見比べ、確認用シート、報告 |

エージェントは、アカウントを作らない。パスワードを入れない。規約に同意しない。人の代わりに「よい」と決めない。

## 最初に聞くこと（絵を下見してから、下見の結果と 1 通にまとめて）

- 元の絵の場所。自分の絵か、使ってよい絵か（人の絵なら、公開の前に作者の許可が要ると伝える）
- 残したい特徴を 3 つまで（例：左右で色の違う目、メガネ、チョーカー）。各工程で、これが残っているかを見る
- 配信のしかた：VTube Studio か、`live_web/`（iPhone か Web カメラ）
- 声で口を動かすなら、声のサンプル（伸ばした「あ・い・う・え・お」と、ふだんの話し声）
- psd2live（`PSD2Live.exe`）の場所。自分の PC で自動で描き直すか（GPU と Stable Diffusion WebUI Forge が要る）

## 進め方

| 順 | すること | だれが | 止まって見せるもの |
|---|---|---|---|
| 0 | 絵の下見（向いている絵か） | エージェント | ○・△・× と理由 |
| 1 | レイヤーに分ける（Kaggle、約 1 時間） | 人 | 選んだシードと理由 |
| 2 | 閉じ目・口「あ」・おでこを描き足し、PSD にまとめる | 人（PixAI）かエージェント（Forge） | `compare_*.png`、`model_preview.png` |
| 3 | 自動でリグを作る | エージェント | 確認用シート |
| 4 | 耳・輪郭線・メガネを仕上げる | エージェント | 前後の比較、確認用シート |
| 5 | 配信の形で動かす | 人 | 実際の画面 |

下見で △ や × のときは、Kaggle を回す前に人に聞く（1 時間かかるので）。

### 途中から頼まれたとき

「描き直しは済んだ」などと言われても、まず手元の物で確かめる。
- 描き直しが入った PSD には、描き直したパーツのレイヤー（閉じ目 `eye close-l`・`eye close-r`、口「あ」`mouth open` と `mouth close`）がある。どれも無ければ、描き直しは入っていない。そう伝えて、描き直した絵の場所を聞くか、2 に戻る。一部だけなら、どれが入っていてどれが無いかを伝える（無い物は psd2live が自動で作る。自動の口はほとんど開かない）。
- 口「あ」が入っていなければ、リグの前に伝えて、描き直すかを聞く。描き直すには See-through の `input.psd` が要る（手元に無ければ場所を聞く）。
- 前の工程の確認材料（`compare_*.png`、`model_preview.png`）が無ければ、無いと伝え、PSD から分かる範囲（閉じ目の絵など）を見せる。
- 「最初に聞くこと」をまだ聞いていなければ、最初の報告で一緒に聞く。

## コマンド

リポジトリの直下で実行します。`<W>` は作業フォルダ（例：`work/<名前>`）。

Python は 3.11 で、`requirements.txt` の部品を入れた環境を使う。PC にもとからある Python は、部品が足りなかったり古かったりする（古い Pillow 9.5 では、確認用シートを作る所で落ちた）。uv があれば、次の形で毎回そろった環境で動く：

```powershell
uv run --no-project --python 3.11 --with-requirements requirements.txt python -m finish.rig ...
```

uv が無ければ、作業フォルダに venv を作って `pip install -r requirements.txt` する。

```powershell
# 2. 描き直し
python -m redraw guide <元の絵> <See-through の input.psd> --out <W>/rd --no-view
python -m redraw auto --model animagine -n 4 --out <W>/rd --no-view   # Forge で描くときだけ。PixAI なら人が描く
python -m redraw import --out <W>/rd --no-view
python -m redraw psd --out <W>/rd --no-view                            # <W>/rd/model.psd

# 3. 自動リグ（psd2live を先に起動しておく。下）
python -m finish.rig <W>/rd/model.psd <W>/auto.psd2live
python -m finish.review --open <W>/auto.psd2live --orig <元の絵> --out <W>/review1 --no-view

# 4. 仕上げ
python -m finish --open <W>/auto.psd2live --save <W>/finished.psd2live --out <W>/finish --no-view
python -m finish.review --open <W>/finished.psd2live --orig <元の絵> --out <W>/review2 --no-view
```

オプションは `--help`。`--open` は、psd2live で保存していない変更を捨てます。

### psd2live を、画面を出さずに起動する

```powershell
$t = -join ((48..57) + (97..122) | Get-Random -Count 36 | % { [char]$_ })   # 英小文字と数字の 36 文字
Set-Content .mcp_token $t -NoNewline                                          # リポジトリ直下。道具が自動で読む
$p = Start-Process <psd2live の場所>\PSD2Live.exe -PassThru -WindowStyle Hidden `
  -ArgumentList "mcp --port 23871 --token $t --store <W>\mcp_store --profile full" `
  -RedirectStandardOutput <W>\p2l.log -RedirectStandardError <W>\p2l.err
$p.Id                                                                        # 止めるときに使う
```

終わったら `Stop-Process -Id <番号>`、`Remove-Item .mcp_token`、`<W>\p2l.log` と `p2l.err` も消す（トークンが入っている）。

- トークンは、**英小文字と数字だけの 36 文字**を自分で作る（記号が入ると起動しない）。リポジトリ直下の `.mcp_token` に書いておくと、道具が自動で読む（git には入らない）。会話・報告には書かない。psd2live の出力にはトークンがそのまま出るので、出力を人に見せない。
- 出力に `endpoint` と出たら準備完了。裏で動かし続ける。
- **終わったら必ず止める。** 止めるのは自分が起動した物だけ：起動したときのプロセス番号を控え、`Stop-Process -Id <番号>`。人が画面で開いている psd2live は止めない。止めたら `Get-Process PSD2Live` で残っていないかを見る。
- コマンドごとに環境が消える（バックグラウンドで動かし続けられない）ときは、起動・実行・停止を 1 本のスクリプトにまとめる。
- 人が psd2live の画面を開いているときは、設定 → MCP で有効にしてもらえば同じに使える（README の手順 5）。同じポートを 2 つでは使えない。

## 終わりの報告

- できたもの（`.psd2live` の場所、確認用シートの場所）
- 各工程で見たことと、人が決めたこと
- 直らなかった所と、その理由（道具が無い、絵が向いていない、など）
- 確かめていないこと（例：配信ソフトでの見え方）

## 新しく分かったこと

うまくいった手順、見落とし、失敗は、`references/knowhow.md` に 1 行で足す（決まりと、そのもとになった出来事）。試しただけのことは、そう書く。
