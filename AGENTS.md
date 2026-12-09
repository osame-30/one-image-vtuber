# エージェント向けの入口

このリポジトリは、一枚絵から Live2D の VTuber モデルを作る手順と道具です。

- **モデルを作る・続きを進める・できたモデルを確かめるとき：** 先に `skills/one-image-vtuber/SKILL.md` を読み、そのとおりに進める。工程ごとに止まって人に見せる。
- **顔を回したときのパーツの見え方を 3D で測って直すとき：** `skills/live2d-3d-reference/SKILL.md`。
- **道具を直すとき：** テストは `python -m unittest discover -s tests`。Python のファイルは UTF-8、改行は CRLF。
- psd2live の本体・トークン（`.mcp_token`）・人の絵は、リポジトリに入れない。
- 起動した物（psd2live、Stable Diffusion WebUI、ブラウザ）は、終わったら止める。
