# 5 の調査：psd2live 3.9.1 のプラグイン（モディファイア）

2026-12-06。設計書 `2026-12-05-recommended-workflow.md` の 5 章「2 段目（プラグイン）」を作る前に、psd2live 3.9.1 の本体（`app/` の jar）を読んで調べた結果。

## 分かったこと

- **言語は Kotlin（JVM）。Python ではない。** 設計書は「Python プラグイン」と書いていたが、誤り。psd2live に入っている 63 個のプラグインは、どれも `"commands": {"jvm": ["$JAVA", "-jar", "runtime.jar"]}` で、psd2live が自分の Java で別のプロセスとして動かす。OS ごとの実行ファイルも書けるが、パッケージの中のファイルしか指せない（Python を入れて配ることになり、重い）。
- **作り方は psd2live が用意している。** 雛形（`PluginDevScaffold`）は Gradle の Kotlin プロジェクトを作る：`kotlin("jvm") 2.4.10`、JDK 21、`src/main/kotlin/…/PluginWorker.kt`、`plugin-meta.json`。必要な jar（algorithm-api 1.10.0、algorithm-worker、format-model、format-compile、kotlinx-serialization、kotlin-stdlib）は、psd2live が `~/.psd2live/plugin-sdk/1.10.0` に置く。できるのは、それらを全部入れた 1 つの jar（`Main-Class` が PluginWorker）。
- **エージェントからも作れる。** psd2live の MCP に `plugin_dev_scaffold`・`plugin_dev_build`・`plugin_dev_register`・`plugin_dev_list`・`plugin_dev_export`・`plugin_install`・`plugin_uninstall` がある。
- **作るのに要るもの：** 完全な JDK 21 以降と Gradle（PATH、`GRADLE_HOME`、または wrapper）。MCP の `plugin_dev_contract` は psd2live に入っている Java 21 を `jdk_ok: true` と言うが、**その Java は機能を削った版（java.base など 10 個のモジュールだけ）で、Gradle は動かない**（2026-12-06 に試した：`java.instrument` が無いと言って止まる）。なので、Gradle（約 130 MB）と別に、完全な JDK 21（約 200 MB）が要る。Kotlin のライブラリは、Gradle が Maven Central から取ってくる。SDK の jar は psd2live が最初の組み立てのときに `~/.psd2live/plugin-sdk/1.10.0` に置く。使う人は、できあがったプラグインを入れるだけなので、どれも要らない。
- **契約（`plugin_dev_contract`、API 1.10.0）：** プロトコル 1〜2、対象は mesh・deformer・part・layer。設定の画面に出せるのは boolean・integer・number・string。プラグインの管理は `plugin_list`・`plugin_inspect`・`plugin_install`・`plugin_enable`・`plugin_disable`・`plugin_uninstall`。
- **モデルの形（format-model）：** メッシュの不透明度は `channels[OPACITY]` のキーの表（`KeyGrid`：軸＝パラメータとキーの値、セル＝値）。奥の耳を角度 X で消すのは、この表を書くだけで、描画も輪郭の計算も要らない。
- **プラグインが受け取るもの：** `ChangingModifierAlgorithmPlugin.changes(RigIR, RigModifierInstance, ModifierAlgorithmContext, cancel)` が変更（`ModifierModelChanges`）を返す。`ModifierEvaluationInput` から、メッシュ・デフォーマ・パラメータ・パーツ・キャンバス・止まった姿（restPose）などを読める。設定の画面は `configSchema`（JSON Schema）から作られる。
- **描画はできない。** プラグインの中では、psd2live の描画（今の仕上げツールが測りに使っている `view_render_poses`）を呼べない。角度 X ごとの顔の輪郭の位置は、デフォーマのキーを自分で計算して求めることになる。計算する部分（format-eval）は SDK に入っていない。

## ライセンス

できあがる jar には、psd2live の jar（GPL-3.0）が丸ごと入る。なので、**プラグインの jar を配るときは GPL-3.0 で配る**ことになる。このリポジトリの MIT のソースは GPL と両立するので、ソースは MIT のまま置ける。配るのは jar を作る手順だけにするか、`plugin/` を GPL-3.0 のフォルダにするかは、作者が決める。

## これからの順番（案）

1. Gradle を入れる（ダウンロードの許可が要る）。
2. MCP の `plugin_dev_scaffold` で雛形を作り、何もしないプラグインが psd2live のモディファイア一覧に出て、作り直しても残ることを確かめる。
3. 奥の耳の不透明度（角度 X 15 で半分、30 で消す）から作る。これはメッシュの不透明度のキーだけで、輪郭の位置の計算が要らない。今の仕上げツールの結果と、描画で比べる。
4. 手前の耳と輪郭線は、デフォーマの計算を作ってから。今の仕上げツール（描画で測る版）の結果を正解として比べる。
