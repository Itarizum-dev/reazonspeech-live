# ReazonSpeech Live システム要件

**CPUだけで動きます。GPUやVRAMは不要です。** 現行サーバーは ReazonSpeech k2-v2 と Silero VAD を使い、sherpa-onnx の CPU 実行を指定しています。まずは既定の `int8` と `NUM_THREADS=2` で試してください。この文書の対象は ReazonSpeech Live 単体で、Open WebUI、LLM、Docker Desktop のホスト側に必要な資源は別です。

## 1. ハードウェアと実行環境

| 項目 | 検証・仕様 | 運用の目安 |
| --- | --- | --- |
| CPU | Linux arm64コンテナでCPU割当2 vCPU、2推論スレッドの動作を確認 | 専用の試験環境には2 vCPUから。共有先で負荷が高いなら4 vCPUから試し、待ち時間を測って調整 |
| メモリ | 2 GiB上限・スワップなしのコンテナで起動・認識に成功。試験時のコンテナ全体のピークは535 MiB | STT単体の試験用に2 GiB、共有運用の出発点は4 GiB。OSやコンテナの外側、併設LLMのメモリは別に見込む |
| GPU / VRAM | 不要。現在はCPU固定 | NVIDIA CUDA、AMD ROCm、Apple Metal/Core MLはこの実装では未対応。VRAM容量の要件は設定しない |
| ストレージ | 検証したarm64イメージは約251 MiB。int8モデル＋VADキャッシュは別に約154 MiB | イメージ、更新時の新旧レイヤー、モデル保管用に空き5 GiBを初期目安とし、実環境で計測 |
| OS・アーキテクチャ | macOS arm64のネイティブ実行と、Docker上のLinux arm64を確認 | Linux x86-64はこのプロジェクトの実機未検証。Windowsや他のARM端末にも検証結果を適用しない |
| 実行に必要なもの | 配布定義はDocker Compose、Python 3.11のLinuxイメージ。ホスト直接実行はPython 3.12の検証実績あり | プロジェクトで固定したPython依存を使う。非WAVのファイル変換にはFFmpeg（Docker同梱）。モデルの初回入手・イメージ作成にはネット接続か事前配布が必要 |

Linux arm64の割当試験（`e95953b`）では、6.08秒の合成日本語WAVが初回リクエストでHTTP 200を返しました。2 vCPU・2 GiBはこの試験で明示的に設定した上限で、同梱Composeの固定値ではありません。ホスト上の別構成ではサーバーとSDKを同居させたプロセスの最大RSSが623 MiBでした。計測範囲が異なるため、コンテナのピーク値と直接比較しません。

目安は**保証する最低要件ではありません**。CPUの世代、音声の長さや発話密度、精度設定（`int8-fp32`／`fp32`）、同時処理数で負荷は変わります。まず設定を変えずにCPUで試し、推論時間と待ち時間を分けて測るのがおすすめです。同一プロセスで認識器への推論は直列なので、受付数やCPUコア数の増加がそのまま処理件数の増加にはなりません。

## 2. 機能要件：何ができるか

| 機能 | 対応範囲 |
| --- | --- |
| ファイル文字起こし | `POST /v1/audio/transcriptions` のmultipart。PCM WAV、WebM/Opus、MP3、M4A/AAC、音声付きMP4、OGG、FLAC。出力は `json`、`text`、`verbose_json` |
| クライアント互換 | OpenAI Python SDKの接続先変更で利用。Open WebUI v0.14.0-slimのバックエンドで4形式を確認。OpenAIクラウドへの送信やOpenAIのAPIキーは不要 |
| 既存リアルタイム | `/` と `/ws` は16 kHz・モノラル・float32 PCMと既存イベントを維持。確定した発話を返す |
| Realtime限定互換 | `/v1/realtime?intent=transcription` の24 kHz・モノラル・PCM16。手動確定とローカルVADを提供し、途中結果は返さない |
| 運用用API | `/health` と `/v1/models`。実際のモデルIDは `reazonspeech-k2-v2`。ファイルAPIの `whisper-1` は旧クライアント向け別名で、Whisperは起動しない |
| 非対応 | 発話中の逐次表示、話者分離・単語単位のタイムスタンプ、翻訳・TTS、Realtimeの会話機能。日本語を対象とする |

## 3. 非機能要件：性能・上限・運用

| 項目 | 確認済みの実績または実装 |
| --- | --- |
| 遅延 | 同一の短い日本語合成音声で、REST WAVの中央値／p95は93／96 ms（5回）、旧WebSocketは697／700 ms（3回）。WSは最後の有音チャンク送信から確定応答までで、RESTとは測り方が異なる |
| 精度 | 同じ合成音声でREST WAV・旧WS・Realtimeの文字誤り率は30%。一つの音声での結果であり、実録音や他の話者での精度を保証しない |
| 同時接続 | 既定は旧WS＋Realtimeの合計16接続、RESTは別枠4件。受付上限であって、16人の同時発話の性能保証ではない。上限時はHTTP 429 |
| 入力・時間制限 | ファイルはmultipart最大25 MiB、デコード音声最大30分、FFmpeg 45秒、REST要求全体180秒。旧WSは初期JSONの待機30秒。Realtime手動確定の未確定音声は最大30秒 |
| 安全な運用 | Compose既定はホストの `127.0.0.1:9090`。別ホストと共有するなら任意のBearerキーを有効化し、HTTPS/WSSの終端とアクセス制御を併用。公開ネットワークへ認証なしで出さない |
| データ | 起動後の推論はローカルで完結し、文字起こし本文・認証キーを既定のアプリログに出さない。クライアントやプロキシのデータ保持は別途確認 |

### 本番に入れる前の合格ライン（提案）

1. 対象マシンで `int8` の起動、`/health`、必要なクライアントでの文字起こしを確認する。
2. 旧WS単独・ファイル単独・同時利用を測る。例えば最初は**会議1本＋ファイル1件**で、旧WSの確定遅延p95が1秒以内、メモリ不足による終了なしを暫定目標とする。必要人数・音声長に合わせて増やす。
3. 実際に使うマイクと代表的な音質・話者で文字誤り率を確認する。30分以上の連続運転でp50/p95、429・タイムアウト率、メモリの伸びを記録する。ブラウザ実マイク、長時間・多数同時接続、Linux x86-64での実績はまだない。

## 根拠と資料の型

- このリポジトリの[検証結果](validation.md)・[運用設定](shared-service.md)・[Realtime対応範囲](realtime.md)
- [Reazon公式：k2-v2のONNX／int8版](https://research.reazon.jp/blog/2024-08-01-ReazonSpeech.html)・[sherpa-onnx公式：Pythonパッケージと実行環境](https://k2-fsa.github.io/sherpa/onnx/python/install.html)
- 文書構成は、CPU・RAM・ストレージなどを表で見せる[Microsoft Learnのシステム要件](https://learn.microsoft.com/windows/whats-new/windows-11-requirements)と、性能・互換性などの品質を測定可能に整理する[ISO/IEC 25010:2023の品質モデル](https://www.iso.org/standard/78176.html)を参考にした。規格準拠や認証を意味しない。
