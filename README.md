# ReazonSpeech WebSocket STT Server

`reazon-research/reazonspeech-k2-v2` を使って、16 kHz / mono / little-endian float32 PCM を発話単位で認識するWebSocket STTサーバーです。接続時に `SERVER_READY`、発話の認識後に `completed: true` のセグメントを返します。

新規クライアント向けに [Realtime 文字起こし WebSocket の対応範囲と例](docs/realtime.md) も参照してください。既存の `/` と `/ws` は移行不要です。

## 利用モデルと出典

音声の文字起こしには、Reazon Human Interaction Lab の [ReazonSpeech プロジェクト](https://research.reazon.jp/projects/ReazonSpeech/index.html)で公開されている日本語音声認識モデル [reazonspeech-k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2) を使用しています。起動手順で取得する ONNX ファイルがこのモデルの本体です。発話区間の検出には、別のモデルである Silero VAD を使用します。

ReazonSpeech の公式ページでは、音声認識モデルのライセンスを Apache-2.0 と案内しています。モデルの詳細と利用条件は、上記の公式ページとモデルカードを確認してください。このリポジトリは、公開モデルを利用する独立した WebSocket サーバー実装です。

## アーキテクチャ

![ReazonSpeech STTサーバーのアーキテクチャ図](docs/reazonspeech-stt.png)

ダウンロードしたモデルはホストの `./models` に保存し、サーバーコンテナの `/models` へ読み取り専用でマウントします。認識後は同じWebSocket接続で確定セグメントを返します。構成の詳細は、リポジトリをクローンした後に [HTML 版のアーキテクチャ図](docs/architecture.html) をブラウザで開いて確認できます。

CPU・メモリ・対応環境の確認は [システム要件](docs/system-requirements.md) を参照してください。

## 起動

`docker compose up` 時にダウンロード専用コンテナが必要なASRモデルとSilero VADを `./models` に保存します。既存ファイルは再利用され、ダウンロードが完了してからサーバーが起動します。サーバーコンテナはモデルを読み取り専用で参照し、起動時にネットワークから取得しません。初回起動にはネットワーク接続とモデル分の空き容量が必要です。

```bash
docker compose up -d --build
docker compose logs -f
```

`MODEL_PRECISION` で使うONNXファイルを選べます。既定は容量の小さい `int8` です。`fp32` は encoder / decoder / joiner の `.onnx`、`int8-fp32` は int8 encoder / joiner と fp32 decoder を使います。`tokens.txt` は共通です。変更後に `docker compose up -d` を実行すると、必要なファイルだけ追加取得します。これは同じReazonSpeechモデルの精度選択です。

ログに `モデルロード完了` と `WebSocket server started` が出てからヘルス確認してください:

```bash
curl http://localhost:9090/health
# {"status":"ok","model":"reazonspeech-k2-v2"}
```

同じComposeネットワーク上のクライアントからは `reazonspeech-server:9090`、ホスト上のクライアントからは `localhost:9090` に接続できます。既定ではホストの `127.0.0.1` にだけポートを公開します。`STT_PORT` を変えた場合は、そのポートに読み替えてください。

別のホストから利用する場合は、TLS（`wss://`）、アクセス制御、接続数と送信量の制限を備えたリバースプロキシを前段に置いてください。プロキシから別ホストの本サーバーへ接続する必要がある場合だけ、`STT_BIND_ADDRESS` を到達可能なインターフェースのアドレスに変更し、ファイアウォールでプロキシからの接続に制限してください。[共有サーバーの設定](docs/shared-service.md)を読み、共有時は `STT_API_KEY` による Bearer 認証を有効にしてください。認証なしでインターネットへ直接公開しないでください。

## WebSocketプロトコル

接続先は `ws://<host>:<port>/` または `ws://<host>:<port>/ws` です。接続直後に、初期化JSONを送ります。

```json
{"uid":"client-1","task":"transcribe"}
```

初期化後、次の応答が返ります。

```json
{"uid":"client-1","message":"SERVER_READY","backend":"reazonspeech-k2-v2"}
```

以後は16 kHz / mono / float32 / little-endian PCMをbinary frameで送信します。Silero VADが発話終了を検出すると、次の確定セグメントを返します。partialは返しません。

```json
{"uid":"client-1","segments":[{"text":"音声を認識しました","completed":true,"start":12.5,"end":17.2}]}
```

複数のクライアントから同時に接続できます。各接続のVADとサンプルバッファは独立し、ASRモデルは起動時に一度だけロードして共有します。推論は共有ロックで直列化しています。現在、初期化JSONでは `task` に `transcribe` のみ指定できます。`uid` は応答にそのまま返されます。

## OpenAI互換 文字起こしAPI

`POST /v1/audio/transcriptions` で音声ファイルを一括で文字起こしできます。OpenAI SDKの `base_url` を `http://<host>:<port>/v1` に向けて利用できます。

```bash
curl http://127.0.0.1:9090/v1/audio/transcriptions \
  -F file=@sample.wav -F model=reazonspeech-k2-v2 -F response_format=json
```

| 項目 | 対応 |
| --- | --- |
| ファイル | 8/16/32-bit PCM WAV、WebM/Opus、MP3（MPEG audio）、M4A/AAC、MP4（音声トラック）、OGG、FLAC |
| 内部音声 | 16 kHz / mono / float32。PCM WAV は従来と同じ経路、その他は FFmpeg で正規化 |
| 形式 | `json`（既定、`{"text": …}`）、`text`、`verbose_json`（発話区間と秒単位の時刻） |
| モデル | `GET /v1/models` で実際のモデル `reazonspeech-k2-v2` を返します。ファイル API の `whisper-1` は同じ日本語モデルへの互換エイリアスで、Whisper は起動しません |
| オプション | 言語は未指定または `ja`、時刻指定は `verbose_json` + `timestamp_granularities[]=segment` のみ。空でない prompt、非既定 temperature、stream=true、SRT/VTT、単語時刻、話者分離は未対応 |
| 制限 | アップロード最大 25 MiB、デコード後30分、FFmpeg デコード処理45秒。過大入力は 413、空・破損・非対応ファイルや無効なパラメータは 400、デコード時間超過は 504 |

WebSocket と同じ Silero VAD で区間を検出し、同じモデルインスタンスで認識します。`/` と `/ws` の PCM とイベント仕様は変わりません。FFmpeg は Docker イメージに同梱します。コンテナを使わず WAV 以外をデコードする場合は、システムの FFmpeg を PATH に入れてください。FFmpeg は [LGPL/GPL の条件](https://ffmpeg.org/legal.html)がビルドオプションで変わるため、再配布時は使用するパッケージのライセンスを確認してください。

### OpenAI Python SDK / Open WebUI

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9090/v1", api_key="local")
with open("sample.m4a", "rb") as audio:
    result = client.audio.transcriptions.create(model="reazonspeech-k2-v2", file=audio)
print(result.text)
```

Open WebUI は **STT Engine: OpenAI**、**Request Format: multipart**、**API Base URL: http://<server>:9090/v1**、**Model: reazonspeech-k2-v2** を設定します。認証を有効にした場合は Open WebUI のサーバー側 STT 設定に専用キーを指定します。Open WebUI がコンテナ内で動く場合、`127.0.0.1` はそのコンテナ自身なので、STT に達するコンテナ名またはホストのアドレスを指定します。v0.14.0 のマイク録音ソースでは WebM/Opus、OGG/Opus、MP4、WAV がブラウザに応じて選択されます。互換対象は multipart のファイル転送です。JSON の `input_audio` 送信は非対応です。

[互換性・性能の検証結果](docs/validation.md)には、同一モデルの旧版／候補比較と、Open WebUI v0.14.0-slim のバックエンドでの4形式の結果を掲載しています。ブラウザの実マイクや長時間・多数同時接続は未検証です。

## 設定

`.env.example` を参考に `.env` を作成します。

| 変数 | 既定値 | 内容 |
| --- | --- | --- |
| `STT_BIND_ADDRESS` | `127.0.0.1` | ホスト側の待受アドレス |
| `STT_PORT` | `9090` | ホストに公開するポート |
| `STT_API_KEY` | 未設定 | 任意の Bearer 認証。設定時は REST と WebSocket の接続開始に適用 |
| `STT_MAX_WS_CONNECTIONS` | `16` | 旧 WebSocket と Realtime の合計同時接続上限 |
| `STT_MAX_FILE_REQUESTS` | `4` | ファイル文字起こしの同時処理上限 |
| `MODEL_PRECISION` | `int8` | `int8` / `fp32` / `int8-fp32` |
| `NUM_THREADS` | `2` | 推論スレッド数 |
| `VAD_THRESHOLD` | `0.5` | Silero VADしきい値 |
| `VAD_MIN_SPEECH_MS` | `250` | 発話とする最小時間 |
| `VAD_MIN_SILENCE_MS` | `500` | 発話終了とする無音時間 |
| `VAD_MAX_SPEECH_SECONDS` | `30` | 1発話の最大時間 |

## テスト

Python 3.11以降で依存を入れて実行します。

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

テストはWebSocket/HTTPの公開境界を通して、旧 WebSocket の READY と確定応答、接続の状態分離、認証・上限、Realtime の確定イベント、ファイル文字起こしの各 `response_format`、対応形式のデコード、不正ファイルの拒否を確認します。自動回帰試験は疑似認識器を使用します。実モデルによる合成音声での確認範囲は [互換性・性能の検証結果](docs/validation.md) を参照してください。
