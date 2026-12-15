# Realtime 文字起こし WebSocket（限定対応）

対象は 2026-12-15 に確認した OpenAI の [Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription)、[client events](https://developers.openai.com/api/reference/resources/realtime/client-events)、[server events](https://developers.openai.com/api/reference/resources/realtime/server-events) のうち、以下の JSON イベントだけです。旧 beta の `transcription_session.update` ではなく、`session.update` と `session.audio.input` を使います。推論は日本語の **ReazonSpeech k2-v2**。OpenAI サービスへの接続やモデルの追加ロードは行いません。

## 手動確定の例

1. `ws://127.0.0.1:9090/v1/realtime?intent=transcription` へ接続します。URL にモデル名やキーを加えないでください。認証を有効にした場合は接続時に HTTP の `Authorization: Bearer …` を指定できるクライアントを使い、ネットワーク越しには TLS (wss) を利用します。
2. `session.created` を受信後、以下を送信し、`session.updated` で設定を確認します。

```json
{
  "type": "session.update",
  "session": {
    "type": "transcription",
    "audio": {
      "input": {
        "format": {"type": "audio/pcm", "rate": 24000},
        "transcription": {"model": "reazonspeech-k2-v2", "language": "ja"},
        "turn_detection": null
      }
    }
  }
}
```

3. 24 kHz モノラル符号付き PCM16 little-endian（ヘッダーなし）をサンプル境界で区切り、各チャンクを Base64 化した JSON テキストを送ります。例えば JavaScript の場合、`pcm16Base64` を用意して以下を実行します。

```js
ws.send(JSON.stringify({ type: "input_audio_buffer.append", audio: pcm16Base64 }));
// 発話末尾で一度だけ送る
ws.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
```

4. `input_audio_buffer.committed` の `item_id` と `previous_item_id` で順序を追跡します。`conversation.item.added`、`conversation.item.done` に続いて、同じ `item_id` の `conversation.item.input_audio_transcription.completed` の `transcript` を読みます。`usage` は認識器に渡した音声の秒数であり、課金情報ではありません。推論失敗は同じ ID の `conversation.item.input_audio_transcription.failed`、不正なイベントは `error` で通知します。

## 制限と拡張

- 既定は手動確定。確定時は REST と同じ Silero VAD で発話を分割して認識し、結果を順に連結した 1 件の確定テキストを返します。発話が検出されない場合は空文字列です。これは内部の認識処理で、自動確定は行いません。未確定音声の上限は 30 秒で、超えると破棄してエラーを返します。1 メッセージの上限は Base64・JSON を含め 1 MiB で、超過時は接続を閉じます。小さなチャンクを推奨します。24→16 kHz は 3:2 の加重平均です。
- `turn_detection: {"type":"server_vad"}` は **ローカルの Silero VAD による拡張**。OpenAI の `gpt-live-transcribe` の機能ではありません。VAD 設定はサーバー共通、状態は接続ごと。連続音声は順次処理し、発話長はサーバーの VAD 設定に従います。確定発話ごとに上記のイベントを送信します。末尾に無音がない場合は明示的に commit して残った発話を処理します。残りの発話がない場合はエラーになります。
- `input_audio_buffer.clear` で未確定音声と VAD 状態を破棄し、`input_audio_buffer.cleared` を返します。自動確定後も VAD 状態は継続するため、モード切り替え前に commit または clear してください。切断時も未確定音声は破棄します。接続単位で逐次処理するため、既に開始した推論は clear で取り消せません。
- 途中経過（delta）、発話開始・終了通知、会話応答、WebRTC、ブラウザ用一時キー、話者分離、単語時刻、prompt、logprobs、任意の音声形式は非対応です。旧 `/`、`/ws` は引き続き 16 kHz float32 のバイナリと独自の確定通知を使用します。
- `tests/test_realtime.py` はローカル WebSocket と疑似認識器で確認します。送信イベント 9 種のスキーマは OpenAI Python SDK 3.69.1 の `RealtimeServerEvent` でも検証しました。これは SDK の全機能への対応や実機での認識性能を保証するものではありません。
