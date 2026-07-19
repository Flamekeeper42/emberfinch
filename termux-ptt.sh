#!/data/data/com.termux/files/usr/bin/bash
# SPDX-FileCopyrightText: 2026 St John Rutherford
# SPDX-License-Identifier: Apache-2.0

set -u

# Every device-specific value can be overridden in the environment.
WHISPER_DIR="${WHISPER_DIR:-$HOME/whisper.cpp}"
WHISPER_MODEL="${WHISPER_MODEL:-$WHISPER_DIR/models/ggml-base.en.bin}"
WHISPER_BIN="${WHISPER_BIN:-$WHISPER_DIR/build/bin/whisper-cli}"
AUDIO_FILE="${AUDIO_FILE:-${TMPDIR:-$HOME/.cache}/local-agent-ptt.wav}"
AGENT_URL="${AGENT_URL:-http://127.0.0.1:8082/chat}"
AGENT_API_TOKEN="${AGENT_API_TOKEN:-}"
INPUT_DEVICE="${INPUT_DEVICE:-/dev/input/event2}"
KEY_CODE="${KEY_CODE:-0073}"
STATE_DOWN="00000001"
STATE_UP="00000000"
SU_BIN="${SU_BIN:-su}"
GETEVENT_BIN="${GETEVENT_BIN:-getevent}"
RECORD_PID=""

if [[ ! "$INPUT_DEVICE" =~ ^/dev/input/event[0-9]+$ ]]; then
    printf 'Invalid INPUT_DEVICE: %s\n' "$INPUT_DEVICE" >&2
    exit 2
fi

for command_name in ffmpeg curl jq termux-tts-speak "$SU_BIN"; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
        printf 'Missing required command: %s\n' "$command_name" >&2
        exit 1
    fi
done

if [[ ! -x "$WHISPER_BIN" && -x "$WHISPER_DIR/main" ]]; then
    WHISPER_BIN="$WHISPER_DIR/main"
fi
if [[ ! -x "$WHISPER_BIN" ]]; then
    printf 'Whisper executable not found: %s\n' "$WHISPER_BIN" >&2
    exit 1
fi
if [[ ! -f "$WHISPER_MODEL" ]]; then
    printf 'Whisper model not found: %s\n' "$WHISPER_MODEL" >&2
    exit 1
fi

mkdir -p "$(dirname "$AUDIO_FILE")"

cleanup() {
    if [[ -n "$RECORD_PID" ]]; then
        kill "$RECORD_PID" >/dev/null 2>&1 || true
        wait "$RECORD_PID" 2>/dev/null || true
    fi
    rm -f -- "$AUDIO_FILE"
}
trap cleanup EXIT INT TERM

printf '%s\n' '=== Local Voice Agent PTT Active ==='
printf 'Endpoint: %s\n' "$AGENT_URL"
printf '%s\n' 'Hold Volume Up to talk; release to send.'

while IFS= read -r line; do
    [[ "$line" == *"$KEY_CODE"* ]] || continue

    if [[ "$line" == *"$STATE_DOWN"* && -z "$RECORD_PID" ]]; then
        printf '\n[Listening...] '
        ffmpeg -nostdin -y -f opensles -i default -ac 1 -ar 16000 "$AUDIO_FILE" \
            >/dev/null 2>&1 &
        RECORD_PID=$!
        continue
    fi

    if [[ "$line" == *"$STATE_UP"* && -n "$RECORD_PID" ]]; then
        kill "$RECORD_PID" >/dev/null 2>&1 || true
        wait "$RECORD_PID" 2>/dev/null || true
        RECORD_PID=""
        printf '%s\n' 'Processing...'

        if [[ -s "$AUDIO_FILE" ]]; then
            USER_TEXT=$("$WHISPER_BIN" -m "$WHISPER_MODEL" -f "$AUDIO_FILE" \
                --no-timestamps -nt 2>/dev/null | tr -d '\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')

            if [[ -n "$USER_TEXT" && "$USER_TEXT" != "[BLANK_AUDIO]" ]]; then
                printf 'You: %s\n' "$USER_TEXT"
                REQUEST_BODY=$(jq -cn --arg message "$USER_TEXT" '{message: $message}')
                CURL_ARGS=(-fsS -X POST "$AGENT_URL" -H 'Content-Type: application/json' --data-binary "$REQUEST_BODY")
                if [[ -n "$AGENT_API_TOKEN" ]]; then
                    CURL_ARGS+=(-H "Authorization: Bearer $AGENT_API_TOKEN")
                fi

                if RAW_RESPONSE=$(curl "${CURL_ARGS[@]}"); then
                    AI_RESPONSE=$(printf '%s' "$RAW_RESPONSE" | jq -r '.response // .error // empty')
                    if [[ -n "$AI_RESPONSE" ]]; then
                        printf 'Agent: %s\n\n' "$AI_RESPONSE"
                        termux-tts-speak "$AI_RESPONSE"
                    else
                        printf 'Agent returned an unreadable response: %s\n' "$RAW_RESPONSE" >&2
                    fi
                else
                    printf 'Could not reach agent endpoint: %s\n' "$AGENT_URL" >&2
                fi
            else
                printf '%s\n' 'Audio was empty or unreadable.'
            fi
        fi
        rm -f -- "$AUDIO_FILE"
        printf '%s\n' 'Ready. Hold Volume Up to talk.'
    fi
done < <("$SU_BIN" -c "$GETEVENT_BIN -t $INPUT_DEVICE")
