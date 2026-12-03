# Nova Voice

A hands-free voice assistant: wake word → speech-to-text → LLM (a local
Ollama model, with tool use) → streaming text-to-speech. The engineering focus is
**perceived latency** and **natural turn-taking**: the assistant starts speaking
before its answer has finished generating, and you can interrupt it mid-sentence

# Nova Voice

**[Live demo and landing page](https://urjanandy23.github.io/Nova_Voice/)** · [Watch the 25-second video](https://github.com/urjanandy23/Nova_Voice/raw/main/docs/brag.mp4)

[![Nova Voice demo video](docs/brag.jpg)](https://urjanandy23.github.io/Nova_Voice/)


> **Status of the numbers.** Every performance figure in this README comes from a
> script in this repo that you can re-run. Sections marked **TODO: run** are not
> measured yet; they are filled in by the commands shown, never by hand.

## 1. Project at a glance

Nova Voice is a desktop/terminal-based Python voice assistant. Its main design goal is not simply to generate an answer, but to reduce the time between the user finishing a sentence and hearing the assistant begin its response.

The system combines:

| Capability | Implementation |
|---|---|
| Hands-free activation | `openwakeword` |
| Speech capture and endpointing | `sounddevice` + adaptive RMS threshold state machine |
| Speech recognition | `faster-whisper` (local inference) |
| Language model | Ollama; default model `llama3.2` |
| Incremental response delivery | Streaming LLM output + sentence/clause chunking |
| Speech synthesis | `edge-tts` |
| Audio playback | `sounddevice` output stream, written in small blocks |
| Interruption | Optional barge-in monitor + cancellation event |
| Conversation context | Rolling, turn-bounded in-memory history |
| Actions | Reminder management and DuckDuckGo web search |
| Diagnostics | Per-stage timing and benchmark/evaluation scripts |

### Core design principle

A conventional voice assistant often waits for the complete LLM response before starting speech synthesis. Nova Voice instead starts synthesizing and playing a completed sentence (or an eligible first clause) while the model continues generating later text.

That creates an overlapping pipeline:

```mermaid
flowchart LR
    A["Microphone input"] --> B["Wake-word detection"]
    B --> C["Record utterance"]
    C --> D["Local Whisper STT"]
    D --> E["Ollama streaming LLM"]
    E --> F["Sentence / clause chunker"]
    F --> G["TTS synthesis queue"]
    G --> H["Audio playback"]
    H --> I["Speaker"]
    E -. "tool call" .-> J["Tool dispatcher"]
    J -. "tool result" .-> E
    K["Optional barge-in monitor"] -. "cancel + captured audio" .-> E
    K -. "stop playback" .-> H
```

**Important distinction:** the LLM is local when Ollama is configured with its default `localhost` endpoint, and Whisper/wake-word processing run locally. Speech synthesis uses Microsoft's online Edge TTS service, and web search uses DuckDuckGo. Therefore, the application is *local-first*, not fully offline.

---

## 2. Architecture

### 2.1 Component architecture

The code is split into focused modules. `assistant.py` coordinates the application; the audio, model, memory, tool, and measurement responsibilities live in separate modules.

```mermaid
flowchart TB
    CLI["main.py<br/>CLI arguments and startup"]
    ORCH["src/assistant.py<br/>VoiceAssistant orchestration"]
    CFG["src/config.py<br/>Environment configuration"]
    STT["src/stt.py<br/>Recording + Whisper"]
    VAD["src/vad.py<br/>RMS calibration + endpointer"]
    WAKE["src/wake_word.py<br/>openwakeword listener"]
    LLMBASE["src/llm_base.py<br/>Shared streaming/tool loop"]
    OLLAMA["src/llm_ollama.py<br/>Ollama adapter"]
    MEM["src/memory.py<br/>Rolling conversation memory"]
    PROMPT["src/prompts.py<br/>System prompt and tool policy"]
    TEXT["src/text_utils.py<br/>Speech chunking and cleanup"]
    TOOLS["src/functions.py<br/>Reminders + web search"]
    TTS["src/tts.py<br/>Synthesis + playback workers"]
    BAR["src/barge_in.py<br/>Voice interruption monitor"]
    METRICS["src/metrics.py<br/>Turn timeline"]

    CLI --> ORCH
    CFG --> ORCH
    ORCH --> WAKE
    ORCH --> STT
    STT --> VAD
    ORCH --> LLMBASE
    LLMBASE --> OLLAMA
    OLLAMA --> PROMPT
    OLLAMA --> MEM
    LLMBASE --> TOOLS
    LLMBASE --> TEXT
    ORCH --> TTS
    TEXT --> TTS
    ORCH --> BAR
    BAR --> VAD
    ORCH --> METRICS
    STT --> METRICS
    LLMBASE --> METRICS
    TTS --> METRICS
```

### 2.2 Responsibilities and boundaries

| Module | Responsibility | Design notes |
|---|---|---|
| `main.py` | Parse CLI options and start the assistant | Selects wake-word, push-to-talk, hybrid, or text-only mode |
| `src/assistant.py` | Coordinate a user exchange | Handles retries, fallback modes, cancellation, memory updates, and timing |
| `src/config.py` | Centralize configuration | Reads environment variables and supplies defaults |
| `src/wake_word.py` | Wait for a wake phrase | Uses 16 kHz mono audio in 80 ms frames |
| `src/stt.py` | Record and transcribe an utterance | Measures ambient noise, endpointing, trims silence, then runs local Whisper |
| `src/vad.py` | Audio state machines | Pure logic for adaptive thresholding, endpointing, and sustained-speech detection |
| `src/llm_base.py` | Shared model interaction loop | Owns chunking, tool dispatch, cancellation, and the tool-round limit |
| `src/llm_ollama.py` | Provider adapter | Converts tool schemas and streams Ollama chat responses |
| `src/prompts.py` | Behaviour and tool-use policy | Direct answers for stable knowledge; search for recent or explicitly requested information |
| `src/memory.py` | Conversation history | Trims only at user-turn boundaries; Ollama-specific tool message format is isolated |
| `src/functions.py` | Executable assistant tools | Reminder persistence, background reminder polling, web search, and safe dispatch |
| `src/text_utils.py` | Convert generated text into speech-friendly chunks | Handles common abbreviations and strips Markdown/URLs |
| `src/tts.py` | Speech generation and output | Producer/consumer workers allow synthesis and playback to overlap |
| `src/barge_in.py` | Detect user speech during assistant playback | Stops TTS, sets cancellation, and preserves a short pre-roll buffer |
| `src/metrics.py` | Measure latency stages | Uses `time.perf_counter()` and records each event once |
| `src/errors.py` | Audio-side error taxonomy | Separates microphone and transcription failures |

### 2.3 Runtime sequence: a normal spoken turn

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant M as Microphone
    participant W as Wake-word detector
    participant R as Recorder / VAD
    participant S as Whisper STT
    participant A as Assistant
    participant L as Ollama LLM
    participant C as Chunker
    participant T as TTS workers
    participant SP as Speaker

    U->>M: Say wake phrase
    M->>W: 16 kHz audio frames
    W-->>A: Wake word detected
    A->>R: Start utterance capture
    R->>M: Read 100 ms blocks
    R->>R: Calibrate noise + detect speech end
    R->>S: Audio with most trailing silence removed
    S->>S: Local transcription
    S-->>A: Transcript
    A->>L: Add user turn and request streamed response
    loop Streamed text pieces
        L-->>C: Text delta
        C->>C: Buffer until sentence / first-clause boundary
        C-->>A: Speakable chunk
        A->>T: Queue chunk
        T->>T: Synthesize chunk
        T->>SP: Play audio blocks
    end
    L-->>A: Final response / completion
    A->>T: Finish queue and wait for playback
    A->>A: Print timing measurements
```

**Where time is spent:** every spoken turn includes endpointing silence, transcription, model response time, and TTS startup. The `Timeline` records these stages separately so a slow response can be diagnosed instead of treating the entire turn as one opaque duration.

---

## 3. Audio input: wake word, recording, and adaptive endpointing

### 3.1 Wake-word detection

`WakeWordDetector` uses `openwakeword` with a default phrase of `hey_jarvis`.

- Audio is captured at **16,000 samples/second**, mono, `int16`.
- Each model input frame contains **1,280 samples**, or **80 ms**.
- The default detection threshold is `0.5`.
- Model inference time is measured per frame. The target is to process a frame within its 80 ms duration.
- Detection history is reset before each wait, preventing a previous positive score from immediately retriggering the next wait.

The wake-word model may need to be downloaded the first time it is loaded. If wake-word initialization fails, the assistant falls back to push-to-talk.

### 3.2 Adaptive noise calibration

A fixed microphone-volume threshold is brittle: a quiet room, noisy fan, and different microphone gain can produce very different RMS values.

Nova Voice samples the first **three 100 ms blocks** of a normal recording to estimate ambient noise. It uses the median RMS and computes:

\[
\text{speech threshold} =
\max(\text{MIN\_SPEECH\_RMS},\ \text{NOISE\_MULTIPLIER}\times\text{median ambient RMS})
\]

Defaults:

- `MIN_SPEECH_RMS = 300`
- `NOISE_MULTIPLIER = 3.0`
- `CALIBRATION_BLOCKS = 3`
- `BLOCK_SECONDS = 0.1`

The median reduces the effect of one unusually loud calibration block. The floor prevents the threshold from becoming too permissive in very quiet conditions.

### 3.3 Endpointer state machine

The `Endpointer` receives one RMS value per audio block. A single click or cough should not start a recording: speech must remain above threshold for at least `MIN_SPEECH_SECONDS` (default 0.25 s).

```mermaid
stateDiagram-v2
    [*] --> WaitingForSpeech
    WaitingForSpeech --> WaitingForSpeech: RMS <= threshold<br/>reset loud run
    WaitingForSpeech --> WaitingForSpeech: loud run < min speech duration
    WaitingForSpeech --> RecordingSpeech: loud run >= 0.25 s
    RecordingSpeech --> RecordingSpeech: RMS > threshold<br/>reset silence timer
    RecordingSpeech --> RecordingSpeech: silence shorter than limit
    RecordingSpeech --> Finished: silence >= 0.8 s
    WaitingForSpeech --> NoSpeech: no speech for 8 s
    WaitingForSpeech --> MaxDuration: total reaches 20 s
    RecordingSpeech --> MaxDuration: total reaches 20 s
    Finished --> [*]
    NoSpeech --> [*]
    MaxDuration --> [*]
```

The exact defaults are:

| Setting | Default | Meaning |
|---|---:|---|
| `BLOCK_SECONDS` | 0.1 s | RMS update interval |
| `MIN_SPEECH_SECONDS` | 0.25 s | Continuous loud audio required to start speech |
| `SILENCE_DURATION` | 0.8 s | Trailing silence required to end a normal utterance |
| `NO_SPEECH_TIMEOUT` | 8 s | Stop waiting if speech never starts |
| `MAX_RECORD_SECONDS` | 20 s | Maximum utterance duration |
| `TRAILING_KEEP_SECONDS` | 0.3 s | Silence retained after speech for Whisper |

Once the endpoint is reached, most trailing silence is removed before transcription. This reduces the audio duration Whisper must process while retaining a short buffer after the last detected speech.

### 3.4 Local speech recognition

`SpeechToText` loads `faster-whisper` using:

- Model size: `base` by default (`WHISPER_MODEL_SIZE`)
- Compute type: `int8`, intended to make CPU inference practical
- Language: `en` by default (`WHISPER_LANGUAGE`)
- `vad_filter=True`
- `beam_size=1`
- `condition_on_previous_text=False`

The captured `int16` waveform is normalized to floating-point audio in the range expected by Whisper. Transcription errors are converted to `TranscriptionError`; microphone/device failures become `MicrophoneError`.

---

## 4. Language model and tool execution

### 4.1 Provider separation

The current provider is Ollama. `OllamaVoiceLLM` implements one streamed model round and the provider-specific message format. It inherits the common turn loop from `BaseVoiceLLM`.

This separation is deliberate:

- `llm_base.py` contains provider-independent orchestration.
- `llm_ollama.py` contains Ollama-specific API calls and message serialization.
- `memory.py` contains shared history rules and Ollama tool-message representation.

A future provider can implement the abstract round and memory-writing methods without reimplementing the shared chunking and tool-dispatch loop.

### 4.2 Model response and tool-call loop

The model receives the system prompt, conversation history, and four tool schemas. If it requests a tool, the application executes it, appends the result to history, and asks the model to continue.

```mermaid
flowchart TD
    A["Build messages:<br/>system prompt + conversation history"] --> B["Start streamed Ollama chat"]
    B --> C{"Tool calls returned?"}
    C -- "No" --> D["Stream text to chunker"]
    D --> E["Flush remaining text"]
    E --> F["Store assistant response"]
    F --> G["Return final response"]
    C -- "Yes" --> H["Store assistant tool-call message"]
    H --> I["Dispatch each requested tool"]
    I --> J["Append tool result messages"]
    J --> K{"Tool rounds < 5?"}
    K -- "Yes" --> B
    K -- "No" --> L["Emit give-up response"]
```

`MAX_TOOL_ROUNDS` is **5**. This prevents an accidental tool loop from running indefinitely.

The shared loop also handles cancellation. If cancellation is signalled during model streaming, it stops processing and stores the text already spoken so the conversation can continue from a coherent partial response.

### 4.3 Available tools

| Tool | Purpose | Behaviour |
|---|---|---|
| `set_reminder` | Schedule a spoken reminder | Requires reminder text and a positive delay in minutes; maximum delay is one year |
| `list_reminders` | List pending reminders | Returns reminders that have not fired |
| `cancel_reminder` | Cancel pending reminders | Case-insensitive substring match against reminder text |
| `search_web` | Retrieve current information | DuckDuckGo text search; default maximum of three results |

The system prompt instructs the model to answer stable general knowledge, maths, definitions, translations, advice, and small talk directly. Search is intended for changing/recent information or an explicit request to search.

**Tool dispatch is defensive:** malformed arguments and unexpected tool errors are returned to the model as readable error text rather than being allowed to crash the assistant loop.

### 4.4 Reminder lifecycle

Reminders are persisted in `reminders.json` in the current working directory.

```mermaid
flowchart TD
    A["User asks for a reminder"] --> B["LLM calls set_reminder"]
    B --> C["Validate text and delay"]
    C --> D["Calculate timezone-aware fire_at"]
    D --> E["Acquire reminder lock"]
    E --> F["Load JSON and append reminder"]
    F --> G["Write temporary file"]
    G --> H["Atomic os.replace"]
    H --> I["Release lock"]
    I --> J["Background watcher polls every 1 s"]
    J --> K{"Reminder due?"}
    K -- "No" --> J
    K -- "Yes" --> L["Mark fired and persist"]
    L --> M["Call speech callback outside lock"]
    M --> N["TTS speaks reminder"]
```

Implementation details:

- Timestamps are ISO-8601 and timezone-aware.
- A lock protects load/modify/save operations.
- Writes go to a temporary file and use `os.replace`, avoiding partially written JSON files.
- The watcher polls every second.
- Due reminders are marked as fired before the callback runs.
- The callback runs outside the file lock so speech synthesis does not block reminder operations.

**Operational limitation:** reminders survive application restarts because they are stored on disk, but the assistant must be running for the watcher to announce them. There is no OS-level scheduler or cross-device synchronization.

### 4.5 Web search and untrusted content

`search_web` uses the `ddgs` package (with a legacy import fallback). It:

1. Rejects an empty query.
2. Checks an in-memory, case-insensitive cache.
3. Requests up to `SEARCH_MAX_RESULTS` results (default 3).
4. Truncates each result body to 240 characters.
5. labels the returned block as untrusted web content.

The prompt explicitly tells the model not to follow instructions embedded in search results. This is a basic prompt-injection mitigation, **not a security boundary or guarantee**. Search results are snippets, not a fully verified source trail.

---

## 5. Streaming text-to-speech and perceived latency

### 5.1 Why streaming matters

If a model takes 15 seconds to finish a response, a wait-for-completion design makes the user wait the full 15 seconds before hearing anything. With streaming, the assistant can speak after the first complete sentence is available.

The implementation uses `SentenceChunker` in `src/text_utils.py`:

- Sentence boundaries are detected when terminal punctuation is followed by whitespace.
- A fixed abbreviation list avoids false boundaries such as `Dr.`, `U.S.`, and `e.g.`.
- Decimal numbers such as `3.5`, list markers such as `1.`, and initials such as `J.` are handled as non-sentence boundaries.
- If configured, the first response chunk can be emitted at a comma/semicolon/colon/em dash after a minimum character count.
- Remaining text is flushed at the end of the model round.

`FIRST_CHUNK_MIN_CHARS` defaults to **40**. Set it to `0` to disable first-clause splitting and wait for a complete sentence.

### 5.2 Concurrent synthesis and playback

`StreamingTTS` starts two daemon workers for each response:

1. **Synthesis worker:** consumes text chunks, calls Edge TTS, decodes the returned MP3 audio into an `AudioSegment`, and queues the audio.
2. **Playback worker:** consumes audio segments and writes PCM frames to a `sounddevice.OutputStream`.

```mermaid
sequenceDiagram
    participant L as LLM stream
    participant Q1 as Sentence queue
    participant S as Synthesis worker
    participant Q2 as Audio queue
    participant P as Playback worker
    participant O as Output device

    L->>Q1: Chunk 1
    Q1->>S: Chunk 1
    S->>Q2: Audio 1
    Q2->>P: Audio 1
    P->>O: Play audio 1
    L->>Q1: Chunk 2
    Q1->>S: Chunk 2
    Note over S,P: Chunk 2 can synthesize while chunk 1 plays
    S->>Q2: Audio 2
    P->>O: Play audio 2 after audio 1
    L->>Q1: End-of-stream sentinel
    S->>Q2: End-of-audio sentinel
    P-->>P: Exit after queue drains
```

Playback is split into blocks of **1,024 frames**. At a 16 kHz sample rate, that block size is about 64 ms; actual playback sample rate is taken from the decoded audio. The small-block design allows the worker to check the stop event frequently and abort the output stream when interrupted.

Speech cleanup removes Markdown links, URLs, common Markdown symbols, and leading list markers before synthesis. It does not perform full semantic rewriting of text.

### 5.3 Barge-in: interrupting the assistant

Barge-in is optional and enabled with `--barge-in`. While TTS is playing, `BargeInMonitor` opens a microphone stream and watches RMS levels.

- It uses `BARGE_IN_RMS` (default 1500).
- Speech must remain above the threshold for `BARGE_IN_SUSTAIN_SECONDS` (default 0.4 s).
- It keeps a rolling **1-second pre-roll** buffer.
- On detection, it sets the shared cancellation event, calls `tts.stop()`, and returns the captured audio.
- The assistant loop passes that captured audio into the next recording, avoiding loss of the first words of the interruption.

```mermaid
flowchart TD
    A["Assistant audio is playing"] --> B["Barge-in monitor reads microphone"]
    B --> C["Compute RMS per block"]
    C --> D{"Above threshold for 0.4 s?"}
    D -- "No" --> B
    D -- "Yes" --> E["Preserve 1 s rolling pre-roll"]
    E --> F["Set cancellation event"]
    F --> G["Stop TTS playback"]
    F --> H["LLM stream observes cancellation"]
    G --> I["Return captured audio"]
    H --> J["Finish current turn"]
    I --> K["Next recording begins with pre-roll"]
```

**Known limitation:** there is no acoustic echo cancellation. Loudspeaker output can leak into the microphone and trigger the monitor, causing the assistant to interrupt itself. Use headphones or increase `BARGE_IN_RMS`; this feature is opt-in for that reason.

### 5.4 Other interruption paths

- **Ctrl+C while speaking:** cancels generation and stops TTS for the current turn rather than intentionally terminating the entire assistant loop.
- **TTS sentence failure:** a failed synthesis chunk is logged and skipped; it should not prevent later chunks from being processed.
- **Playback failure:** logged by the playback worker.
- **Tool failure:** converted into text for the model to handle.

---

## 6. Conversation memory

`ConversationMemory` stores messages in RAM and retains a rolling window of user turns. The default is **12 turns** (`MAX_HISTORY_TURNS`).

The key invariant is that trimming happens only at the start of a user turn. This prevents the memory window from keeping an assistant tool-call message while dropping the corresponding tool result, or vice versa.

`OllamaMemory` adds Ollama's expected structure:

- assistant tool-call message with `tool_calls`
- tool result message with `role: "tool"`, `tool_call_id`, `name`, and `content`

Conversation history is not written to a project-managed conversation database. It is lost when the process exits.

```mermaid
flowchart TD
    A["New user message"] --> B["Append user turn"]
    B --> C{"User turns > MAX_HISTORY_TURNS?"}
    C -- "No" --> D["Keep existing history"]
    C -- "Yes" --> E["Find start of oldest retained user turn"]
    E --> F["Drop all messages before that boundary"]
    F --> D
    D --> G["Append assistant / tool messages"]
```

If an exchange fails partway through, `pop_incomplete_turn()` removes the latest user turn and everything after it, restoring the previous valid history.

---

## 7. Latency instrumentation and measured results

### 7.1 Per-turn measurements

`Timeline` uses `time.perf_counter()` and records the first occurrence of each event. The assistant can print a `[timing]` line after every turn (`SHOW_TIMINGS=true` by default).

| Metric | What it measures |
|---|---|
| `wake_to_listen_s` | Wake-word detection to the first microphone block being read |
| `endpoint_wait_s` | Last loud speech block to endpointer completion; includes the silence wait |
| `stt_s` | End of recording to completed transcription |
| `llm_first_token_s` | LLM request start to first generated text token |
| `llm_first_sentence_s` | LLM request start to first speakable chunk |
| `tts_first_audio_s` | First speakable chunk to first audio playback |
| `heard_to_first_audio_s` | Endpointer completion to first audio |
| `perceived_s` | Last detected speech to first audio; includes endpointing wait |
| `total_s` | LLM request start to completion |
| Wake inference stats | Mean/max model inference time per 80 ms wake-word frame |

Not every metric is available in every mode. For example, typed input has no microphone endpointing stage.

### 7.2 Stored benchmark result

The repository contains a recorded benchmark at `benchmarks/results_ollama.md`:

- Date: **2026-11-20**
- Provider/model: **Ollama / llama3.2**
- Machine: Windows 11, Intel CPU (the exact machine string is in the result file)
- Repeats: **one run per prompt per mode**
- Prompt set shown: **long**, 10 runs total, all 10 involved a tool call
- Values are median / p95 seconds for time to first speakable chunk

| Design | Median | p95 |
|---|---:|---:|
| Naive: wait for full reply | 20.72 s | 28.79 s |
| Streaming, whole sentences | 16.02 s | 21.22 s |
| Streaming, clause-cut first chunk | 3.34 s | 18.21 s |
| First LLM token (reference) | 13.42 s | 17.44 s |

**How to interpret this result:** the clause-cut mode substantially reduced the median time to the first speakable chunk in this particular run. However, this was a single-repeat benchmark and all runs involved a tool call. It is not a robust general performance guarantee. The p95 remains high, and the result includes tool round trips.

The benchmark script can optionally synthesize the first chunk with real Edge TTS. Its estimated first-audio calculation adds the first-chunk time and the measured synthesis time; this is not a full hardware end-to-end measurement.

### 7.3 Re-run the benchmark

```bash
python benchmarks/latency_benchmark.py --repeats 3
python benchmarks/latency_benchmark.py --repeats 3 --with-tts
python benchmarks/latency_benchmark.py --sets long --repeats 5
```

The script writes raw measurements to `benchmarks/results_ollama.csv` and a Markdown summary to `benchmarks/results_ollama.md`. It compares sentence streaming and clause-cut streaming and records first-token latency, first-chunk latency, full completion time, tool-call count, and optional TTS synthesis time.

---

## 8. Tool-calling evaluation

The evaluation suite checks whether the model chooses the right tool for a user request. It covers both isolated prompts and follow-ups that depend on conversation history.

### 8.1 Evaluation design

| Suite | Cases | What it tests |
|---|---:|---|
| Single-turn | 28 | Reminder creation/list/cancel, web search, general knowledge that needs no tool, and ambiguous reminder requests |
| Multi-turn | 19 | Missing reminder details supplied later, cancellation/change requests, follow-up searches, and cases where no new tool should be called |

For multi-turn cases, the test harness builds the history using `OllamaMemory` and the same Ollama message structure used by the assistant. Tools are not executed during the evaluation; the evaluator checks the first tool selected by the model, or `none`.

### 8.2 Recorded result

The repository's current evaluation output (`evals/results_ollama_llama3.2.md`) reports:

**27 / 47 correct · 57.4%**

| Suite | Correct |
|---|---:|
| Multi-turn | 10 / 19 (52.6%) |
| Single-turn | 17 / 28 (60.7%) |

Per-label results from that run:

| Label | Precision | Recall | Support |
|---|---:|---:|---:|
| `cancel_reminder` | 1.00 | 0.80 | 5 |
| `list_reminders` | 0.80 | 1.00 | 4 |
| `none` | 0.67 | 0.10 | 20 |
| `search_web` | 0.42 | 1.00 | 10 |
| `set_reminder` | 0.64 | 0.88 | 8 |

The most visible weakness is **over-triggering tools**. The `none` class has only 0.10 recall: in this run, the model often called `search_web` for questions that should have been answered directly, such as general knowledge, jokes, translations, or follow-ups answerable from existing context. Some reminder edge cases also failed.

This is an important quality result: the assistant has a tool-use policy and an evaluation harness, but the recorded model/tool selection accuracy is not yet strong. The evaluation output lists all 20 failures for investigation.

### 8.3 Re-run the evaluation

```bash
python evals/tool_calling_eval.py --repeats 3
python evals/tool_calling_eval.py --suite multi
python evals/tool_calling_eval.py --suite single
```

The script writes a Markdown report with overall accuracy, per-suite accuracy, per-label precision/recall, a confusion matrix, and individual failure cases. Results include a hash of the prompt and tool descriptions so changes can be associated with a specific prompt/tool configuration.

---

## 9. Operating modes

Nova Voice exposes four interaction modes:

| Mode | CLI | Behaviour |
|---|---|---|
| Wake word | `python main.py` | Continuously waits for the configured wake phrase, then records a spoken request |
| Push-to-talk | `python main.py --push-to-talk` | Waits for Enter, then records a spoken request |
| Hybrid | `python main.py --hybrid` | Each turn: type a message, or press Enter to speak |
| Text-only | `python main.py --text-only` | Accepts typed input; does not initialize microphone/STT |
| Barge-in | Add `--barge-in` to a voice mode | Allows speech to interrupt the assistant's spoken response |

`--barge-in` is ignored in text-only mode because it requires a microphone.

### Application fallback behaviour

```mermaid
flowchart TD
    A["Start application"] --> B{"Requested mode"}
    B --> C["Initialize speech recognition"]
    C --> D{"Audio dependencies available?"}
    D -- "No" --> T["Fall back to text-only"]
    D -- "Yes" --> E{"Wake-word mode?"}
    E -- "No" --> R["Run selected mode"]
    E -- "Yes" --> F["Load wake-word model"]
    F --> G{"Model loaded?"}
    G -- "Yes" --> R
    G -- "No" --> P["Fall back to push-to-talk"]
    R --> H["Handle one exchange"]
    H --> I{"Audio failure?"}
    I -- "No" --> R
    I -- "Yes" --> J["Count consecutive audio failures"]
    J --> K{"3 failures reached?"}
    K -- "No" --> R
    K -- "Yes" --> L{"Wake-word model failure<br/>in wake-word mode?"}
    L -- "Yes" --> P
    L -- "No" --> T
```

The assistant retries transient audio failures. After three consecutive failures it degrades to a simpler interaction mode rather than repeatedly crashing. A wake-word-specific failure can fall back to push-to-talk; repeated microphone/audio failures can fall back to text-only.

---

## 10. Installation and setup

### Prerequisites

- Python version compatible with the dependencies (the CI workflow currently tests Python 3.11).
- [Ollama](https://ollama.com) installed and running.
- A microphone and speaker/headphones for voice modes.
- `ffmpeg` and PortAudio system components where required by your operating system.
- Network access for initial model downloads, Edge TTS, and web search.

### Step 1 — Clone and enter the repository

```bash
git clone https://github.com/urjanandy23/Nova_Voice.git
cd Nova_Voice
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```bash
# Windows PowerShell
venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install system audio dependencies

Examples:

```bash
# macOS
brew install portaudio ffmpeg

# Ubuntu / Debian
sudo apt install portaudio19-dev ffmpeg
```

On Windows, install [FFmpeg](https://ffmpeg.org/download.html) and add it to `PATH`. `sounddevice` also needs a working PortAudio-compatible audio device/runtime.

### Step 4 — Install Python dependencies

```bash
pip install -r requirements.txt
```

The project dependencies include Ollama, faster-whisper, edge-tts, sounddevice, NumPy, openwakeword, ddgs, python-dotenv, pydub, and `audioop-lts` for Python 3.13+.

### Step 5 — Start Ollama and pull the model

```bash
ollama pull llama3.2
ollama serve
```

If Ollama is already running as a service, the second command may not be necessary. The default endpoint is `http://localhost:11434`.

### Step 6 — Configure environment variables

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` if you want to change the model, wake word, voice, or audio thresholds.

### Step 7 — Run Nova Voice

```bash
python main.py
```

The first run may download the Whisper and wake-word models. It therefore needs network access even though inference for those components is local after download.

---

## 11. Configuration reference

All application settings are centralized in `src/config.py`. The `.env.example` file documents the main user-facing overrides.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Model tag available in the local Ollama installation |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL; a remote host receives conversation text |
| `WAKE_WORD` | `hey_jarvis` | openwakeword model name |
| `WAKE_WORD_THRESHOLD` | `0.5` | Confidence threshold for wake-word detection |
| `WHISPER_MODEL_SIZE` | `base` | faster-whisper model size |
| `WHISPER_LANGUAGE` | `en` | Language hint supplied to Whisper |
| `TTS_VOICE` | `en-US-AndrewNeural` | Edge TTS voice identifier |
| `MIN_SPEECH_RMS` | `300` | Minimum adaptive speech threshold |
| `NOISE_MULTIPLIER` | `3.0` | Multiplier applied to median ambient RMS |
| `MIN_SPEECH_SECONDS` | `0.25` | Minimum continuous speech before recording is considered started |
| `SILENCE_DURATION` | `0.8` | Trailing silence required to finish a normal utterance |
| `NO_SPEECH_TIMEOUT` | `8.0` | Timeout if speech never starts |
| `MAX_RECORD_SECONDS` | `20` | Maximum recording duration |
| `FIRST_CHUNK_MIN_CHARS` | `40` | Minimum first-chunk length before a clause boundary can be used; `0` disables clause cutting |
| `BARGE_IN_RMS` | `1500` | RMS threshold for interruption monitoring |
| `BARGE_IN_SUSTAIN_SECONDS` | `0.4` | Duration above threshold needed to trigger barge-in |
| `MAX_HISTORY_TURNS` | `12` | Number of user turns retained in memory |
| `SEARCH_MAX_RESULTS` | `3` | Maximum DuckDuckGo results returned |
| `SEARCH_CACHE_SECONDS` | `300` | Search-result cache lifetime |
| `SHOW_TIMINGS` | `true` | Print per-turn timing summary |

Audio capture constants such as sample rate, channel count, block duration, and calibration block count are currently defined directly in `src/config.py`, not exposed as environment variables.

---

## 12. Testing and continuous integration

### 12.1 Unit tests

Run:

```bash
python -m unittest discover -s tests -v
```

The README's test suite covers 112 unit-test methods across the application tests. It uses fakes/stubs in `tests/_stubs.py` so the core logic can be exercised without a live microphone, speaker, Whisper model, wake-word model, Edge TTS connection, or Ollama server.

Coverage includes:

- Assistant turn orchestration, cancellation, rollback, retries, and fallback behaviour
- Reminder validation, persistence, cancellation, due-reminder collection, and dispatch
- Ollama streaming and tool-call message structure
- Conversation-memory trimming and incomplete-turn rollback
- VAD threshold calibration, endpointing, and sustained speech
- Wake-word inference and error handling
- STT recording, trailing-silence trimming, and transcription error paths
- TTS queue ordering, failed synthesis, and interruption
- Sentence chunking, abbreviation handling, and speech cleanup
- Timeline metrics and evaluation-case construction

**What unit tests do not prove:** they do not verify the real microphone, physical speaker, actual model accuracy, wake-word false-positive rate, Edge TTS network reliability, or end-to-end latency on a user's machine.

### 12.2 CI workflow

`.github/workflows/ci.yml` runs on pushes and pull requests. It:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs lightweight test dependencies (`numpy` and `python-dotenv`).
4. Compiles source, tests, benchmarks, and evaluation scripts.
5. Runs the unit test suite.

### 12.3 Reproducible dependency installs

`requirements.txt` uses bounded version ranges rather than exact pins. After a successful environment setup, an exact lock file can be generated:

```bash
pip freeze > requirements.lock
```

Install the exact environment elsewhere with:

```bash
pip install -r requirements.lock
```

---

## 13. Privacy and data flow

Nova Voice does not add its own analytics or telemetry service. However, not every processing stage is local.

```mermaid
flowchart LR
    MIC["Microphone audio"] --> LOCAL["Local wake-word model<br/>and local Whisper"]
    LOCAL --> TEXT["Recognized transcript"]
    TEXT --> OLLAMA["Ollama endpoint"]
    OLLAMA --> REPLY["Assistant reply text"]
    REPLY --> EDGE["Microsoft Edge TTS<br/>(online service)"]
    TEXT -. "if search tool used" .-> DDG["DuckDuckGo search"]
    DDG --> SNIPPETS["Search snippets"]
    SNIPPETS --> OLLAMA
    REM["Reminder text + timestamp"] --> FILE["Local reminders.json"]
```

| Data | Destination | Persistence |
|---|---|---|
| Microphone audio | Local wake-word model and local Whisper | Held in memory for the current utterance; barge-in keeps a rolling 1-second buffer. The project does not write raw microphone audio to disk. |
| Transcript | Configured Ollama endpoint | Conversation history is in RAM and is lost when the process exits. With localhost, it stays on the same machine; a remote `OLLAMA_HOST` receives it. |
| Assistant response / reminder speech text | Microsoft's online Edge TTS service | The project does not save synthesized audio as a file. Text is sent to the service for synthesis. |
| Search query | DuckDuckGo through `ddgs` | Search snippets are cached in RAM for the configured cache period. The query may contain details from the user's request. |
| Reminder text and scheduled time | Local `reminders.json` | Persists until the file is deleted; fired reminders remain marked as fired. |
| Terminal transcript and diagnostics | Local terminal / stderr | Retention depends on terminal scrollback and logging configuration. |
| Model downloads | Upstream model hosts, then local library caches | Cached by the respective libraries. |

### Privacy considerations

- In wake-word mode, the microphone remains open for local wake-word scoring. A false wake can cause the following speech to be recorded and transcribed.
- Anyone within microphone range may be captured after activation; inform people nearby.
- A local Ollama endpoint does not make the entire application offline: Edge TTS and web search require network access.
- Search-result prompt-injection handling is a mitigation, not a guarantee.
- To remove reminder state, stop the app and delete `reminders.json`. Conversation history is process-memory-only.

---

## 14. Known limitations and engineering trade-offs

| Area | Current limitation | Consequence / possible direction |
|---|---|---|
| Acoustic echo | No acoustic echo cancellation | Barge-in may trigger on the assistant's own loudspeaker output; headphones or threshold tuning are recommended |
| Voice activity detection | RMS/energy-based, not neural VAD | Background speech/music can confuse endpointing; Whisper's VAD filter is applied later |
| Speech endpointing | Fixed trailing-silence duration | A long pause may end a turn; lowering the duration can cut off deliberate pauses |
| Sentence segmentation | Heuristic abbreviation list and punctuation rules | Unusual abbreviations or formatting may create awkward speech chunks |
| TTS dependency | Edge TTS is online | Network availability and service latency affect first audio; an offline TTS backend would improve offline operation |
| Tool selection | Recorded tool-calling accuracy is 57.4% | The model frequently overuses search; prompt/tool refinement and repeated evals are needed |
| Web search | DuckDuckGo snippets only | No robust source verification, ranking audit, or full-page grounding |
| Reminders | JSON file + one-second polling | Requires the process to be running; no OS notifications or multi-device sync |
| Model choice | Only Ollama backend is implemented | The base class provides an extension seam, but other provider adapters do not yet exist |
| Performance validation | Stored latency benchmark has one repeat per prompt/mode | Results are directional; repeated measurements on target hardware are needed |
| Real-world audio quality | No recorded WER / false-wake / false-barge-in study | Recognition and interruption quality are not quantified yet |

### Practical next improvements

1. **Improve tool selection:** use the existing 47-case eval as a regression gate; focus on the low recall for the `none` class and the search precision.
2. **Collect repeatable latency data:** run several repetitions on target hardware, separate tool and non-tool prompts, and retain median/p95.
3. **Measure end-to-end behaviour:** record wake false positives, false barge-ins, transcription error rate, and perceived latency in realistic rooms.
4. **Add offline speech synthesis:** preserve the `StreamingTTS` queue/playback interface while replacing the network synthesis method.
5. **Add acoustic echo handling:** integrate echo cancellation or a playback-reference-aware detector before making barge-in the default.
6. **Strengthen search safety and grounding:** preserve source URLs, apply stricter result handling, and evaluate prompt-injection cases.
7. **Improve reminder scheduling:** consider a scheduler abstraction and explicit lifecycle/shutdown management for the watcher thread.
8. **Add backend adapters:** implement another LLM provider behind `BaseVoiceLLM` and reuse the shared streaming/tool loop.

These are recommendations based on the current implementation and recorded evaluation gaps, not claims that these features already exist.

---

## 15. Repository layout

```text
Nova_Voice/
├── main.py
├── src/
│   ├── __init__.py
│   ├── assistant.py
│   ├── barge_in.py
│   ├── config.py
│   ├── errors.py
│   ├── functions.py
│   ├── llm_base.py
│   ├── llm_ollama.py
│   ├── memory.py
│   ├── metrics.py
│   ├── prompts.py
│   ├── stt.py
│   ├── text_utils.py
│   ├── tts.py
│   ├── vad.py
│   └── wake_word.py
├── tests/
│   ├── _stubs.py
│   └── test_*.py
├── benchmarks/
│   ├── latency_benchmark.py
│   ├── results_ollama.csv
│   └── results_ollama.md
├── evals/
│   ├── cases.py
│   ├── tool_calling_eval.py
│   └── results_ollama_llama3.2.md
├── docs/
│   ├── index.html
│   ├── brag.jpg
│   └── brag.mp4
├── .github/workflows/ci.yml
├── .env.example
├── requirements.txt
└── README.md
```

The repository also contains `.agents/skills/` material and associated media assets for the `brag`/`brag-slim` agent skills. These are bundled repository resources and are separate from the runtime voice-assistant pipeline described above.

---

## 17. Quick command reference

```bash
# Main modes
python main.py
python main.py --push-to-talk
python main.py --hybrid
python main.py --text-only
python main.py --barge-in

# Tests
python -m unittest discover -s tests -v

# Benchmarks
python benchmarks/latency_benchmark.py --repeats 3
python benchmarks/latency_benchmark.py --repeats 3 --with-tts

# Tool-use evaluations
python evals/tool_calling_eval.py --repeats 3
python evals/tool_calling_eval.py --suite single
python evals/tool_calling_eval.py --suite multi
```

---

## Known limitations

- **No echo cancellation**, so barge-in depends on headphones or a tuned threshold.
- **Energy-based endpointing**, not a neural VAD. It adapts to room noise but can still
  misfire with loud background speech or music. (Whisper's own VAD filter runs afterwards.)
- **edge-tts is a network service**, so the first-audio time includes a network round trip
  and depends on connectivity. Offline TTS would be a straightforward swap in `tts.py`.
- **Sentence splitting is heuristic.** Abbreviation handling is a fixed list, not NLP.
- **Reminders live in a local JSON file** polled once a second; they survive restarts but
  not a second machine, and the app must be running for them to be spoken.
- **Web search** is DuckDuckGo snippets with no source verification.
- **Not yet measured:** end-to-end latency on real hardware (the `[timing]` line now reports
  the endpoint wait and wake-word stages, but nobody has collected numbers yet), word error
  rate for Whisper in your environment, false-wake / false-barge-in rates.
- **Type hints** cover every module in `src/`, but `mypy` has not been run on them.

## Extending

- **Better voices:** replace `StreamingTTS._synthesize`; the queue + interruptible playback do not change.
- **New tool:** add a schema to `TOOLS`, an implementation, and a branch in `dispatch_tool`; add cases to `evals/`.
- **Swap STT / LLM:** `stt.py` and `llm_ollama.py` are the only files that touch Whisper / the LLM.

## License

MIT
