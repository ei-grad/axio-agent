# axio-repl

`axio-repl` is a terminal coding assistant that runs an Axio agent with file and
shell tools. It auto-detects your LLM backend from environment variables and
streams every token and tool call directly to the terminal.

## Install

```bash
uv tool install axio-repl
```

Add optional transports:

```bash
# Anthropic Claude
uv tool install axio-repl --with axio-transport-anthropic

# Google Gemini
uv tool install axio-repl --with axio-transport-google
```

Within the monorepo workspace:

```bash
uv run axio-repl
```

## Start the REPL

```bash
axio-repl
```

Without `--transport`, the REPL takes the first installed transport, in entry
point order, whose catalogue entry allows automatic selection and whose
credentials are present (usually an API key variable such as `OPENAI_API_KEY`).
Account transports, `llama-cpp` and `openai-custom` are never picked
automatically. When nothing qualifies, the REPL names the variables it checked,
the account transports, and any transport package that failed to load, then exits.
A third-party transport registered as a plugin object with `open()` is opened
through that method and closed on exit; settings its catalogue entry marks as
unsupported (`--temperature`, `--max-tokens`, `--debug`) are rejected at startup.

## Account transports

`chatgpt` (from `axio-transport-openai`) and `antigravity` (from
`axio-transport-google`) use a subscription account instead of an API key:

```bash
axio-repl --transport chatgpt --model gpt-6-luna --effort low
axio-repl --transport antigravity --account ACCOUNT_ID
```

If no account is saved, startup asks whether to sign in and runs the browser
authorization before the terminal interface starts; piped input never prompts.
`--account ID` pins a saved account for the session and `--credentials PATH`
selects another credential file. The account closes when the REPL exits.

`/model` switches within the active account's catalogue. `/effort` maps onto the
model's advertised reasoning levels where the transport publishes them (ChatGPT);
otherwise it uses the prompt fallback. These transports reject
`--transport-base-url`, `--transport-api-key-env`, and any of `--temperature`,
`--max-tokens` or `--debug` they do not support; the matching commands report
that the setting is unsupported.

`/account` lists saved accounts and marks the active one. `/account ID` opens
another saved account, switches to that account's default model, and clears the
conversation history. `/logout` signs the active account out and
clears the history. Sign-in needs the terminal, which the REPL's input editor
owns, so `/login` does not sign in: use `axio-chatgpt login` or
`axio-antigravity login` from another shell, then `/account ID`. Account
commands entered during a turn wait for the turn boundary, except a bare
`/account` or `/login`. Background agents started before a switch keep the
account they started with.

## Platform and terminal model

`axio-repl` is POSIX-only. Interactive mode requires a terminal with POSIX
`termios` behavior; Windows is not supported.

The interactive UI stays on the terminal's primary screen buffer. It does not
enter the alternate screen and does not reserve a scroll region, so completed
REPL output remains in the terminal's normal scrollback. `prompt_toolkit` owns
only the editor and status lines. Before asynchronous output is written, those
temporary lines are erased; one serialized terminal owner writes the output and
then redraws the editor at its previous cursor position.

All interactive stdout, stderr, logging, background-agent output, and prompt
redraws pass through that owner. Its queues are bounded; sustained overload is
reported with an explicit `terminal output skipped` marker instead of growing
memory without limit. Terminal write failures stop the session rather than
silently losing later output. On shutdown the REPL restores the cursor,
autowrap, process streams, and terminal input state.

Reasoning, answer text, tool fields, and tool output establish and reset their
own style on every physical terminal line. A later block therefore cannot
inherit an earlier block's colour after a newline or asynchronous redraw.
Untrusted model text, tool arguments, streaming tool channels, incoming reports,
and tool results pass through an incremental terminal-control filter before
those styles are applied. CSI, OSC, DCS, APC, cursor, screen, scrollback, and
clipboard controls are removed even when a sequence spans multiple chunks;
ordinary text, newlines, and tabs remain.

Tool calls and their responses carry a stable display badge for the lifetime of
the REPL process:

```text
▶ write_file #001
✓ write_file #001
✗ shell #002
```

`#001` is a monotonic session-local ordinal correlated with the opaque provider
tool-use ID; it is not a truncated form of that ID. It expands after `#999` and
is never reused within the process, while a new REPL process starts again at
`#001`. Provider events, model context, and journal records retain the original
ID without this display metadata. Response badges are always written before the
result presentation, including empty results, streamed results whose content is
not replayed, and successful write acknowledgements whose redundant body is
hidden. Powerline uses filled semantic badges. `NO_COLOR` retains the visible
glyph, tool name, and ordinal without ANSI styling.

Decoded tool argument fields are buffered until their first newline or field
completion, whether the editor is open or idle. A completed single-line field
is written inline. The first decoded newline instead writes the parameter header
once and starts an unindented value block at column zero; subsequent complete
natural lines appear immediately while the incomplete tail remains buffered. A
long newline-free value deliberately waits for field completion, so its
sanitized display buffer is proportional to that value's length.

In coloured output, each parameter header starts with one tool-accent background
cell and a normal separating space. Consecutive headers form a one-cell margin;
block value rows have neither that margin nor artificial indentation. `NO_COLOR`
omits the cell and separator, placing the label at column zero. ANSI-stripped
coloured output has this shape:

```text
  path: .
  content:
first line
  indentation belongs to the value
  mode: overwrite
```

An out-of-band submitted input, incoming message, or tool-call or agent source
switch cannot pass an already received incomplete value. Before that insertion,
the renderer promotes the field to block form if necessary, writes the
accumulated tail as a complete physical line, then resumes block content at
column zero without repeating the header. This remains a display-only
projection: the parser receives every raw `ToolInputDelta` exactly and does not
interpret or rewrite malformed provider content.

The bottom panel continuously reports the active agent phase: idle, waiting for
the model, reasoning, responding, or the names and counts of active tools. REPL
startup details, slash-command help/results, queue warnings, and interruption
causes are temporary panel feedback, not conversation output. Background
lifecycle summaries use the panel too; the actual background report remains in
the conversation log and model context. Accepting a slash command therefore
creates neither an `InputReceived` journal record nor a model message. A command
that changes durable configuration still records the resulting
`ConfigurationChanged` event.

The REPL picks the first transport whose environment variable is set:

| Transport | Env Variable | Package |
|---|---|---|
| `google` | `GEMINI_API_KEY` | `axio-transport-google` |
| `google-vertex` | `GOOGLE_GENAI_USE_VERTEXAI` | `axio-transport-google` |
| `anthropic` | `ANTHROPIC_API_KEY` | `axio-transport-anthropic` |
| `openai` | `OPENAI_API_KEY` | `axio-transport-openai` |
| `nebius` | `NEBIUS_API_KEY` | `axio-transport-openai` |
| `openrouter` | `OPENROUTER_API_KEY` | `axio-transport-openai` |

Override with `--transport <name>`. `--model` is looked up in that transport's registry by
exact id, so an id it does not carry raises `KeyError` rather than being passed through:

```bash
axio-repl --transport anthropic --model claude-sonnet-4-6
axio-repl --transport google --model gemini-3.1-pro-preview
```

(persistent-configuration-and-agent-bundles)=

## Persistent configuration and agent bundles

The REPL reads optional global defaults from
`${AXIO_CONFIG_DIR:-${XDG_CONFIG_HOME:-~/.config}/axio}/config.yaml`. Named
agents are self-contained directories below `agents/` and are selected with
`--agent`. A minimal layout uses these three paths:

```text
~/.config/axio/config.yaml
~/.config/axio/agents/local/agent.yaml
~/.config/axio/agents/local/instructions.md
```

List bundles without initializing a transport or Docker:

```bash
axio-repl --list-agents
```

The global file is optional. It supplies defaults shared by every invocation:

```yaml
version: 1
defaults:
  runtime:
    max_iterations: 100
    theme: default
    session_log: true
    session_replay: false
  sandbox:
    backend: docker
    image: axio-agent-sandbox:standard
    memory: 4g
    cpus: "2"
```

An agent manifest overlays those defaults. This bundle replaces the long
llama.cpp plus devpi command with `axio-repl --agent local`:

```yaml
# ~/.config/axio/agents/local/agent.yaml
version: 1
description: Local llama.cpp coding agent
model_context: |-
  Network access is routed through the configured local policy proxy.
  Denied requests are policy outcomes, not transient connectivity failures.
instructions:
  - instructions.md

transport:
  name: llama-cpp
  base_url: http://127.0.0.1:18080/v1

runtime:
  temperature: 0.2
  effort: high
  max_tokens: 16384
  max_iterations: 1000
  debug: false
  agent_actions: "off"
  theme: default
  powerline: true
  session_log: true
  session_replay: false

sandbox:
  backend: docker
  image: axio-agent-sandbox:standard
  network: axio-agent-egress
  memory: 4g
  cpus: "2"
  no_proxy: devpi
  registries:
    pypi: http://devpi:3141/root/pypi/+simple/

tools:
  - read_file
  - write_file
  - patch_file
  - list_files
  - search_files
  - shell
  - run_agent
  - spawn_agent
  - interrupt_agent
  - stop_agent
  - list_peers
  - send_message
  - monitor
```

`model` is optional; omit it to retain the transport default. The same applies
to every nested setting. `tools: [all]` enables the complete built-in set and
`tools: [none]` disables it. A named list preserves the REPL's canonical tool
order. Docker-only `run_python` and environment-dependent `ast_grep` can be
named when that backend actually provides them. Unknown or unavailable names,
duplicates, and mixing `all` or `none` with named tools are errors.

`model_context` is an optional trusted operator-policy description accepted
only in the selected `agent.yaml`; it is not a layered global default and has
no environment or CLI override. The exact block is supplied once to the main
agent and its local children. It describes policy but does not enforce it, so
do not put credentials, mutable guard state, or untrusted external content in
it. `description` remains catalog/UI text and is not sent to the model.

For an authenticated LLM endpoint, store only the environment-variable name:

```yaml
transport:
  name: openai
  base_url: https://llm.internal.example/v1
  api_key_env: AXIO_INTERNAL_LLM_TOKEN
```

Set `AXIO_INTERNAL_LLM_TOKEN` in the process environment or a service-manager
secret store. A missing reference is a startup error. The secret is passed to
the transport constructor; it is not retained in the resolved profile or
emitted as a configuration event. PyPI and Cargo URLs containing credentials
are rejected. No registry field is a secret channel; use an internal
download-only frontend when registry authentication is required.

The complete sandbox form is:

```yaml
sandbox:
  backend: docker              # auto, docker, or none
  image: axio-agent-sandbox:standard
  network: axio-agent-egress   # must be a user-defined Internal=true network
  memory: 4g
  cpus: "2"
  proxy: http://mitmania:3128
  no_proxy: nexus.internal,artifactory.internal
  registries:
    pypi: https://nexus.internal/repository/pypi-all/simple
    npm: https://nexus.internal/repository/npm-all/
    cargo: sparse+https://nexus.internal/repository/cargo-all/
    go: https://nexus.internal/repository/go-all/
    go_sumdb: sum.golang.org https://nexus.internal/repository/go-sumdb/
  datasets: /srv/axio-datasets
  ca_certificate: /srv/axio-pki/egress-ca-bundle.pem
```

The network/cache architecture and concrete devpi, Nexus, and Artifactory
recipes are documented in {ref}`Docker sandbox <restricted-packages-and-datasets>`.

### Resolution and validation

Configuration resolves in this order, from lowest to highest precedence:

1. built-in defaults;
2. global `config.yaml` defaults;
3. the selected `agents/<name>/agent.yaml`;
4. `AXIO_REPL_*` environment overrides;
5. explicitly supplied CLI flags.

Transport-native variables such as `LLAMA_CPP_BASE_URL` remain constructor
fallbacks only when no resolved `transport.base_url` is present. Select a bundle
with `AXIO_REPL_AGENT` instead of `--agent`, or relocate the whole configuration
root with `AXIO_CONFIG_DIR`/`--config-dir`.

The environment layer maps directly to manifest fields:

| Area | Variables |
|---|---|
| Agent/transport | `AXIO_REPL_AGENT`, `AXIO_REPL_TRANSPORT`, `AXIO_REPL_TRANSPORT_BASE_URL`, `AXIO_REPL_TRANSPORT_API_KEY_ENV`, `AXIO_REPL_MODEL` |
| Runtime | `AXIO_REPL_TEMPERATURE`, `AXIO_REPL_EFFORT`, `AXIO_REPL_MAX_TOKENS`, `AXIO_REPL_MAX_ITERATIONS`, `AXIO_REPL_DEBUG`, `AXIO_REPL_AGENT_ACTIONS`, `AXIO_REPL_THEME`, `AXIO_REPL_POWERLINE`, `AXIO_REPL_SESSION_LOG`, `AXIO_REPL_SESSION_REPLAY`, `AXIO_REPL_SESSION_LOG_DIR` |
| Sandbox | `AXIO_REPL_SANDBOX`, `AXIO_REPL_SANDBOX_IMAGE`, `AXIO_REPL_SANDBOX_NETWORK`, `AXIO_REPL_SANDBOX_MEMORY`, `AXIO_REPL_SANDBOX_CPUS`, `AXIO_REPL_SANDBOX_PROXY`, `AXIO_REPL_SANDBOX_NO_PROXY`, `AXIO_REPL_SANDBOX_DATASETS`, `AXIO_REPL_SANDBOX_CA_CERT` |
| Registries | `AXIO_REPL_SANDBOX_PYPI_INDEX`, `AXIO_REPL_SANDBOX_NPM_REGISTRY`, `AXIO_REPL_SANDBOX_CARGO_INDEX`, `AXIO_REPL_SANDBOX_GO_PROXY`, `AXIO_REPL_SANDBOX_GO_SUMDB` |
| Tools | `AXIO_REPL_TOOLS` as a comma-separated list, `all`, or `none` |

Both files require integer `version: 1`. Unknown or duplicate YAML keys are
errors. Instruction files must be relative paths confined to their bundle and
must exist; their combined UTF-8 content is limited to 1 MiB. Relative dataset,
CA, and session-log paths are confined to the file that declares them; absolute
paths are allowed. `agent.yaml` instructions are loaded before project
`AGENTS.md` instructions, and both are included in the system prompt. Mutable
session state and secrets are never written into an agent bundle.

Long CLI options must be written in full. Abbreviations such as `--temp` are
rejected so an abbreviated option cannot bypass CLI-over-config precedence.

## Single-prompt mode

Pass a prompt as an argument for non-interactive use:

```bash
axio-repl "list the files in this project"
axio-repl --transport openai "write tests for src/auth.py"
```

## CLI flags

| Flag | Default | Description |
|---|---|---|
| `--agent` | `AXIO_REPL_AGENT` or none | Named bundle below `CONFIG_DIR/agents` |
| `--config-dir` | XDG config directory | Configuration root; overrides `AXIO_CONFIG_DIR` |
| `--list-agents` | off | List named bundles and exit without starting a transport |
| `--version` | off | Show distribution, launcher, module, interpreter, and local Git provenance, then exit |
| `--transport` | auto | Transport name (see table above) |
| `--transport-base-url` | transport default | Transport API base URL |
| `--transport-api-key-env` | none | Environment variable containing the transport API key |
| `--model` | transport default | Model name |
| `--temperature` | transport default | Sampling temperature |
| `--effort` | `default` | Effort: `none`, `low`, `medium`, `high`, `xhigh`, or `max` |
| `--max-tokens` | transport default | Max output tokens |
| `--max-iterations` | 1000 | Max agent iterations |
| `--debug` | off | Log raw request/response bodies |
| `--no-debug` | off | Explicitly disable debug logging after config resolution |
| `--agent-actions` | on | Stream actions from non-active agents (`on` or `off`) |
| `--theme` | `default` | Terminal palette: `default` or `monochrome` |
| `--powerline` | interactive TTY | Explicitly use Powerline segments for the prompt, tool names, and agent frames |
| `--no-powerline` | — | Explicitly disable Powerline presentation after config resolution |
| `--session-log-dir` | XDG state directory | Root for semantic journals and optional replay files |
| `--no-session-log` | off | Disable the default semantic journal |
| `--session-log` | on | Explicitly enable semantic journaling after config resolution |
| `--session-replay` | off | Record exact binary terminal/input replay, including raw keystrokes |
| `--no-session-replay` | — | Explicitly disable replay after config resolution |
| `--resume SESSION_JSONL` | none | Resume a stopped interactive session from its semantic journal |
| `--sandbox` | auto | Run file and shell tools in a container: `auto`, `docker`, `none` |
| `--sandbox-image` | `axio-agent-sandbox:standard` | Locally built image for `--sandbox docker` |
| `--sandbox-network` | none | User-defined internal Docker network for restricted service access |
| `--sandbox-memory` | `256m` | Container memory limit |
| `--sandbox-cpus` | `1.0` | Container CPU limit |
| `--sandbox-proxy` | none | HTTP(S) policy proxy URL |
| `--sandbox-no-proxy` | none | Comma-separated internal proxy bypass hostnames |
| `--sandbox-pypi-index` | none | Internal PyPI/simple index URL |
| `--sandbox-npm-registry` | none | Internal npm registry URL |
| `--sandbox-cargo-index` | none | Internal Cargo registry index URL |
| `--sandbox-go-proxy` | none | Internal Go module proxy URL |
| `--sandbox-go-sumdb` | Go default | Explicit `GOSUMDB` setting for an internal checksum database/proxy |
| `--sandbox-datasets` | none | Host directory mounted read-only at `/datasets` |
| `--sandbox-ca-cert` | none | Full CA bundle (system roots plus interception CA) mounted read-only for common clients |
| `--tools` | all | `all`, `none`, or a comma-separated tool whitelist |
| `--account ID` | saved selection | Account for `chatgpt` or `antigravity` |
| `--credentials PATH` | transport default | Credential file for an account transport |
| `--mcp-config PATH` | none | Additional MCP configuration file, applied last; repeatable |
| `--isolated` | off | Skip automatic `AGENTS.md`, skill directories and MCP files |
| `--project-root PATH` | Git root | Project root containing the working directory |
| `--workspace-root PATH` | none | Additional independent workspace root; repeatable |
| `--instructions-file PATH` | none | Explicit session instructions; repeatable |
| `--instructions-max-bytes N` | 131072 | Total instruction size limit |
| `--instructions-explain PATH` | none | Show the instruction chain for `PATH` and exit |
| `--skills-dir PATH` | none | Additional local skills directory; repeatable |
| `--skills-list` | off | List local skills and exit |
| `--why`, `--config-explain` | off | Explain configuration and check MCP servers without a transport, then exit |

Interactive TTY sessions use Powerline presentation by default. It uses filled colour segments with `U+E0B0` (``)
separators. The terminal font must provide that glyph; the REPL does not substitute a plain-text fallback. Use
`--no-powerline` or set `runtime.powerline: false` for the plain presentation.

`NO_COLOR` disables application-owned ANSI styling and Powerline regardless of
the selected `--theme`. A one-shot invocation also selects this plain
presentation whenever stdout is not a TTY. Interactive `prompt_toolkit` still
uses terminal cursor controls for editor redraws; `NO_COLOR` governs colour and
presentation styling, not those required input-control sequences.

The active editor prompt contains only the effective-UID username: plain mode
renders `username>`, while Powerline mode renders a filled ` username ` segment
followed by ``. In the default theme the label is black on a white background;
the editor and persistent message body after it use the terminal's normal
foreground and background. After Enter accepts a user message, the persistent
scrollback line gains a local `HH:MM` timestamp captured synchronously at that
keypress. Queueing, admission, and model-start delays do not change it; recalled
text gets a new timestamp when resubmitted. The username comes from the system
account database, not `USER`; terminal recordings and provider-visible runtime
metadata expose it, while recordings also expose submission times.

`axio-repl --version` exits before agent configuration, sandbox, or provider
initialization. Its local-only report identifies the distribution version,
resolved launcher, imported module source, Python interpreter, and the short Git
revision when the module is inside a checkout. Installed wheels without checkout
metadata report the revision as unavailable.

## Semantic journals and exact replay

The REPL writes an append-only semantic JSONL journal by default. Each invocation creates:

```text
${XDG_STATE_HOME:-~/.local/state}/axio/sessions/YYYY/MM/DD/<session-id>/session.jsonl
```

The printed `Semantic log:` line gives the exact path. It is sent to stderr in
single-prompt mode so stdout remains the agent's streamed answer. Choose another
root with `--session-log-dir <directory>`, or disable the journal explicitly
with `--no-session-log`.

The log is independent of terminal focus and display filtering. It includes the
main agent and hidden foreground/background subagents: user input, successfully
committed context messages (including complete tool calls and results),
lifecycle events, configuration changes, and the correlation between child
outcomes and their delivery routes. It also contains sparse resumable
checkpoints for text and tool fragments from a turn that may end before its
context commit. Token-level text/tool deltas and provider reasoning are not
semantic records. Media bytes are stored by content hash in an adjacent
`attachments/` directory.

`session_start` is written and fsynced before normal session work begins. The
hot path only admits records to a bounded in-memory queue; admission does not
claim that an individual record is durable. The journal drains and
fsyncs at successfully committed context mutations, completed turns, outcome
delivery, pending-input buffer/recall/claim/delivery transitions, interruption
barriers, editor snapshots, recovery application, agent shutdown, and clean
session shutdown. This preserves live streaming while making every state
transition needed for deterministic recovery an explicit durability boundary.

If the process stops abruptly, every record through the last successful
boundary is retained. Every record accepted after that boundary may
be lost; alternatively, some prefix can reach disk. The on-disk result is valid
newline-delimited JSON through all complete records, with at most one final
unterminated line from an interrupted write. `read_journal()` ignores only that
tail, and `recover_journal_tail()` validates the complete prefix before
truncating it. Malformed newline-terminated or earlier records are reported as
corruption rather than silently skipped.

This recovery rule does not mask storage-media corruption or broader filesystem
failures; those remain hard errors.

To resume, pass the stopped session's exact journal path:

```bash
axio-repl --resume ~/.local/state/axio/sessions/2026/08/14/<session>/session.jsonl
```

The new session replays main-agent context as distinct messages, restores
pending Enter submissions and the last durable editor snapshot, and
materializes available partial text, tool arguments, and tool output
from unfinished main or background-agent turns. A background agent cannot be
recreated after process death, so its available partial output becomes a
labelled user notice in the restored main context. Cancelled deferred tools are
also materialized with their original agent, turn, and call IDs. The new session
writes `RecoveryApplied` records; use that new journal for a later resume.
Recovery is interactive-only and cannot be combined with `--no-session-log`.
Legacy schema-v1 `events.jsonl` journals remain valid resume inputs.

For exact UI diagnostics, `--session-replay` adds this opt-in artifact:

```text
${XDG_STATE_HOME:-~/.local/state}/axio/sessions/YYYY/MM/DD/<session-id>/replay.axrp
```

The file starts with the versioned `AXIOREPLAY` magic header. Each subsequent
frame has big-endian compressed and uncompressed lengths followed by one
zlib-compressed JSON object. A schema-v1 object carries a contiguous sequence,
a monotonic `offset_ns`, a kind, and a payload. Current kinds cover terminal
output operation batches at physical flush boundaries, parsed keypresses,
editor states, accepted input submissions, and non-streaming runtime events.
This representation records both what the frontend displayed and the granular
input needed for timing-sensitive regression fixtures. It is not an input to
`--resume`.

Schema v1 accepts only these payloads; unknown kinds, fields, operation names,
or value types degrade the replay instead of being stringified ambiguously:

| Kind | Payload |
|---|---|
| `session_start` | `application`, `version`, `cwd`, `mode=interactive` |
| `session_end` | `status`, optional `exception` |
| `terminal_geometry` | positive `rows`, positive `columns`, `source=initial\|resize` |
| `terminal_frame` | ordered non-empty `operations`; each has a supported `op` and optional `args`/`kwargs` |
| `terminal_fallback` | physical `content`, `stream=stdout\|stderr`, `destination=fallback\|late` |
| `key_press` | parsed `key` and raw `data` |
| `editor_state` | complete `text` and non-negative `cursor_position` |
| `input_submission` | `text`, target, disposition, optional input ID and arrival sequence |
| `runtime_event` | hub/run/agent/turn/context identity, execution mode, semantic kind, and payload |

The first frontend event is initial terminal geometry. Later geometry records
capture size changes before frames rendered for the new dimensions. A reader
rejects UI frames or resize records that precede that initial size, so replay
does not silently inherit the playback terminal's geometry.

Binary values nested in supplemental `runtime_event` payloads are represented
by SHA-256 and byte size rather than inline bytes. Their user-visible terminal
projection is already present in terminal frames; duplicating multi-megabyte
media in the replay queue would make ordinary image/audio context disable later
frame capture.

The semantic and replay writers subscribe to the same session but persist
independently. Replay failure therefore cannot disable semantic durability or
resume, and the semantic log is not reconstructed from replay during shutdown.

Exact replay is disabled by default and rejected in one-shot mode. It records
raw key data and editor contents without semantic-log redaction: filtering those
values would destroy exactness while still missing arbitrary pasted secrets.
There is no automatic retention or expiry. Use it only for bounded diagnostics
and delete it according to the local data-retention policy.

Session directories use mode `0700`; semantic, replay, and attachment files use
`0600`. Known secret-shaped fields and common token formats are redacted recursively
in the semantic journal,
but a secret embedded in arbitrary prose or tool output cannot always be
recognized. Treat every session artifact as sensitive local data.

## REPL commands

Command output is shown in the temporary bottom panel and disappears when the
next editor submission is accepted. Commands entered during an unsafe active
turn are queued in the UI plane and applied at the next turn boundary; they are
not converted into pending user messages.

| Command | Description |
|---|---|
| `/model` | Show current model and list available models |
| `/model <query>` | Switch to a model matching the query |
| `/effort [level]` | Show or set effort; `default` restores the provider/model default |
| `/temperature [val]` | Show or set sampling temperature |
| `/max-tokens [val]` | Show or set max output tokens |
| `/iterations [val]` | Show or set max agent iterations |
| `/debug [on\|off]` | Toggle request/response debug logging |
| `/agent-actions [on\|off]` | Show or toggle actions from non-active agents |
| `/agents` | List local background agents |
| `/agent-focus <id>` | Change the input target without changing execution mode |
| `/agent-interrupt [id]` | Interrupt a background agent's current turn; defaults to the focused agent |
| `/agent-stop [id]` | Stop a background agent; defaults to the focused agent |
| `/mcp` | Show MCP server states and tool counts |
| `/mcp reload` | Reread MCP configuration and reconnect the servers |
| `/skills` | List local and MCP skills |
| `/skills reload` | Rescan local skill directories |
| `/account [ID]` | List accounts, or switch to a saved account (account transports) |
| `/login` | Explain how to sign in (account transports) |
| `/logout` | Sign the active account out and clear history (account transports) |
| `/help` | List all tools and commands |
| `/quit`, `/exit`, `/q` | Exit the REPL |

`/effort` reports the requested level, the effective mechanism, and valid values. Native controls are shown as
`native-effort` or `native-budget`; transports without verified granular control use `prompt-fallback`. The fallback
adds one replaceable system-prompt overlay describing observable analysis and verification behavior. It does not add
a conversation message and does not claim control over provider reasoning tokens, latency, or cost. `/effort default`
removes the explicit native setting or prompt overlay and restores the provider/model default. For `native-effort`,
the requested level must exactly match a level advertised for the selected model; unsupported levels are rejected
instead of being mapped or routed through prompt fallback. A model switch reapplies the requested level, or resets it
to `default` with an explicit message when the new model does not support that exact level.

## Foreground delegation and agent actions

The `run_agent` tool runs a one-shot child in the foreground. The parent tool
call waits, while the child's reasoning, text, tool arguments, output, media,
and errors stream through the same immediate renderer path as the active parent.
The user's input target remains unchanged. When the child finishes, its full
answer is returned to the parent as a single tool result and is not printed a
second time.

When a sibling parent tool streams while `run_agent` owns the foreground, its
output is rendered immediately through an independent semantic live line. It
remains visible with `/agent-actions off` because it belongs to the active
parent turn, not a background agent.

Each live-streamed turn starts with a source header. The root answer in
single-prompt mode is the exception: it keeps its plain stdout projection
without a header. When an agent has a human name, headers, action frames,
summaries, errors, and incoming reports identify it as `name (agent_id)`;
otherwise they show the authoritative agent id.

`spawn_agent` creates a persistent background agent. Its prose, reasoning,
tools, and lifecycle stream by default. Each agent/turn/tool has an independent
replaceable live-line buffer above the editor, so an unfinished line from one
source neither blocks nor gets finalized by another source. A static importance
score orders active live lines, keeping focused output nearest the editor while
all streams remain visible. Completed lines enter primary-buffer scrollback
exactly once.

Shell output has one shared rail per physical line. stdout is dim gray and
stderr muted amber; a channel transition changes only text colour and never
adds a heading. Result badges show local execution start/end timestamps plus a
monotonic duration. `/agent-actions off` hides background live streams and uses
completion summaries instead. It removes unfinished background rows
immediately while leaving foreground rows intact. Switching it back on does not
replay old activity. When a toggle splits one response, normal outcome delivery
prints only ranges that never entered scrollback while its full text remains in
model context. Timing is measured around the actual dispatcher execution,
survives deferred delivery, and excludes model-stream and UI-consumer delays.
Display mode remains independent of input focus, scheduling, parent delivery,
context, and the JSONL session log.

For a single-prompt invocation, spawned background agents are joined before the
process exits. Their final reports use the normal incoming-outcome path exactly
once; the REPL does not temporarily focus an agent and replay its hidden prose.

### Chronological arrivals and deferred tools

User submissions, peer messages, background outcomes, interruption events, and
deferred-tool results share one monotonic session order. A non-empty Enter
reserves its position before the prompt accepts another event, so a peer message
that arrives immediately afterwards cannot overtake it. Ordered batches are
appended as distinct `Message` objects; they are not joined into one text block.

An arrival cannot be inserted into a provider response that is already
streaming, so the coordinator exposes it at the earliest safe model boundary.
If the active turn is blocked in a foreground tool dispatch, the REPL requests
preemption instead of waiting for the tool to finish. The interrupted tool-use
protocol is closed with a placeholder saying that the call continues, while the
session retains ownership of the actual task. Its eventual result is delivered
once as a labelled user message in session order; it is never emitted as a
second `ToolResult` for the closed call. On process shutdown, unfinished
deferred and detached calls are cancelled and deferred identities are preserved
for recovery. Cancellation uses bounded grace periods and repeats the request;
if a task still has not stopped, its owner retains it while sandbox and HTTP
resources are force-closed before one final bounded settlement attempt.

## Tools

| Tool | Description |
|---|---|
| `read_file` | Read file contents; images and videos are returned as vision blocks |
| `write_file` | Create or overwrite files with UTF-8 text |
| `patch_file` | Replace line ranges in UTF-8 text files (1-indexed, inclusive) |
| `list_files` | List directory contents |
| `search_files` | Text or regex search across files |
| `shell` | Run shell commands with streaming stdout/stderr |
| `generate_image` | Generate images via Gemini (Google transport only) |
| `generate_video` | Generate videos via Veo (Google transport only) |
| `list_peers` | List running local agents |
| `send_message` | Send a message to a local agent by global id |
| `run_agent` | Run one foreground child turn and return its answer |
| `spawn_agent` | Start a persistent background child agent |
| `monitor` | Wait inside a tool call for agents, tasks, paths, processes, or messages |
| `interrupt_agent` | Interrupt a background agent's current turn |
| `stop_agent` | Stop a background agent |

Every tool result is bounded before the model reads it. A result longer than
32 768 characters is cut to its first and last parts, and the whole text is
saved to a `.axio-tool-output-<tool>-*.log` file in the project directory; the
notice in the cut names the file, so the model can read the rest in parts.
`search_files` also shows a matching line longer than 400 characters as a
window around the match.

## MCP servers

The REPL connects to the enabled servers from its MCP configuration at startup,
without asking for confirmation, in both interactive and single-prompt mode.
Their tools reach the model as `<server>__<tool>` beside the local tools, and
background and foreground child agents inherit them. Connections close on exit.
MCP servers run on the host: `--sandbox docker` confines only the local file and
shell tools. `--tools` selects among the local tools and does not filter MCP tools.

```json
{
  "mcpServers": {
    "local-tools": {
      "type": "stdio",
      "command": "my-mcp-server",
      "args": ["--read-only"]
    },
    "company-tools": {
      "type": "http",
      "url": "https://tools.example.org/mcp"
    }
  }
}
```

`type` can be omitted: `command` selects stdio, and `url` selects HTTP.

Configuration layers, from lowest to highest priority:

1. `${XDG_CONFIG_HOME:-$HOME/.config}/axio/mcp.json`.
2. `<project-root>/.mcp.json`.
3. `<project-root>/.axio/mcp.local.json`.
4. Each `--mcp-config PATH`, in command-line order.

The project root is the nearest ancestor of the working directory with a `.git`
marker, stopping before the home directory, or the working directory itself.
Entries replace earlier entries with the same server name in full;
`{"enabled": false}` disables an inherited server. An invalid file stops startup
with its path and server named, and never falls back to an earlier entry.
`--isolated` skips the first three layers; explicit `--mcp-config` files still apply.

Stdio commands run without a shell. Relative command paths and `cwd` use the
configuration file's directory, which is also the default `cwd`; a command
without `/` uses `PATH`. Children inherit only `PATH`, `HOME`, `USER`, `LOGNAME`,
`LANG`, `LC_ALL`, `LC_CTYPE`, `TMPDIR`, `TMP`, and `TEMP`. `env` adds values;
`envFrom` and `headersFrom` map names to host environment variables, and a
missing variable is an error for that server. Keep credentials out of version control.

A single-prompt run prints a one-line `MCP:` summary to stderr when servers are
configured. An interactive session shows the server table in the startup panel
and records the connection state in the semantic journal. `/mcp` shows the table
again; `/mcp reload` rereads the configuration and reconnects. A reload with an
invalid file reports it and keeps the running servers. Like other configuration
commands, a reload entered during a turn waits for the next turn boundary.

Connected servers also publish their resource catalogs and, through the Skills
resource bridge, skill catalogs. The model reads them with
`<server>__list_resources`, `<server>__read_resource` and `<server>__read_skill`;
server instructions and skills appear in the agent's `load_instruction` catalog.

### Explain configuration and check MCP

```bash
axio-repl --why
# Equivalent long form:
axio-repl --config-explain
```

Both print the configuration layers, whole-entry overrides and effective
working directories, then connect to each enabled server and print its state
and tool count, as `/mcp` does. They run before transport selection, need no
LLM credentials and open no session journal. All connections close before the
command exits. Values in commands, arguments, environment entries, headers, and
URL paths and queries are redacted.

### Import MCP configuration

Import is explicit; the REPL does not read another client's files on its own.
Preview first, then write:

```bash
axio-repl mcp import --from cursor --scope project --target private
axio-repl mcp import --from cursor --scope project --target private --write
```

| Source | `--scope` | Location |
|---|---|---|
| Claude Code | `user` | `~/.claude.json`, top-level `mcpServers` |
| Claude Code | `local` | `~/.claude.json`, `projects[canonical project root].mcpServers` |
| Claude Code | `project` | `<project-root>/.mcp.json` |
| Cursor | `user` | `~/.cursor/mcp.json` |
| Cursor | `project` | `<project-root>/.cursor/mcp.json` |

`--target user` writes the global `mcp.json`, `project` writes `.mcp.json`, and
`private` writes `.axio/mcp.local.json` (add it to `.gitignore`); files use mode
`0600`. `--write` preserves the source file. A conflicting server name needs
`--replace`, which replaces the whole entry; `--server NAME` selects servers.
A stdio entry without `cwd` needs `--server-cwd PATH`. Exact Claude `${VAR}` and
Cursor `${env:VAR}` values in `env` or `headers` become `envFrom`/`headersFrom`
references; other templates, SSE, `envFile` and client-specific authentication
are rejected. Literal environment values, headers and URL queries require a
private or user destination. Import never connects to a server or starts a model.

## Third-party tools and providers

Installed packages extend the REPL through two entry point groups. An
`axio.tools` entry is a plain async tool handler; an `axio.tools.providers`
entry is a provider factory whose instance offers tools and instructions:

```toml
[project.entry-points."axio.tools"]
lookup = "my_package.tools:lookup"

[project.entry-points."axio.tools.providers"]
my-guides = "my_package.provider:Provider"
```

Providers start with `{"application": "repl", "local": LocalOptions(...)}` as
their configuration and close on exit. Their instructions join the
`load_instruction` catalog; a provider may also expose `bind(agent)`, which the
REPL calls for the main agent and every child agent. `/skills` lists provider
instructions, and `/skills reload` and `/mcp reload` call `refresh(config=...)`
on providers that implement it.

Plain tools join the local tools before `--tools` selects among them. The REPL
keeps building its own file, shell, agent and MCP tools, so entries from
`axio-tools-local`, `axio-tools-agents` and `axio-tools-mcp` are not loaded
again. A transport package's tools, such as `generate_image`,
`generate_video` and `google_search` from `axio-transport-google`, appear only
when the active transport comes from that package. A plugin that fails to
load or start, or a tool name that is already taken, is reported on stderr and
skipped; other plugins still load. Plugin tools run on the host even under
`--sandbox docker`.

## Sandbox

`--sandbox` decides where those tools act. The default is `auto`: a container is
used whenever `aiodocker` is installed and `/var/run/docker.sock` exists, so a
machine with Docker running gets a sandbox without asking for one. The startup
banner states which it is — `Tools: docker — …` or `Tools: host — …`.

In a container the project is bind-mounted at the same absolute path used on
the host, and that is the path the system prompt gives the model. The container
runs with the invoking numeric UID/GID and supplementary groups. Read-only host
`/etc/passwd` and `/etc/group` mounts provide file-based name resolution, while
an automatically removed temporary bind mount provides a writable isolated
`HOME`; the real host home is not exposed.

The default image is the locally built `axio-agent-sandbox:standard`, and
networking is off. Run `make sandbox-image` before its first use; the REPL does
not try to pull that local-only tag. Explicit alternative image names retain
pull-on-missing behavior. Fail-closed support for an internal Docker network,
policy proxy, registry caches, and read-only dataset snapshots is described in
{ref}`Docker Sandbox <docker-sandbox-from-axio-repl>`.

## AGENTS.md

The REPL finds the project root from `--project-root`, the nearest ancestor with
a `.git` file or directory (Git worktrees included), or the working directory.
Automatic discovery stops before the home directory and the filesystem root.
The instruction chain starts at `${XDG_CONFIG_HOME:-$HOME/.config}/axio/AGENTS.md`,
then `<root>/AGENTS.md` and each `AGENTS.md` down to the working directory:

```markdown
# My project

- Always run `make test` after editing Python files
- The main entry point is `src/app.py`
- Use the `dev` branch for all changes
```

Each block carries its source path and scope; deeper scopes override conflicting
broader rules. An agent profile's instructions stay in the system prompt ahead
of these blocks. Child agents receive the same chain.

```bash
# Explain another file's chain without a model, API key, or network connection.
axio-repl --instructions-explain services/api/main.py

# Add an independent workspace. This does not load its instructions at startup.
axio-repl --workspace-root /work/other-repo

# Load only explicitly selected session instructions.
axio-repl --isolated --instructions-file ./session-rules.md
```

`--project-root` must contain the working directory, and additional roots must
not overlap. Explicit instruction files can have any name, apply to the whole
session and keep their command-line order. Instructions have a total limit of
131072 UTF-8 bytes (`--instructions-max-bytes N`). An unreadable file, invalid
UTF-8, a missing explicit file or an overflow stops startup with exit status 2
before any transport is selected; nothing is silently truncated.

Known instruction files are reread before each model request. With host tools,
the REPL also checks the paths that `read_file`, `write_file`, `patch_file`,
`list_files`, `search_files` and `shell` declare before running a
tool batch: when a batch reaches a directory whose `AGENTS.md` the model has not
seen, the whole batch is deferred and the model gets the new instructions first.
Docker sandbox tools declare no paths, so in a sandbox only the startup chain and
refreshes of known files apply. This mechanism is guidance for the model and does
not restrict file access.

## Local skills

The REPL reads the [Agent Skills format](https://agentskills.io/specification):
a `SKILL.md` with YAML `name` and `description` fields, plus optional supporting
files. It searches `${XDG_CONFIG_HOME:-$HOME/.config}/axio/skills`,
`~/.agents/skills`, `~/.claude/skills`, `~/.codex/skills`, `~/.cursor/skills`
and `${XDG_CONFIG_HOME:-$HOME/.config}/opencode/skills`. `--skills-dir PATH`
adds directories (repeatable, relative to the working directory); `--isolated`
keeps only the explicit ones.

```bash
axio-repl --skills-list
axio-repl --isolated --skills-dir ./team-skills --skills-list
```

The model receives only the catalog, in the `load_instruction` list. Loading a
skill gives it the instructions and the `read_local_skill` tool for supporting
UTF-8 files; it does not add file or shell tools beyond those already enabled.
`read_local_skill` reads from the host even under `--sandbox docker`.
`--skills-list` runs without a model or MCP connection. `/skills` lists local and
MCP skills; `/skills reload` rescans the local directories and `/mcp reload`
refreshes MCP skills. Search is limited to depth six and 2000 visited
directories in total, starting with the automatic locations.

## Capability-aware system prompt

The system prompt adapts to the selected model's capabilities. Switching models
with `/model` recalculates capabilities and rewrites the prompt automatically:

- **Vision** - `read_file` on images (PNG, JPG, GIF, WebP) returns pixel data.
  Screenshot-based UI review loops are unlocked.
- **Reasoning** - Extended thinking (chain-of-thought) is available.
- **Image generation** - Inline image generation via `generate_image`.
- **Video** - `read_file` on video files returns vision blocks.

## Multiline input

Bracketed multi-line paste is preserved in one `prompt_toolkit` editor value.
Pressing Enter submits the complete value as one user message; the REPL does not
split or rejoin it through a separate continuation-line protocol. Displayed
continuation and wrapping are controlled by the terminal and `prompt_toolkit`.
There is no continuation prefix, so each explicit continuation starts at column
zero; any indentation shown is part of the editor content:

```
12:41 username> Refactor this function:
def old(x):
    return x + 1
```

## Interactive input and interruption

Only **Enter** submits editor text. While an agent turn is running, each Enter
durably records a separate pending user message before opening a fresh editor.
The pending queue is bounded. At its limit the prompt remains active for Escape
and Up, and another submitted value is restored to the editor with a warning
instead of being dropped.

Press **Up** to take every user message that has not yet been claimed by an
agent back out of the pending buffer. Their text is placed in the editor in
submission order, with one empty line between the original messages. Sending
that edited text with Enter creates one new pending message. If no pending input
exists, Up falls back to normal prompt history or movement within a multi-line
editor value.

Claimed prompt history is scoped to the resolved project root. It is stored in
`${XDG_STATE_HOME:-~/.local/state}/axio/history/` using a sanitized project name
and a digest of the canonical absolute root, so symlink aliases share history
while unrelated projects with the same basename do not. Files are not written
inside the project. The former global `~/.axio_repl_history` is neither read nor
migrated automatically and remains available for manual inspection.

Press **Escape** to interrupt the turn that was active when the keypress was
accepted. Escape never submits, clears, or changes the editor. It claims every
user message previously submitted with Enter and delivers each as a separate
conversation message to the currently focused agent. Peer messages, background
outcomes, tool events, and the interruption notice retain their chronological
order around the interrupt barrier.

If no user message is pending, Escape is an interrupt only. Partial output and
queued events are committed to context, the editor stays unchanged, and no
replacement model turn starts.

A lone Escape is distinguished from an escape-prefixed key sequence with a
200 ms timeout. Escape is bound eagerly so interruption remains responsive;
standard Alt-key word-motion bindings such as Alt+B and Alt+F are therefore not
available in this prompt.

On an empty editor, **Ctrl-D** immediately closes input, cancels the active
foreground turn, and starts shutdown. Already submitted input, ready claims,
peer arrivals, and queued commands are not started during shutdown; recoverable
input remains in the journal. Active tool results use an EOF-shutdown cause,
not an Escape interruption. With text in the editor, Ctrl-D keeps its normal
forward-delete behavior.

**Ctrl-C** starts graceful REPL shutdown and neither submits nor clears the
editor. Its current text is included in the shutdown snapshot and restored by
`--resume`. Use Escape to interrupt only the captured agent turn while keeping
the session running.
