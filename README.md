# RNAmod-ONT-agent

A small AI agent that drives the [RNAmod-ONT](https://github.com/shubhamc-iiitd/RNAmod_ONT_pipeline)
pipeline: you ask in plain language, the agent inspects the repository, runs
Nextflow, reads the outputs and explains them.

It is plain Python (standard library only) and talks to any OpenAI-compatible
chat API with tool calling - OpenAI, a gateway, vLLM, Ollama, and so on.

```
you ──> agent loop ──> tool call ──> pipeline directory
         ^    │                       (nextflow run, read files, summarize)
         └────┘ tool result
```

## What it can do

- check the environment (Nextflow, Dorado, modkit, samtools on `PATH`)
- read the samplesheet and list earlier outputs
- run `nextflow run main.nf` with a profile, stub mode, `-resume`, extra
  parameters and a timeout
- read text files and summarize bedMethyl modification calls
- explain results and suggest the next step

It **cannot** run arbitrary shell commands: the only command it can execute is
`nextflow run main.nf ...`, and file access is restricted to the pipeline
directory.

## Requirements

- Python >= 3.10 (no packages to install)
- A checkout of RNAmod-ONT and its environment (Nextflow, modkit, samtools,
  Dorado for real basecalling)
- An OpenAI-compatible chat API with tool calling

## Quick start

```bash
git clone https://github.com/shubhamc-iiitd/RNAmod-ONT-agent
git clone https://github.com/shubhamc-iiitd/RNAmod_ONT_pipeline

export OPENAI_API_KEY=sk-...
python -m rnamod_agent --pipeline-dir ../RNAmod_ONT_pipeline \
    "run the toy test with a stub first, then for real, and summarize the m6A sites"
```

Or start an interactive session:

```bash
python -m rnamod_agent --pipeline-dir ../RNAmod_ONT_pipeline
> which tools are available?
> run the toy test and tell me which positions are significant
```

### Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `OPENAI_API_KEY` | API key | required for `api.openai.com` |
| `OPENAI_BASE_URL` | Chat-completions endpoint | `https://api.openai.com/v1` |
| `RNAMOD_AGENT_MODEL` | Model name | `gpt-4o-mini` |
| `RNAMOD_PIPELINE_DIR` | Pipeline checkout | `../RNAmod_ONT_pipeline` |

For a local endpoint (e.g. Ollama or vLLM) set `OPENAI_BASE_URL` and
`RNAMOD_AGENT_MODEL`; the API key can be any placeholder string.

## Tools

| Tool | Purpose |
|---|---|
| `check_environment` | Pipeline files present + tools on `PATH` |
| `list_samples` | Print the samplesheet |
| `list_outputs` | Files produced by earlier runs |
| `read_file` | Read a text file (sandboxed, binary files refused) |
| `summarize_bedmethyl` | Per-modification counts and top modified positions |
| `run_pipeline` | Run Nextflow (profile / stub / resume / timeout) |

## Project layout

```
rnamod_agent/
├── __main__.py   CLI entry point and interactive prompt
├── loop.py       the agent loop: model -> tool call -> tool result -> model
├── llm.py        OpenAI-compatible client built on urllib
└── tools.py      tool registry and sandboxed implementations
tests/
├── test_loop.py  scripted fake model, no API needed
└── test_tools.py sandboxing, parsing, command building
```

## Testing

```bash
python -m unittest discover -s tests -v
```

No API key is needed: the loop tests use a scripted fake model. CI runs the
suite on every push.

## Limitations

- The model decides when to call tools; a weak model may need more
  `--max-steps`.
- Commands are capped at one hour; for long real runs use a short timeout
  first and then `resume=true`.
- No streaming - the answer arrives when the loop finishes.
- The agent only reads and runs; it never edits the pipeline.

## License

GPL-3.0 - see [LICENSE](LICENSE).
