"""Tools the agent can call.

Every tool works inside a single pipeline directory and returns plain text
that is fed back to the language model. No arbitrary shell access is exposed:
the only command the agent can run is `nextflow run main.nf ...`.
"""
from __future__ import annotations

import csv
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass


class ToolError(Exception):
    """Raised when a tool cannot do what was asked."""


BINARY_EXTENSIONS = {
    ".bam", ".bai", ".cram", ".crai", ".pod5", ".h5", ".gz", ".zip",
    ".png", ".jpg", ".jpeg", ".gif", ".pdf",
}


def function_schema(name, description, properties, required=()):
    """Build one OpenAI-style tool definition."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
            },
        },
    }


@dataclass
class Tool:
    spec: dict
    run: object  # callable


class Toolbox:
    """Registry of tools bound to one pipeline checkout."""

    def __init__(self, pipeline_dir, runner=None):
        self.pipeline_dir = os.path.realpath(os.path.expanduser(pipeline_dir))
        if not os.path.isdir(self.pipeline_dir):
            raise ToolError(f"Pipeline directory not found: {self.pipeline_dir}")
        self._runner = runner or self._run_command
        self._check_tools = runner is None
        self._tools = self._build_tools()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def specs(self):
        """Tool definitions in the format the chat API expects."""
        return [tool.spec for tool in self._tools.values()]

    def call(self, name, arguments):
        """Execute a tool by name and always return text (errors included)."""
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool '{name}'"
        try:
            return tool.run(**arguments)
        except ToolError as exc:
            return f"Error: {exc}"
        except TypeError as exc:
            return f"Error: bad arguments for '{name}': {exc}"
        except subprocess.TimeoutExpired:
            return "Error: the command timed out"
        except OSError as exc:
            return f"Error: {exc}"

    # ------------------------------------------------------------------
    # Registry
    # ------------------------------------------------------------------
    def _build_tools(self):
        return {
            "check_environment": Tool(
                function_schema(
                    "check_environment",
                    "Check that the pipeline directory looks right and which "
                    "tools (Nextflow, Dorado, modkit, samtools, minimap2) are "
                    "available on PATH.",
                    {},
                ),
                self.check_environment,
            ),
            "list_samples": Tool(
                function_schema(
                    "list_samples",
                    "Show the samplesheet the pipeline will read, one row per sample.",
                    {
                        "samplesheet": {
                            "type": "string",
                            "description": "Samplesheet path relative to the pipeline "
                            "directory (default: assets/samplesheet.csv).",
                        }
                    },
                ),
                self.list_samples,
            ),
            "list_outputs": Tool(
                function_schema(
                    "list_outputs",
                    "List files produced by earlier runs, with sizes.",
                    {
                        "subdir": {
                            "type": "string",
                            "description": "Directory to list (default: results).",
                        }
                    },
                ),
                self.list_outputs,
            ),
            "read_file": Tool(
                function_schema(
                    "read_file",
                    "Read a text file from the pipeline directory (references, "
                    "logs, TSV/bedMethyl output, reports).",
                    {
                        "path": {
                            "type": "string",
                            "description": "File path relative to the pipeline directory.",
                        },
                        "max_lines": {
                            "type": "integer",
                            "description": "Maximum lines to return (default 400).",
                        },
                    },
                    required=["path"],
                ),
                self.read_file,
            ),
            "summarize_bedmethyl": Tool(
                function_schema(
                    "summarize_bedmethyl",
                    "Summarize a modkit bedMethyl file: calls per modification type "
                    "and the most modified positions.",
                    {
                        "path": {
                            "type": "string",
                            "description": "bedMethyl path relative to the pipeline directory.",
                        },
                        "min_coverage": {
                            "type": "integer",
                            "description": "Coverage needed for a position to be listed (default 5).",
                        },
                        "top": {
                            "type": "integer",
                            "description": "How many top positions to show (default 10).",
                        },
                    },
                    required=["path"],
                ),
                self.summarize_bedmethyl,
            ),
            "run_pipeline": Tool(
                function_schema(
                    "run_pipeline",
                    "Run `nextflow run main.nf` in the pipeline directory and return "
                    "the tail of the log. Long runs: use a short timeout first, then "
                    "call again with resume=true.",
                    {
                        "profile": {
                            "type": "string",
                            "description": "Nextflow profile, e.g. 'test' for the toy "
                            "dataset, 'conda' when the tools live in a conda env. "
                            "Omit for none.",
                        },
                        "stub_run": {
                            "type": "boolean",
                            "description": "Only validate the wiring (-stub-run): fast, "
                            "produces empty placeholder files.",
                        },
                        "resume": {
                            "type": "boolean",
                            "description": "Reuse cached tasks from the previous run (-resume).",
                        },
                        "outdir": {
                            "type": "string",
                            "description": "Output directory (--outdir).",
                        },
                        "extra_params": {
                            "type": "string",
                            "description": "Extra Nextflow arguments, e.g. '--fdr 0.01 --top_n 5'.",
                        },
                        "timeout": {
                            "type": "integer",
                            "description": "Seconds before the command is stopped (default 300, max 3600).",
                        },
                    },
                ),
                self.run_pipeline,
            ),
        }

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------
    def _resolve(self, path):
        """Resolve a path and refuse anything outside the pipeline directory."""
        candidate = path if os.path.isabs(path) else os.path.join(self.pipeline_dir, path)
        candidate = os.path.realpath(candidate)
        if os.path.commonpath([candidate, self.pipeline_dir]) != self.pipeline_dir:
            raise ToolError(
                f"Path '{path}' is outside the pipeline directory ({self.pipeline_dir})"
            )
        return candidate

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def check_environment(self):
        lines = [f"pipeline_dir: {self.pipeline_dir}"]
        for name in ("nextflow", "dorado", "modkit", "samtools", "minimap2"):
            lines.append(f"{name}: {shutil.which(name) or 'not found on PATH'}")
        lines.append(f"python: {sys.version.split()[0]}")
        for required in ("main.nf", "nextflow.config"):
            state = "present" if os.path.exists(
                os.path.join(self.pipeline_dir, required)
            ) else "MISSING"
            lines.append(f"{required}: {state}")
        return "\n".join(lines)

    def list_samples(self, samplesheet="assets/samplesheet.csv"):
        path = self._resolve(samplesheet)
        if not os.path.isfile(path):
            raise ToolError(f"Samplesheet not found: {samplesheet}")
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            return "Samplesheet is empty"
        columns = list(rows[0].keys())
        lines = ["\t".join(columns)]
        for row in rows:
            lines.append("\t".join((row.get(column) or "") for column in columns))
        return "\n".join(lines)

    def list_outputs(self, subdir="results"):
        root = self._resolve(subdir)
        if not os.path.isdir(root):
            return f"No directory '{subdir}' yet - nothing has been produced"
        entries = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for filename in sorted(filenames):
                full = os.path.join(dirpath, filename)
                relative = os.path.relpath(full, self.pipeline_dir)
                entries.append(f"{relative}\t{os.path.getsize(full)} bytes")
                if len(entries) >= 500:
                    entries.append("... (truncated)")
                    return "\n".join(entries)
        return "\n".join(entries) if entries else f"'{subdir}' is empty"

    def read_file(self, path, max_lines=400):
        resolved = self._resolve(path)
        if not os.path.isfile(resolved):
            raise ToolError(f"Not a file: {path}")
        if os.path.splitext(resolved)[1].lower() in BINARY_EXTENSIONS:
            raise ToolError(f"Refusing to read binary file: {path}")
        lines = []
        with open(resolved, errors="replace") as handle:
            for index, line in enumerate(handle):
                if index >= max_lines:
                    lines.append(f"... (truncated after {max_lines} lines)")
                    break
                lines.append(line.rstrip("\n"))
        return "\n".join(lines)

    def summarize_bedmethyl(self, path, min_coverage=5, top=10):
        resolved = self._resolve(path)
        if not os.path.isfile(resolved):
            raise ToolError(f"File not found: {path}")

        per_mod = {}
        top_sites = []
        with open(resolved, errors="replace") as handle:
            for line in handle:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 12:
                    continue
                try:
                    coverage = int(fields[9])
                    fraction = float(fields[10]) / 100.0
                    n_mod = int(fields[11])
                except ValueError:
                    continue
                stats = per_mod.setdefault(
                    fields[3], {"sites": 0, "coverage": 0, "calls": 0}
                )
                stats["sites"] += 1
                stats["coverage"] += coverage
                stats["calls"] += n_mod
                if coverage >= min_coverage and n_mod:
                    top_sites.append(
                        (fraction, coverage, n_mod, fields[0], int(fields[1]), fields[3])
                    )

        lines = [f"bedMethyl summary for {path}"]
        for mod, stats in sorted(per_mod.items()):
            overall = stats["calls"] / stats["coverage"] if stats["coverage"] else 0.0
            lines.append(
                f"mod {mod}: {stats['sites']} positions, {stats['calls']} calls, "
                f"overall fraction {overall:.4f}"
            )
        top_sites.sort(reverse=True)
        lines.append(f"top {top} positions by fraction (coverage >= {min_coverage}):")
        for fraction, coverage, n_mod, chrom, position, mod in top_sites[:top]:
            lines.append(
                f"{chrom}:{position} {mod} fraction={fraction:.3f} ({n_mod}/{coverage})"
            )
        return "\n".join(lines)

    def run_pipeline(
        self,
        profile="",
        stub_run=False,
        resume=False,
        outdir="",
        extra_params="",
        timeout=300,
    ):
        if self._check_tools and not shutil.which("nextflow"):
            raise ToolError(
                "nextflow is not on PATH - activate the pipeline environment first"
            )
        if not os.path.exists(os.path.join(self.pipeline_dir, "main.nf")):
            raise ToolError(f"main.nf not found in {self.pipeline_dir}")

        timeout = max(10, min(int(timeout), 3600))
        command = ["nextflow", "run", "main.nf"]
        if profile:
            command += ["-profile", profile]
        if stub_run:
            command.append("-stub-run")
        if resume:
            command.append("-resume")
        if outdir:
            command += ["--outdir", outdir]
        if extra_params:
            command += shlex.split(extra_params)

        result = self._runner(command, self.pipeline_dir, timeout)
        stdout_tail = "\n".join((result.stdout or "").strip().splitlines()[-60:])
        stderr_tail = "\n".join((result.stderr or "").strip().splitlines()[-20:])
        status = "succeeded" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        return (
            f"nextflow run {status}: {' '.join(command)}\n"
            f"--- output tail ---\n{stdout_tail}\n"
            f"--- error tail ---\n{stderr_tail}"
        )

    @staticmethod
    def _run_command(command, cwd, timeout):
        return subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
