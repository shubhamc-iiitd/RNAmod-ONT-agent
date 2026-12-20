"""Tests for the agent toolbox: sandboxing, parsing and command building."""
import os
import tempfile
import unittest
from types import SimpleNamespace

from rnamod_agent.tools import Toolbox


def make_pipeline(root):
    os.makedirs(os.path.join(root, "assets"))
    os.makedirs(os.path.join(root, "results", "modkit"))
    with open(os.path.join(root, "main.nf"), "w") as handle:
        handle.write("// pipeline\n")
    with open(os.path.join(root, "nextflow.config"), "w") as handle:
        handle.write("// config\n")
    with open(os.path.join(root, "assets", "samplesheet.csv"), "w") as handle:
        handle.write("sample,data,aligned\ncontrol,reads/control.bam,false\n")
    with open(os.path.join(root, "results", "modkit", "control.bedmethyl"), "w") as handle:
        handle.write("#chrom\tstart\tend\n")
        handle.write(
            "tx1\t10\t11\ta\t1\t+\t10\t11\t255,0,0\t10\t50.00\t5\t5\t0\t0\t0\t0\t0\n"
        )


class ToolboxTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = os.path.realpath(self.tempdir.name)
        make_pipeline(self.root)
        self.toolbox = Toolbox(self.root)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_check_environment_reports_pipeline_files(self):
        output = self.toolbox.call("check_environment", {})
        self.assertIn("main.nf: present", output)
        self.assertIn("nextflow.config: present", output)

    def test_list_samples(self):
        output = self.toolbox.call("list_samples", {})
        self.assertIn("control", output)
        self.assertIn("sample\tdata\taligned", output)

    def test_list_outputs(self):
        output = self.toolbox.call("list_outputs", {})
        self.assertIn("results/modkit/control.bedmethyl", output)

    def test_read_file_blocks_path_traversal(self):
        output = self.toolbox.call("read_file", {"path": "../../etc/passwd"})
        self.assertTrue(output.startswith("Error:"), output)
        self.assertIn("outside the pipeline directory", output)

    def test_read_file_refuses_binary(self):
        path = os.path.join(self.root, "reads.bam")
        with open(path, "wb") as handle:
            handle.write(b"\x01\x02")
        output = self.toolbox.call("read_file", {"path": "reads.bam"})
        self.assertTrue(output.startswith("Error:"), output)
        self.assertIn("binary", output)

    def test_summarize_bedmethyl(self):
        output = self.toolbox.call(
            "summarize_bedmethyl",
            {"path": "results/modkit/control.bedmethyl"},
        )
        self.assertIn("mod a: 1 positions, 5 calls", output)
        self.assertIn("tx1:10", output)

    def test_unknown_tool(self):
        self.assertIn("unknown tool", self.toolbox.call("does_not_exist", {}))

    def test_bad_arguments_are_reported(self):
        output = self.toolbox.call("read_file", {"nope": 1})
        self.assertTrue(output.startswith("Error:"), output)

    def test_run_pipeline_builds_expected_command(self):
        calls = []

        def fake_runner(command, cwd, timeout):
            calls.append((command, cwd, timeout))
            return SimpleNamespace(returncode=0, stdout="pipeline ok", stderr="")

        toolbox = Toolbox(self.root, runner=fake_runner)
        output = toolbox.call(
            "run_pipeline",
            {
                "profile": "test",
                "stub_run": True,
                "resume": True,
                "outdir": "results_check",
                "extra_params": "--top_n 5",
                "timeout": 60,
            },
        )
        self.assertIn("succeeded", output)
        self.assertEqual(
            calls[0][0],
            [
                "nextflow", "run", "main.nf",
                "-profile", "test",
                "-stub-run",
                "-resume",
                "--outdir", "results_check",
                "--top_n", "5",
            ],
        )
        self.assertEqual(calls[0][1], self.root)
        self.assertEqual(calls[0][2], 60)

    def test_run_pipeline_reports_failure(self):
        def failing_runner(command, cwd, timeout):
            return SimpleNamespace(returncode=1, stdout="", stderr="boom")

        toolbox = Toolbox(self.root, runner=failing_runner)
        output = toolbox.call("run_pipeline", {})
        self.assertIn("FAILED (exit 1)", output)
        self.assertIn("boom", output)


if __name__ == "__main__":
    unittest.main()
