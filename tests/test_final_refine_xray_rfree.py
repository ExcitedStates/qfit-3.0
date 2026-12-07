"""R-free flag handling in scripts/post/qfit_final_refine_xray.sh.

The first phenix.refine call of the final refinement must reuse the free set
already in the input .mtz (so the final Rfree is comparable with earlier
refinements) and generate a new set only when the .mtz has no flag column.

Phenix is not needed: every tool the script calls before its first
phenix.refine is replaced by a stub. The phenix.refine stub records its
arguments and stops the script.
"""
import os
import os.path as op
import stat
import subprocess

from qfit.utils.mock_utils import BaseTestRunner

SCRIPT = op.join(op.dirname(__file__), "..", "scripts", "post", "qfit_final_refine_xray.sh")

STUBS = {
    # prints the column list written to mtz_columns.txt by the test
    "phenix.mtz.dump": 'echo "Resolution range: 40.0 1.40"; cat "$(dirname "$0")/mtz_columns.txt"',
    "remove_duplicates": 'cp "$1" "$1.fixed"; cp "$1" "${1::-4}_cleaned.pdb"',
    # like the real tools, output names drop the last 4 characters of the input
    "redistribute_cull_low_occupancies": 'cp "$3" "${3::-4}_norm.pdb"; echo 0',
    "phenix.pdbtools": 'f="${@: -1}"; cp "$f" "${f::-4}_modified.pdb"',
    "create_restraints_file.py": "exit 0",
    "phenix.ready_set": "exit 0",
    "phenix.elbow": "exit 0",
    "phenix.refine": 'printf "%s\\n" "$@" > "$(dirname "$0")/refine_args.txt"; kill -TERM $PPID',
}

AMPLITUDES = [
    "   FOBS       40000  100.00%   1.0  900.0   F: amplitude",
    "   SIGFOBS    40000  100.00%   0.1   30.0   Q: standard deviation",
]


class TestFinalRefineRfreeFlags(BaseTestRunner):
    def _first_refine_args(self, flag_columns):
        bindir = op.abspath("stub_bin")
        os.makedirs(bindir, exist_ok=True)
        for name, body in STUBS.items():
            path = op.join(bindir, name)
            with open(path, "w") as f:
                f.write("#!/bin/bash\n" + body + "\n")
            os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        with open(op.join(bindir, "mtz_columns.txt"), "w") as f:
            f.write("\n".join(AMPLITUDES + [
                f"   {c:<14} 40000  100.00%   0.0    1.0   I: integer" for c in flag_columns
            ]) + "\n")
        for name in ("model.mtz", "multiconformer_model2.pdb"):
            open(name, "w").close()
        env = dict(os.environ, PATH=bindir + os.pathsep + os.environ["PATH"], PHENIX="/stub")
        result = subprocess.run(["bash", SCRIPT, "model.mtz", "multiconformer_model2.pdb"],
                                env=env, capture_output=True, text=True, timeout=120)
        args_file = op.join(bindir, "refine_args.txt")
        assert op.exists(args_file), result.stdout + result.stderr
        with open(args_file) as f:
            return f.read().splitlines(), result

    def test_reuses_existing_flags(self):
        for column in ("R-free-flags", "FREE", "FreeR_flag"):
            args, _ = self._first_refine_args([column])
            assert "xray_data.r_free_flags.generate=False" in args
            assert f"data_manager.miller_array.labels.name={column}" in args
            assert "xray_data.r_free_flags.generate=True" not in args

    def test_exact_label_match(self):
        # R-free-flags-1 (0..19 test-set index) must not be taken for R-free-flags,
        # and R-free-flags must still be found next to it.
        args, _ = self._first_refine_args(["R-free-flags-1", "R-free-flags"])
        assert "data_manager.miller_array.labels.name=R-free-flags" in args
        assert "data_manager.miller_array.labels.name=R-free-flags-1" not in args
        assert "xray_data.r_free_flags.generate=False" in args

    def test_generates_flags_only_without_flag_column(self):
        args, result = self._first_refine_args([])
        assert "xray_data.r_free_flags.generate=True" in args
        assert not any(a.startswith("data_manager.miller_array.labels.name=R") for a in args)
        assert "Generating a NEW set of R-free flags" in result.stderr
