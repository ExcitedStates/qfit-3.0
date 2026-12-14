import subprocess
import os.path as op

from qfit.utils.mock_utils import BaseTestRunner
from qfit.structure import Structure


class TestRedistributeCullLowOccupancies(BaseTestRunner):
    """The last line printed by redistribute_cull_low_occupancies is the number
    of residues that lost a conformer. qfit_final_refine_xray.sh reads it and
    keeps refining while it is above 1, so it must not count every residue."""

    DATA = op.join(op.dirname(__file__), "data")

    def _count(self, pdb):
        out = subprocess.check_output(
            ["redistribute_cull_low_occupancies", "-occ", "0.09", pdb], text=True
        )
        return int(out.strip().splitlines()[-1])

    def _with_occupancies(self, occ_by_altloc, out_name):
        # AWA_3conf.pdb: ALA 1 and ALA 3 single, TRP 2 with altlocs A/B/C
        s = Structure.fromfile(op.join(self.DATA, "AWA_3conf.pdb"))
        q = s.q
        for altloc, occ in occ_by_altloc.items():
            q[s.altloc == altloc] = occ
        s.q = q
        s.tofile(out_name)
        return out_name

    def test_no_conformer_below_cutoff(self):
        pdb = self._with_occupancies({"A": 0.40, "B": 0.30, "C": 0.30}, "keep_all.pdb")
        assert self._count(pdb) == 0
        s = Structure.fromfile("keep_all_norm.pdb")
        assert sorted(set(s.extract("resi", 2).altloc)) == ["A", "B", "C"]

    def test_one_conformer_below_cutoff(self):
        pdb = self._with_occupancies({"A": 0.55, "B": 0.40, "C": 0.05}, "cull_one.pdb")
        assert self._count(pdb) == 1
        s = Structure.fromfile("cull_one_norm.pdb")
        trp = s.extract("resi", 2)
        assert sorted(set(trp.altloc)) == ["A", "B"]
        # occupancy of the culled conformer is redistributed: the rest sum to 1
        occ = {a: trp.extract("altloc", a).q[0] for a in ("A", "B")}
        assert abs(sum(occ.values()) - 1.0) < 0.011

    def test_count_is_per_residue_not_per_structure(self):
        # Two residues with a conformer below the cutoff -> 2, never the
        # total number of residues in the structure.
        self._with_occupancies({"A": 0.55, "B": 0.40, "C": 0.05}, "one_chain.pdb")
        with open("one_chain.pdb") as f:
            atoms = [l for l in f if l.startswith("ATOM")]
        # second chain B: a copy of chain A, so 6 residues, 2 with a low conformer
        chain_b = [l[:21] + "B" + l[22:] for l in atoms]
        with open("two_chains.pdb", "w") as f:
            f.writelines(atoms + chain_b + ["END\n"])
        assert len(Structure.fromfile("two_chains.pdb").extract("name", "CA").name) > 4
        assert self._count("two_chains.pdb") == 2
