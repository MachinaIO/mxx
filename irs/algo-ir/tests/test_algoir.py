"""CPU checks of the algorithm IR tool. Run `lake build` first."""

import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / ".lake/build/bin/algoir"


SYNTAX = r"""
\begin{algorithm}[H]
\caption{$\Fn{F}(x, y, z)$}
\begin{algorithmic}[1]
\Input $x, y \in \Z$, $z \in \N^{2 \times (x + 1)}$
\Output $(\Z \times \Z)^{x + 1} \times (\N \times \Z)$
\Note{All forms, with $x$ and commas, but no braces.}
\State $a \gets -x y + 2 x \cdot 3 - (x - y) (-y)$
\State $a \gets (x = y) + (x \ne y) + (x \le y) + (x < y)$
\State $a \gets \sum_{i < 2} \sum_{j < x + 1} (z_{i, j} \bmod 5) y^{j + 1}$
\State $a \gets \lfloor x y / 3^{2} \rfloor + \Unif(4) + ((i)_{i < 3})_{2}$
\State $u \gets (i)_{i < 4}$
\For{$i < 4$}
  \If{$\forall j < i : u_{j} = j$}
    \State $u_{i} \gets -u_{i}$
  \Else
    \State \Abort
  \EndIf
\EndFor
\State $p \gets \Poly_{97}(u) \Poly_{97}(u)$
\State $w \gets (a, \Coeffs(p)_{0})$
\State \Return $((w)_{i < x + 1}, (\Fst(w), \Snd(w)))$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}[H]
\caption{$\Fn{G}_{\ell, q}()$}
\begin{algorithmic}[1]
\Input $\ell \in \N$, $q \in \N^{\ell}$
\Output $\prod_{i < \ell} (\prod_{j < 2} R_{4, q_{i}})$
\State \Return $(\Poly_{q_{i}}((1)_{t < 4}))_{i < \ell, j < 2}$
\end{algorithmic}
\end{algorithm}
"""


def evaluate(program: str, function: str, args: list):
    """The IR meaning of one call, or None when it aborts."""
    run = subprocess.run([TOOL, "eval", program, function], cwd=ROOT, input=json.dumps(args),
                         capture_output=True, text=True)
    if run.returncode == 1 and run.stderr.strip() == "aborted":
        return None
    run.check_returncode()
    return json.loads(run.stdout)


class AlgoIR(unittest.TestCase):
    def generate(self, name: str, tex: str) -> tuple[subprocess.CompletedProcess, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "tex").mkdir()
        (tmp / f"tex/{name}.tex").write_text(tex)
        run = subprocess.run([TOOL, "gen", name], cwd=tmp, capture_output=True, text=True)
        return run, tmp

    def test_checked_in_files_are_generated(self):
        for tex in (ROOT / "tex").glob("*.tex"):
            if tex.stem == "main":
                continue
            run, tmp = self.generate(tex.stem, tex.read_text())
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual((tmp / f"tex/{tex.name}").read_text(), tex.read_text())
            lean = f"AlgoIR/Algorithms/{tex.stem}.lean"
            self.assertEqual((tmp / lean).read_text(), (ROOT / lean).read_text())

    def test_changed_latex_breaks_the_proof(self):
        source = ROOT / "tex/KeySwitch.tex"
        lean = (ROOT / "AlgoIR/Algorithms/KeySwitch.lean").read_text()
        for tex, accepted in [(source.read_text(), True),
                              (source.read_text().replace("D / 2", "D / 3"), False)]:
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "K.tex").write_text(tex)
                file = Path(tmp) / "K.lean"
                file.write_text(lean.replace("../../tex/KeySwitch.tex", "K.tex"))
                run = subprocess.run(["lake", "env", "lean", file], cwd=ROOT, capture_output=True)
                self.assertEqual(run.returncode == 0, accepted)

    def test_every_construct_is_read_back(self):
        source = SYNTAX.strip() + "\n"
        run, tmp = self.generate("Syntax", source)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual((tmp / "tex/Syntax.tex").read_text(), source)

    def test_static_errors_are_rejected(self):
        source = (ROOT / "tex/KeySwitch.tex").read_text()
        for old, new, message in [
            ("c_{N} - t", "c_{N} - z", "unknown variable z"),
            (r"\gets (\Fn{Decompose}", r"\gets (\Fn{Digits}", "unknown function Digits"),
            ("c_{N} - t", "c - t", "is not an integer"),
            ("d_{i, k} b_{i, k}", r"d_{i, k} \cdot", "expected a variable"),
            ("(c, A, b)$", "(c, b, A)$", "the caption lists"),
        ]:
            self.assertIn(old, source)
            run, _ = self.generate("KeySwitch", source.replace(old, new))
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(message, run.stderr)

    def test_mod_up_recomposes(self):
        """The digits times the CRT factors give back every input residue."""
        primes = [97, 193, 257, 353, 449]
        for _ in range(int(os.environ.get("ALGOIR_CASES", "10"))):
            L, N = random.randint(1, 3), random.choice([1, 2, 4, 8])
            q = random.sample(primes, random.randint(L, len(primes)))
            hat = [0] * L
            for j in range(L):
                hat[j] = 1
                for i in range(L):
                    hat[j] *= q[i] if i != j else 1
            x = [[random.randrange(q[j]) for _ in range(N)] for j in range(L)]
            inv = [pow(hat[j], -1, q[j]) for j in range(L)]
            args = [N, L, len(q), q, inv, [{"ring": [q[j], x[j]]} for j in range(L)]]
            digits = evaluate("ModUp", "ModUp", args)
            for i, m in enumerate(q):
                for j in range(L):
                    self.assertEqual(digits[j][i]["ring"][0], m)
                if i < L:
                    got = [sum(digits[j][i]["ring"][1][t] * hat[j] for j in range(L)) % m
                           for t in range(N)]
                    self.assertEqual(got, x[i])
            args[4] = [(inv[0] + 1) % q[0]] + inv[1:]
            self.assertIsNone(evaluate("ModUp", "ModUp", args), "a wrong inverse must abort")


if __name__ == "__main__":
    unittest.main()
