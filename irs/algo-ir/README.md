# AlgoIR

Algorithms are written once, as LaTeX pseudocode that people review. The same file is a Lean
program with a precise meaning, and optimized implementations replace whole functions of it only
with a proof.

```text
tex/KeySwitch.tex ──(algoir gen)──> AlgoIR/Algorithms/KeySwitch.lean
        ▲                                        │ meaning (AlgoIR/Semantics.lean)
        └── proved equal to program.print        ▼
                                 AlgoIR/Proofs/KeySwitch.lean     formulas over ℤ
                                                 ▼
                                 AlgoIR/Kernels/KeySwitch.lean    32-bit words, one function
                                                 ┆ compared by a GPU test, not proved
                                                 ▼
                                 mxx_tfhe_key_switch (PTX)
```

## What to review

1. The algorithm: `tex/*.tex`, or the PDF from `cd tex && pdflatex main.tex`.
2. The vocabulary, once: each constructor in [`Syntax.lean`](AlgoIR/Syntax.lean) states its LaTeX
   form, [`Print.lean`](AlgoIR/Print.lean) produces it, and
   [`Semantics.lean`](AlgoIR/Semantics.lean) gives its meaning.

Each function is one `algorithm` environment, `\Fn{F}_{parameters}(inputs)`. Parameters and inputs
differ only in where they are written. `Print.lean` lists the few customary short forms, such as
`x_{i, j}`, `-a` and `\forall`.

The parser, the generator and the kernels need no review for correctness. The theorem `latex` in
each generated module fails if the program and the file differ, and a `Kernel` contains its proof.

The vocabulary has no NTT, RNS or decomposition operation. An RNS value is a family of ring
elements with different moduli, as in `ModUp`. Where a representation changes the result, the
algorithm spells it out. Where it does not, it belongs to the implementation.

## Adding an algorithm

```sh
lake build algoir
lake exe algoir gen NAME      # checks tex/NAME.tex, normalizes its layout, writes the Lean program
lake exe algoir eval NAME FUNCTION < args.json
```

`gen` drops LaTeX comments. `\Note{...}` writes an explanation between the steps, and `tex/main.tex`
holds the text around the algorithms.

## Replacing a function

`Kernel p` names a function, says which arguments it accepts, and proves that it has the output
distribution of that function. `Program.link_equiv` proves that running a program with any list of
kernels keeps the distribution of every function, aborts included. A kernel covers everything its
function calls.

## Not done yet

- The PTX bytes are not proved equal to `Words.keySwitch`. There is no x86-64 implementation.
- The BGV and TFHE submissions do not use these programs, and the IR has no compiler to
  Turing machines.
- The static checks have no soundness theorem. Execution repeats them and aborts.
- There is no separate type for elements in NTT form.

## Tests

```sh
lake build
python3 -m unittest discover -s tests -p 'test_algoir.py'
python3 -m unittest discover -s tests -p 'test_gpu_*.py'   # needs an NVIDIA GPU
```
