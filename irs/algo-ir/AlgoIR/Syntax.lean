/-!
# Syntax of the algorithm IR

The whole vocabulary of the IR. Every constructor has exactly one meaning, given by
`AlgoIR.Semantics`, and the LaTeX form written next to it, produced by `AlgoIR.Print`. A few
combinations have a shorter customary form, listed in `AlgoIR.Print`.
Everything else (gadget decomposition, modulus switching, RNS basis extension, ...) is a
function written in this IR, never a constructor.

A variable name is the LaTeX token itself, such as `"N"` or `"\\ell"`.
-/

namespace AlgoIR

/-- Expressions. An expression whose operands have the wrong form aborts. -/
inductive Expr where
  /-- `5` -/
  | nat (n : Nat)
  /-- `x` -/
  | var (x : String)
  /-- `a + b`, on integers or in one ring -/
  | add (a b : Expr)
  /-- `a - b`, on integers or in one ring -/
  | sub (a b : Expr)
  /-- `a b`, on integers or in one ring -/
  | mul (a b : Expr)
  /-- `a^{b}`, on integers with `0 ≤ b` -/
  | pow (a b : Expr)
  /-- `\lfloor a / b \rfloor`, on integers with `0 < b` -/
  | div (a b : Expr)
  /-- `a \bmod b`, the representative in `[0, b)`, on integers with `0 < b` -/
  | mod (a b : Expr)
  /-- `a < b`, on integers, `1` when true and `0` when false -/
  | lt (a b : Expr)
  /-- `a = b`, on any two values, `1` when true and `0` when false -/
  | eq (a b : Expr)
  /-- `(e)_{i < n}`, the family of the values of `e` for `i = 0, ..., n - 1` -/
  | family (i : String) (n e : Expr)
  /-- `x_{i}`, the member of a family with `0 ≤ i < length` -/
  | get (x i : Expr)
  /-- `\sum_{i < n} e`, on integers -/
  | sum (i : String) (n e : Expr)
  /-- `(a, b)` -/
  | pair (a b : Expr)
  /-- `\Fst(e)` -/
  | fst (e : Expr)
  /-- `\Snd(e)` -/
  | snd (e : Expr)
  /-- `\Poly_{q}(c)`, the element of `Z_q[X]/(X^N + 1)` with the `N` coefficients `c mod q` -/
  | poly (q c : Expr)
  /-- `\Coeffs(a)`, the coefficients of a ring element, each in `[0, q)` -/
  | coeffs (a : Expr)
  /-- `\Unif(n)`, a fresh uniform integer in `[0, n)` with `0 < n` -/
  | uniform (n : Expr)
  /-- `\Fn{F}_{p}(a, b)`, a call of a function defined earlier in the program -/
  | call (f : String) (params args : List Expr)
  deriving Repr, Inhabited, BEq

/-- Statements. -/
inductive Stmt where
  /-- `\State $x \gets e$` -/
  | assign (x : String) (e : Expr)
  /-- `\Note{text}`, an explanation without effect -/
  | note (text : String)
  /-- `\State $x_{i} \gets e$`, replacing one existing member of the family `x` -/
  | set (x : String) (i e : Expr)
  /-- `\For{$i < n$} ... \EndFor`, for `i = 0, ..., n - 1` in this order -/
  | loop (i : String) (n : Expr) (body : List Stmt)
  /-- `\If{$c$} ... \Else ... \EndIf` -/
  | ite (c : Expr) (yes no : List Stmt)
  /-- `\State \Abort` -/
  | abort
  deriving Repr, Inhabited, BEq

/-- Types, checked when a function is entered and when it returns. -/
inductive Ty where
  /-- `\N` -/
  | nat
  /-- `\Z` -/
  | int
  /-- `\Z_{q}`, the integers in `[0, q)` -/
  | zmod (q : Expr)
  /-- `R_{N, q}`, the ring `Z_q[X]/(X^N + 1)` -/
  | ring (N q : Expr)
  /-- `T^{n}`, families of length `n` -/
  | vec (n : Expr) (t : Ty)
  /-- `\prod_{i < n} T`, families of length `n` whose member type depends on `i` -/
  | prod (i : String) (n : Expr) (t : Ty)
  /-- `T \times U` -/
  | pair (a b : Ty)
  deriving Repr, Inhabited, BEq

/-- One function `\Fn{F}_{params}(inputs)`. Parameters and inputs differ only in notation: a
call passes the parameters first. A type may mention earlier parameters and inputs. A call aborts
unless every argument has its type and every precondition holds. -/
structure Fun where
  name : String
  params : List (String × Ty)
  inputs : List (String × Ty)
  requires : List Expr
  result : Ty
  body : List Stmt
  ret : Expr
  deriving Repr, Inhabited, BEq

/-- A program lists its functions in definition order. A function sees only earlier ones, so
there is no recursion. -/
abbrev Program := List Fun

/-- Lets a variable be written as its name in IR terms. -/
instance : Coe String Expr := ⟨.var⟩
instance (n : Nat) : OfNat Expr n := ⟨.nat n⟩

end AlgoIR
