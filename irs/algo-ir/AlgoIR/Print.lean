import AlgoIR.Syntax
import Lean.Elab.Tactic.Basic

/-!
# LaTeX form of the algorithm IR

`Program.print` is the only link a reader has to trust between the reviewed `.tex` file and the
Lean program: each algorithm module proves `program.print = include_str "….tex"`. The parser in
`AlgoIR.Parse` is a convenience for generating the Lean program and is not trusted.

Parentheses follow these rules: a product binds tighter than `+` and `-`; the operands of `\bmod`
are atoms or powers; the body of `\sum` is a product or another sum; the numerator of `/` is a
product; comparisons are outermost.

These combinations have the customary shorter form, and never the longer one:

| Lean | LaTeX |
| --- | --- |
| `.mul a b` where `b` starts with a digit | `a \cdot b` |
| `.sub 0 a` | `-a` |
| `.eq (.eq a b) 0` | `a \ne b` |
| `.lt a (.add b 1)` | `a \le b` |
| `.eq (.family i n a) (.family i n b)` | `\forall i < n : a = b` |
| `.family i n (.family j m e)` | `(e)_{i < n, j < m}` |
| `.get (.get x i) j` | `x_{i, j}` |
| `.vec m (.vec n t)` | `t^{m \times n}` |
-/

namespace AlgoIR

/-- Binding strength of the outermost operator. Atoms bind strongest. -/
def Expr.level : Expr → Nat
  | .lt .. | .eq .. => 1
  | .sum .. | .mod .. => 2
  | .add .. | .sub .. => 3
  | .mul .. => 4
  | .pow .. => 5
  | _ => 6

/-- Whether the text of an expression begins with a digit, which cannot follow a factor. -/
def Expr.startsWithDigit : Expr → Bool
  | .nat _ => true
  | .mul a _ | .pow a _ => a.startsWithDigit
  | _ => false

/-- Text under construction. The kernel evaluates lists of characters much faster than string
concatenation, which keeps the proofs of `latex` short. -/
abbrev Text := List Char

instance : Coe String Text := ⟨String.toList⟩

def cat (ts : List Text) : Text := ts.flatten

/-- Commands that have a meaning of their own and cannot name a variable. -/
def reserved : List Text :=
  ["\\cdot", "\\lfloor", "\\rfloor", "\\bmod", "\\sum", "\\prod", "\\forall", "\\ne", "\\le",
    "\\Fst", "\\Snd", "\\Poly", "\\Coeffs", "\\Unif", "\\Fn", "\\N", "\\Z", "\\in", "\\times",
    "\\gets", "\\State", "\\Return", "\\Abort", "\\Note", "\\For", "\\EndFor", "\\If", "\\Else",
    "\\EndIf", "\\Input", "\\Where", "\\Output", "\\caption", "\\begin", "\\end", "R"].map
    String.toList

/-- A variable is one letter or one command such as `\ell`, except the reserved ones. -/
def isName (x : Text) : Bool :=
  !reserved.contains x && match x with
    | '\\' :: c :: cs => (c :: cs).all Char.isAlpha
    | [c] => c.isAlpha
    | _ => false

/-- Names and notes that could be mistaken for other syntax print as `?`, which no file accepted
by the parser contains. -/
def printName (x : String) : Text := if isName x.toList then x else ("?" : String)

def printFn (f : String) : Text := if f.toList.all Char.isAlpha then f else ("?" : String)

def printNote (text : String) : Text :=
  if text.toList.any fun c => c == '{' || c == '}' || c == '%' || c == '\n' then ("?" : String) else text

/-- Parenthesize `t`, printed at strength `have_`, for a place that needs strength `need`. -/
def paren (need have_ : Nat) (t : Text) : Text :=
  if have_ < need then cat ["(", t, ")"] else t

def Expr.isSum : Expr → Bool
  | .sum .. => true
  | _ => false

/-- The text of an expression that carries an index. -/
def Expr.headText (text : Text) : Expr → Text
  | .family .. => cat ["(", text, ")"]
  | x => paren 6 x.level text

mutual
def Expr.print : Expr → Text
  | .nat n => n.repr
  | .var x => printName x
  | .add a b => cat [paren 3 a.level a.print, " + ", paren 4 b.level b.print]
  | .sub (.nat 0) b => cat ["-", paren 4 b.level b.print]
  | .sub a b => cat [paren 3 a.level a.print, " - ", paren 4 b.level b.print]
  | .mul a b =>
    cat [paren 4 a.level a.print, if b.startsWithDigit then " \\cdot " else " ",
      paren 5 b.level b.print]
  | .pow a b => cat [paren 6 a.level a.print, "^{", b.print, "}"]
  | .div a b =>
    cat ["\\lfloor ", paren 4 a.level a.print, " / ", paren 5 b.level b.print, " \\rfloor"]
  | .mod a b => cat [paren 5 a.level a.print, " \\bmod ", paren 5 b.level b.print]
  | .lt a (.add b (.nat 1)) => cat [paren 2 a.level a.print, " \\le ", paren 3 b.level b.print]
  | .lt a b => cat [paren 2 a.level a.print, " < ", paren 2 b.level b.print]
  | .eq (.eq a b) (.nat 0) =>
    cat [paren 2 a.level a.print, " \\ne ", paren 2 b.level b.print]
  | .eq x@(.family i n a) y@(.family j m b) =>
    if i == j && n.print == m.print then
      cat ["\\forall ", printName i, " < ", paren 2 n.level n.print, " : ", paren 2 a.level a.print, " = ",
        paren 2 b.level b.print]
    else
      cat [x.print, " = ", y.print]
  | .eq a b => cat [paren 2 a.level a.print, " = ", paren 2 b.level b.print]
  | .family i n e =>
    cat ["(", e.printMember.getD e.print, ")_{", printName i, " < ", paren 2 n.level n.print,
      e.printBinders, "}"]
  | .get x i =>
    cat [x.printHead.getD (x.headText x.print), "_{", x.printIndices,
      paren 2 i.level i.print, "}"]
  | .sum i n e =>
    cat ["\\sum_{", printName i, " < ", paren 2 n.level n.print, "} ",
      if e.isSum then e.print else paren 4 e.level e.print]
  | .pair a b => cat ["(", a.print, ", ", b.print, ")"]
  | .fst e => cat ["\\Fst(", e.print, ")"]
  | .snd e => cat ["\\Snd(", e.print, ")"]
  | .poly q c => cat ["\\Poly_{", q.print, "}(", c.print, ")"]
  | .coeffs a => cat ["\\Coeffs(", a.print, ")"]
  | .uniform n => cat ["\\Unif(", n.print, ")"]
  | .call f params args =>
    cat ["\\Fn{", printFn f, "}",
      if params.isEmpty then [] else cat ["_{", Expr.printArgs params, "}"],
      "(", Expr.printArgs args, ")"]

/-- The innermost member of nested families, absent when the expression is no family. -/
def Expr.printMember : Expr → Option Text
  | .family _ _ e => some (e.printMember.getD e.print)
  | _ => none

/-- The binders of nested families, each preceded by a comma. -/
def Expr.printBinders : Expr → Text
  | .family i n e => cat [", ", printName i, " < ", paren 2 n.level n.print, e.printBinders]
  | _ => []

/-- The outermost family of nested members, absent when the expression is no member. -/
def Expr.printHead : Expr → Option Text
  | .get x _ => some (x.printHead.getD (x.headText x.print))
  | _ => none

/-- The indices of nested members, each followed by a comma. -/
def Expr.printIndices : Expr → Text
  | .get x i => cat [x.printIndices, paren 2 i.level i.print, ", "]
  | _ => []

def Expr.printArgs : List Expr → Text
  | [] => []
  | [e] => e.print
  | e :: es => cat [e.print, ", ", Expr.printArgs es]
end

def Ty.isVec : Ty → Bool
  | .vec .. => true
  | _ => false

/-- The text of a type, in parentheses when it is a `\times` or a `\prod`. -/
def Ty.factor (text : Text) : Ty → Text
  | .pair .. | .prod .. => cat ["(", text, ")"]
  | _ => text

mutual
def Ty.print : Ty → Text
  | .nat => "\\N"
  | .int => "\\Z"
  | .zmod q => cat ["\\Z_{", q.print, "}"]
  | .ring N q => cat ["R_{", N.print, ", ", q.print, "}"]
  | .vec n t =>
    cat [t.printBase.getD (t.factor t.print), "^{",
      paren (if t.isVec then 4 else 2) n.level n.print, t.printLengths, "}"]
  | .prod i n t =>
    cat ["\\prod_{", printName i, " < ", paren 2 n.level n.print, "} ", t.factor t.print]
  | .pair a b => cat [a.factor a.print, " \\times ", b.factor b.print]

/-- The member type of nested families, absent when the type is no `.vec`. -/
def Ty.printBase : Ty → Option Text
  | .vec _ t => some (t.printBase.getD (t.factor t.print))
  | _ => none

/-- The lengths of nested families, each preceded by `\times`. -/
def Ty.printLengths : Ty → Text
  | .vec n t => cat [" \\times ", paren 4 n.level n.print, t.printLengths]
  | _ => []
end

mutual
def Stmt.print (indent : Text) : Stmt → Text
  | .assign x e => cat [indent, "\\State $", printName x, " \\gets ", e.print, "$\n"]
  | .note text => cat [indent, "\\Note{", printNote text, "}\n"]
  | .set x i e => cat [indent, "\\State $", printName x, "_{", paren 2 i.level i.print, "} \\gets ", e.print, "$\n"]
  | .loop i n body =>
    cat [indent, "\\For{$", printName i, " < ", paren 2 n.level n.print, "$}\n",
      Stmt.printAll (cat [indent, "  "]) body, indent, "\\EndFor\n"]
  | .ite c yes no =>
    cat [indent, "\\If{$", c.print, "$}\n", Stmt.printAll (cat [indent, "  "]) yes,
      if no.isEmpty then [] else
        cat [indent, "\\Else\n", Stmt.printAll (cat [indent, "  "]) no],
      indent, "\\EndIf\n"]
  | .abort => cat [indent, "\\State \\Abort\n"]

def Stmt.printAll (indent : Text) : List Stmt → Text
  | [] => []
  | s :: ss => cat [s.print indent, Stmt.printAll indent ss]
end

def commas (ts : List Text) : Text := cat (ts.intersperse ", ".toList)

/-- Typed names, where neighbors of the same type share it: `N, n \in \N`, `c \in \Z`. -/
def printBinders : List (String × Ty) → Text
  | [] => []
  | [(x, t)] => cat [printName x, " \\in ", t.print]
  | (x, t) :: (y, u) :: ps =>
    if t.print == u.print then cat [printName x, ", ", printBinders ((y, u) :: ps)]
    else cat [printName x, " \\in ", t.print, "$, $", printBinders ((y, u) :: ps)]

/-- One `\Input` line, absent when there is nothing to list. -/
def printInput (ps : List (String × Ty)) : Text :=
  if ps.isEmpty then [] else cat ["\\Input $", printBinders ps, "$\n"]

def names (ps : List (String × Ty)) : Text := commas (ps.map (printName ·.1))

def Fun.print (f : Fun) : Text :=
  cat ["\\begin{algorithm}[H]\n\\caption{$\\Fn{", printFn f.name, "}",
    if f.params.isEmpty then [] else cat ["_{", names f.params, "}"], "(", names f.inputs,
    ")$}\n\\begin{algorithmic}[1]\n",
    printInput f.params, printInput f.inputs,
    cat (f.requires.map fun e => cat ["\\Where $", e.print, "$\n"]),
    "\\Output $", f.result.print, "$\n",
    Stmt.printAll [] f.body,
    "\\State \\Return $", f.ret.print, "$\n\\end{algorithmic}\n\\end{algorithm}\n"]

def Program.print (p : Program) : String :=
  String.ofList (cat ((p.map Fun.print).intersperse "\n".toList))

open Lean Elab Tactic Meta in
/-- Close `a = b` by `Eq.refl a`, leaving the comparison to the kernel. -/
elab "kernel_rfl" : tactic => do
  let goal ← getMainGoal
  let some (_, a, _) := (← instantiateMVars (← goal.getType)).eq? |
    throwError "the goal is not an equation"
  goal.assign (← mkEqRefl a)

end AlgoIR
