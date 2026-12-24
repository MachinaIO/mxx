import AlgoIR.Syntax

/-!
# Static checks

Rejects unknown names, reused parameter names, wrong arities and operands of the wrong form
before a program is executed. Sizes, moduli and ranges are checked by the semantics instead,
which aborts.
-/

namespace AlgoIR.Check

/-- The form of a value, ignoring sizes and moduli. -/
inductive Sort' where
  | int
  | fam (s : Sort')
  | pair (a b : Sort')
  | ring
  deriving BEq, Repr

abbrev Scope := List (String × Sort')

/-- Argument and result forms of the functions defined so far. -/
abbrev Sigs := List (String × List Sort' × Sort')

def want (e : Expr) (got expected : Sort') : Except String Unit :=
  unless got == expected do
    throw s!"{repr e} has form {repr got} but {repr expected} is needed"

mutual
def expr (S : Sigs) (Γ : Scope) (e : Expr) : Except String Sort' := match e with
  | .nat _ => return .int
  | .var x => match Γ.lookup x with
    | some s => return s
    | none => throw s!"unknown variable {x}"
  | .add a b | .sub a b | .mul a b => do
    let s ← expr S Γ a
    unless s == .int || s == .ring do throw s!"{repr a} is not an integer or a ring element"
    want b (← expr S Γ b) s
    return s
  | .pow a b | .div a b | .mod a b | .lt a b => do
    want a (← expr S Γ a) .int
    want b (← expr S Γ b) .int
    return .int
  | .eq a b => do
    want b (← expr S Γ b) (← expr S Γ a)
    return .int
  | .family i n e => do
    want n (← expr S Γ n) .int
    return .fam (← expr S ((i, .int) :: Γ) e)
  | .get x i => do
    want i (← expr S Γ i) .int
    let .fam s ← expr S Γ x | throw s!"{repr x} is not a family"
    return s
  | .sum i n e => do
    want n (← expr S Γ n) .int
    want e (← expr S ((i, .int) :: Γ) e) .int
    return .int
  | .pair a b => return .pair (← expr S Γ a) (← expr S Γ b)
  | .fst e => do
    let .pair a _ ← expr S Γ e | throw s!"{repr e} is not a pair"
    return a
  | .snd e => do
    let .pair _ b ← expr S Γ e | throw s!"{repr e} is not a pair"
    return b
  | .poly q c => do
    want q (← expr S Γ q) .int
    want c (← expr S Γ c) (.fam .int)
    return .ring
  | .coeffs a => do
    want a (← expr S Γ a) .ring
    return .fam .int
  | .uniform n => do
    want n (← expr S Γ n) .int
    return .int
  | .call f params args => do
    let some (inputs, output) := S.lookup f | throw s!"unknown function {f}"
    unless (← exprs S Γ params) ++ (← exprs S Γ args) == inputs do
      throw s!"wrong arguments for {f}"
    return output

def exprs (S : Sigs) (Γ : Scope) : List Expr → Except String (List Sort')
  | [] => return []
  | e :: es => return (← expr S Γ e) :: (← exprs S Γ es)
end

def type (S : Sigs) (Γ : Scope) : Ty → Except String Sort'
  | .nat | .int => return .int
  | .zmod q => do
    want q (← expr S Γ q) .int
    return .int
  | .ring N q => do
    want N (← expr S Γ N) .int
    want q (← expr S Γ q) .int
    return .ring
  | .vec n t => do
    want n (← expr S Γ n) .int
    return .fam (← type S Γ t)
  | .prod i n t => do
    want n (← expr S Γ n) .int
    return .fam (← type S ((i, .int) :: Γ) t)
  | .pair a b => return .pair (← type S Γ a) (← type S Γ b)

mutual
/-- The scope after a statement. Variables first assigned in a loop or a branch end there. -/
def stmt (S : Sigs) (Γ : Scope) : Stmt → Except String Scope
  | .assign x e => do
    let s ← expr S Γ e
    match Γ.lookup x with
    | some t =>
      want e s t
      return Γ
    | none => return (x, s) :: Γ
  | .set x i e => do
    want i (← expr S Γ i) .int
    let some (.fam s) := Γ.lookup x | throw s!"{x} is not a family"
    want e (← expr S Γ e) s
    return Γ
  | .loop i n body => do
    want n (← expr S Γ n) .int
    if (Γ.lookup i).isSome then throw s!"loop index {i} is already in scope"
    let _ ← stmts S ((i, .int) :: Γ) body
    return Γ
  | .ite c yes no => do
    want c (← expr S Γ c) .int
    let _ ← stmts S Γ yes
    let _ ← stmts S Γ no
    return Γ
  | .note _ | .abort => return Γ

def stmts (S : Sigs) (Γ : Scope) : List Stmt → Except String Scope
  | [] => return Γ
  | s :: ss => do stmts S (← stmt S Γ s) ss
end

def function (S : Sigs) (f : Fun) : Except String Sigs := do
  if (S.lookup f.name).isSome then throw s!"function {f.name} is defined twice"
  let mut Γ : Scope := []
  let mut inputs := #[]
  for (x, t) in f.params ++ f.inputs do
    if (Γ.lookup x).isSome then throw s!"parameter {x} of {f.name} is repeated"
    let s ← type S Γ t
    Γ := (x, s) :: Γ
    inputs := inputs.push s
  for e in f.requires do want e (← expr S Γ e) .int
  let result ← type S Γ f.result
  want f.ret (← expr S (← stmts S Γ f.body) f.ret) result
  return (f.name, inputs.toList, result) :: S

end Check

/-- Fails with the first error of a program. -/
def Program.check (p : Program) : Except String Unit := do
  let mut S : Check.Sigs := []
  for f in p do
    S ← (Check.function S f).mapError fun e => s!"{f.name}: {e}"

end AlgoIR
