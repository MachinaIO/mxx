import AlgoIR.Comp
import AlgoIR.Syntax

/-!
# Meaning of the algorithm IR

One equation per constructor of `AlgoIR.Syntax`. Integers are unbounded, so overflow, lazy
reduction, NTT order and memory layout belong to implementations and never appear here.
-/

namespace AlgoIR

/-- Values. -/
inductive Val where
  | int (z : Int)
  | fam (xs : Array Val)
  | pair (a b : Val)
  /-- An element of `Z_q[X]/(X^N + 1)` by its `N` coefficients in `[0, q)`. -/
  | ring (q : Nat) (cs : Array Int)
  deriving Inhabited, Repr

mutual
/-- Equality of values. -/
def Val.beq : Val → Val → Bool
  | .int a, .int b => a == b
  | .fam xs, .fam ys => Val.beqArray xs ys
  | .pair a b, .pair c d => a.beq c && b.beq d
  | .ring q a, .ring p b => q == p && a == b
  | _, _ => false

def Val.beqArray : Array Val → Array Val → Bool
  | ⟨xs⟩, ys => Val.beqList xs ys.toList

def Val.beqList : List Val → List Val → Bool
  | [], [] => true
  | x :: xs, y :: ys => x.beq y && Val.beqList xs ys
  | _, _ => false
end

instance : BEq Val := ⟨Val.beq⟩

/-- Variables in scope with their current values. -/
abbrev Env := List (String × Val)

def Env.get (ρ : Env) (x : String) : Comp Val := .ofOption (ρ.lookup x)

/-- Replace the value of `x`, or bring `x` into scope. -/
def Env.set (x : String) (v : Val) : Env → Env
  | [] => [(x, v)]
  | (y, w) :: ρ => if x = y then (x, v) :: ρ else (y, w) :: Env.set x v ρ

/-- The meaning of each function name. -/
abbrev Funs := String → List Val → Comp Val

namespace Val

def toInt : Val → Comp Int
  | int z => .ret z
  | _ => .abort

/-- A nonnegative integer, for sizes and indices. -/
def toNat : Val → Comp Nat
  | int (.ofNat n) => .ret n
  | _ => .abort

def toFam : Val → Comp (Array Val)
  | fam xs => .ret xs
  | _ => .abort

def ofBool (b : Bool) : Val := int (if b then 1 else 0)

/-- Coefficient `k` of `a * b` in `Z[X]/(X^N + 1)`, where `N` is the length of `a`. -/
def negacyclicCoeff (a b : Array Int) (k : Nat) : Int :=
  ((List.range a.size).map fun i =>
    if i ≤ k then a[i]! * b[k - i]! else -(a[i]! * b[a.size + k - i]!)).sum

/-- Apply an integer operation, or the ring operation computing every coefficient. -/
def arith (onInt : Int → Int → Int) (onCoeff : Array Int → Array Int → Nat → Int) : Val → Val → Comp Val
  | int a, int b => .ret (int (onInt a b))
  | ring q a, ring p b =>
    if q = p ∧ a.size = b.size then
      .ret (ring q ((Array.range a.size).map fun k => onCoeff a b k % q))
    else .abort
  | _, _ => .abort

def add := arith (· + ·) fun a b k => a[k]! + b[k]!
def sub := arith (· - ·) fun a b k => a[k]! - b[k]!
def mul := arith (· * ·) negacyclicCoeff

end Val

mutual
def Expr.eval (F : Funs) : Expr → Env → Comp Val
  | .nat n, _ => .ret (.int n)
  | .var x, ρ => ρ.get x
  | .add a b, ρ => do (← a.eval F ρ).add (← b.eval F ρ)
  | .sub a b, ρ => do (← a.eval F ρ).sub (← b.eval F ρ)
  | .mul a b, ρ => do (← a.eval F ρ).mul (← b.eval F ρ)
  | .pow a b, ρ => do return .int ((← (← a.eval F ρ).toInt) ^ (← (← b.eval F ρ).toNat))
  | .div a b, ρ => do
    let x ← (← a.eval F ρ).toInt
    let y ← (← b.eval F ρ).toInt
    Comp.guard (0 < y)
    return .int (x / y)
  | .mod a b, ρ => do
    let x ← (← a.eval F ρ).toInt
    let y ← (← b.eval F ρ).toInt
    Comp.guard (0 < y)
    return .int (x % y)
  | .lt a b, ρ => do
    let x ← (← a.eval F ρ).toInt
    let y ← (← b.eval F ρ).toInt
    return .ofBool (x < y)
  | .eq a b, ρ => do return .ofBool ((← a.eval F ρ) == (← b.eval F ρ))
  | .family i n e, ρ => do
    let n ← (← n.eval F ρ).toNat
    return .fam (← (List.range n).mapM fun (k : Nat) => e.eval F (Env.set i (.int k) ρ)).toArray
  | .get x i, ρ => do
    let xs ← (← x.eval F ρ).toFam
    let k : Nat ← (← i.eval F ρ).toNat
    .ofOption xs[k]?
  | .sum i n e, ρ => do
    let n ← (← n.eval F ρ).toNat
    return .int (← (List.range n).mapM fun (k : Nat) => do
      (← e.eval F (Env.set i (.int k) ρ)).toInt).sum
  | .pair a b, ρ => do return .pair (← a.eval F ρ) (← b.eval F ρ)
  | .fst e, ρ => do
    let .pair a _ ← e.eval F ρ | .abort
    return a
  | .snd e, ρ => do
    let .pair _ b ← e.eval F ρ | .abort
    return b
  | .poly q c, ρ => do
    let q ← (← q.eval F ρ).toNat
    Comp.guard (0 < q)
    let cs ← (← (← c.eval F ρ).toFam).toList.mapM Val.toInt
    return .ring q (cs.map (· % (q : Int))).toArray
  | .coeffs a, ρ => do
    let .ring _ cs ← a.eval F ρ | .abort
    return .fam (cs.map .int)
  | .uniform n, ρ => do
    match ← (← n.eval F ρ).toNat with
    | 0 => .abort
    | n + 1 => .draw n fun i => .ret (.int i.val)
  | .call f params args, ρ => do
    F f ((← Expr.evalArgs F params ρ) ++ (← Expr.evalArgs F args ρ))

def Expr.evalArgs (F : Funs) : List Expr → Env → Comp (List Val)
  | [], _ => .ret []
  | e :: es, ρ => do return (← e.eval F ρ) :: (← Expr.evalArgs F es ρ)
end

mutual
def Stmt.exec (F : Funs) : Stmt → Env → Comp Env
  | .assign x e, ρ => do return ρ.set x (← e.eval F ρ)
  | .note _, ρ => .ret ρ
  | .set x i e, ρ => do
    let xs ← (← ρ.get x).toFam
    let k : Nat ← (← i.eval F ρ).toNat
    let v ← e.eval F ρ
    Comp.guard (k < xs.size)
    return ρ.set x (.fam (xs.set! k v))
  | .loop i n body, ρ => do
    let n ← (← n.eval F ρ).toNat
    (List.range n).foldlM (fun ρ (k : Nat) => Stmt.execAll F body (ρ.set i (.int k))) ρ
  | .ite c yes no, ρ => do
    if (← (← c.eval F ρ).toInt) = 0 then Stmt.execAll F no ρ else Stmt.execAll F yes ρ
  | .abort, _ => .abort

def Stmt.execAll (F : Funs) : List Stmt → Env → Comp Env
  | [], ρ => .ret ρ
  | s :: ss, ρ => do Stmt.execAll F ss (← s.exec F ρ)
end

/-- Abort unless the value has the type. -/
def Ty.admit (F : Funs) : Ty → Env → Val → Comp Unit
  | .nat, _, v => do let _ ← v.toNat
  | .int, _, v => do let _ ← v.toInt
  | .zmod q, ρ, v => do
    let q ← (← q.eval F ρ).toInt
    let x ← v.toInt
    Comp.guard (0 ≤ x ∧ x < q)
  | .ring N q, ρ, v => do
    let N ← (← N.eval F ρ).toNat
    let q ← (← q.eval F ρ).toNat
    let .ring p cs := v | .abort
    Comp.guard (p = q ∧ cs.size = N ∧ cs.all fun c => 0 ≤ c ∧ c < q)
  | .vec n t, ρ, v => do
    let n ← (← n.eval F ρ).toNat
    let xs ← v.toFam
    Comp.guard (xs.size = n)
    let _ ← (List.range n).mapM fun (k : Nat) => t.admit F ρ xs[k]!
  | .prod i n t, ρ, v => do
    let n ← (← n.eval F ρ).toNat
    let xs ← v.toFam
    Comp.guard (xs.size = n)
    let _ ← (List.range n).mapM fun (k : Nat) => t.admit F (Env.set i (.int k) ρ) xs[k]!
  | .pair t u, ρ, v => do
    let .pair a b := v | .abort
    t.admit F ρ a
    u.admit F ρ b

/-- Bind the arguments in order, admitting each at its type. -/
def bindParams (F : Funs) : List (String × Ty) → List Val → Env → Comp Env
  | [], [], ρ => .ret ρ
  | (x, t) :: ps, v :: vs, ρ => do
    t.admit F ρ v
    bindParams F ps vs (ρ.set x v)
  | _, _, _ => .abort

/-- Abort unless every precondition evaluates to `1`. -/
def checkRequires (F : Funs) : List Expr → Env → Comp Unit
  | [], _ => .ret ()
  | e :: es, ρ => do
    Comp.guard ((← (← e.eval F ρ).toInt) = 1)
    checkRequires F es ρ

/-- Call one function. The result type is read with the arguments, not the local variables. -/
def Fun.apply (F : Funs) (f : Fun) (args : List Val) : Comp Val := do
  let ρ ← bindParams F (f.params ++ f.inputs) args []
  checkRequires F f.requires ρ
  let σ ← Stmt.execAll F f.body ρ
  let v ← f.ret.eval F σ
  f.result.admit F ρ v
  return v

/-- Give `name` a meaning on top of the earlier functions. -/
def Funs.define (F : Funs) (name : String) (m : List Val → Comp Val) : Funs :=
  fun g => if g = name then m else F g

/-- The meaning of every function of a program. Unknown names abort. -/
def Program.eval (p : Program) : Funs :=
  p.foldl (fun F f => F.define f.name (f.apply F)) fun _ _ => .abort

end AlgoIR
