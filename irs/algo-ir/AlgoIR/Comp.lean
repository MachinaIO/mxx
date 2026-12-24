/-!
# Random computations that may abort

`Comp α` is a decision tree over uniform draws. `Comp.run` executes it on a list of draws, and
`Comp.dist` in `AlgoIR.Dist` is its output distribution.
-/

namespace AlgoIR

inductive Comp (α : Type) where
  | ret (a : α)
  | abort
  /-- Draw a uniform integer in `[0, n]` and continue. -/
  | draw (n : Nat) (k : Fin (n + 1) → Comp α)

namespace Comp

variable {α β γ : Type}

def bind : Comp α → (α → Comp β) → Comp β
  | ret a, k => k a
  | abort, _ => abort
  | draw n c, k => draw n fun i => (c i).bind k

instance : Monad Comp where
  pure := ret
  bind := bind

@[simp] theorem pure_def (a : α) : (pure a : Comp α) = ret a := rfl
@[simp] theorem ret_bind (a : α) (k : α → Comp β) : (ret a >>= k) = k a := rfl
@[simp] theorem abort_bind (k : α → Comp β) : (abort >>= k) = abort := rfl
theorem draw_bind (n : Nat) (c : Fin (n + 1) → Comp α) (k : α → Comp β) :
    (draw n c >>= k) = draw n fun i => c i >>= k := rfl

instance : LawfulMonad Comp := LawfulMonad.mk'
  (id_map := by
    intro α c
    change c.bind ret = c
    induction c with
    | ret | abort => rfl
    | draw n c ih => exact congrArg _ (funext ih))
  (pure_bind := fun _ _ => rfl)
  (bind_assoc := by
    intro α β γ c f g
    change (c.bind f).bind g = c.bind fun a => (f a).bind g
    induction c with
    | ret | abort => rfl
    | draw n c ih => exact congrArg _ (funext ih))

/-- Abort unless `b`. -/
def guard (b : Bool) : Comp Unit := if b then ret () else abort

@[simp] theorem guard_true : guard true = ret () := rfl

/-- The value of a successful optional computation. -/
def ofOption : Option α → Comp α
  | some a => ret a
  | none => abort

@[simp] theorem ofOption_some (a : α) : ofOption (some a) = ret a := rfl

/-- Execute with the given draws, each reduced into its range. Missing draws are zero. -/
def run : Comp α → List Nat → Option α
  | ret a, _ => some a
  | abort, _ => none
  | draw n k, ds => (k (Fin.ofNat (n + 1) ds.head!)).run ds.tail

/-- A family of computations that all return is a computation that returns the family. -/
theorem mapM_ret {f : α → Comp β} {g : α → β} (xs : List α) (h : ∀ a ∈ xs, f a = ret (g a)) :
    xs.mapM f = ret (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.mapM_cons, h x (by simp), ih fun a ha => h a (by simp [ha])]
    rfl

end Comp

end AlgoIR
