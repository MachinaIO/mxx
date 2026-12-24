import AlgoIR.Dist
import AlgoIR.Semantics

/-!
# Replacing functions by optimized implementations

A `Kernel p` implements one named function of `p` as a unit, whatever functions its body calls.
It can only be built together with a proof that it has the output distribution of that function.
`Program.link` runs a kernel instead of the function body whenever one accepts the arguments,
and `Program.link_equiv` proves that this never changes the output distribution of any function.
-/

namespace AlgoIR

open AlgoIR.Comp

/-- Interchangeable meanings of every function. -/
def Funs.Equiv (F G : Funs) : Prop := ∀ f args, F f args ≈ G f args

variable {F G : Funs}

mutual
theorem Expr.eval_equiv (h : F.Equiv G) (e : Expr) (ρ : Env) : e.eval F ρ ≈ e.eval G ρ := by
  cases e with
  | nat | var => exact .refl _
  | add a b | sub a b | mul a b | eq a b | pair a b =>
    exact (a.eval_equiv h ρ).bind fun _ => (b.eval_equiv h ρ).bind fun _ => .refl _
  | pow a b | div a b | mod a b | lt a b =>
    exact (a.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      (b.eval_equiv h ρ).bind fun _ => .refl _
  | get a b =>
    exact (a.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      (b.eval_equiv h ρ).bind fun _ => .refl _
  | family i n e =>
    exact (n.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      (Same.mapM _ fun _ => e.eval_equiv h _).bind fun _ => .refl _
  | sum i n e =>
    exact (n.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      (Same.mapM _ fun _ => (e.eval_equiv h _).bind fun _ => .refl _).bind fun _ => .refl _
  | fst e | snd e | coeffs e => exact (e.eval_equiv h ρ).bind fun _ => .refl _
  | poly q c =>
    exact (q.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      (Same.refl _).bind fun _ => (c.eval_equiv h ρ).bind fun _ => .refl _
  | uniform n => exact (n.eval_equiv h ρ).bind fun _ => .refl _
  | call f params args =>
    exact (Expr.evalArgs_equiv h params ρ).bind fun _ =>
      (Expr.evalArgs_equiv h args ρ).bind fun _ => h f _

theorem Expr.evalArgs_equiv (h : F.Equiv G) (es : List Expr) (ρ : Env) :
    Expr.evalArgs F es ρ ≈ Expr.evalArgs G es ρ := by
  cases es with
  | nil => exact .refl _
  | cons e es =>
    exact (e.eval_equiv h ρ).bind fun _ => (Expr.evalArgs_equiv h es ρ).bind fun _ => .refl _
end

mutual
theorem Stmt.exec_equiv (h : F.Equiv G) (s : Stmt) (ρ : Env) : s.exec F ρ ≈ s.exec G ρ := by
  cases s with
  | assign x e => exact (e.eval_equiv h ρ).bind fun _ => .refl _
  | set x i e =>
    exact (Same.refl _).bind fun _ => (Same.refl _).bind fun _ => (i.eval_equiv h ρ).bind fun _ =>
      (Same.refl _).bind fun _ => (e.eval_equiv h ρ).bind fun _ => .refl _
  | loop i n body =>
    exact (n.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      Same.foldlM _ _ fun _ _ => Stmt.execAll_equiv h body _
  | ite c yes no =>
    refine (c.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun z => ?_
    by_cases hz : z = 0
    · simpa [hz] using Stmt.execAll_equiv h no ρ
    · simpa [hz] using Stmt.execAll_equiv h yes ρ
  | note | abort => exact .refl _

theorem Stmt.execAll_equiv (h : F.Equiv G) (ss : List Stmt) (ρ : Env) :
    Stmt.execAll F ss ρ ≈ Stmt.execAll G ss ρ := by
  cases ss with
  | nil => exact .refl _
  | cons s ss => exact (s.exec_equiv h ρ).bind fun _ => Stmt.execAll_equiv h ss _
end

theorem Ty.admit_equiv (h : F.Equiv G) (t : Ty) (ρ : Env) (v : Val) :
    t.admit F ρ v ≈ t.admit G ρ v := by
  induction t generalizing ρ v with
  | nat | int => exact .refl _
  | zmod q => exact (q.eval_equiv h ρ).bind fun _ => .refl _
  | ring N q =>
    exact (N.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      (q.eval_equiv h ρ).bind fun _ => .refl _
  | vec n t ih =>
    exact (n.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ => (Same.refl _).bind fun _ =>
      (Same.refl _).bind fun _ => (Same.mapM _ fun _ => ih _ _).bind fun _ => .refl _
  | prod i n t ih =>
    exact (n.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ => (Same.refl _).bind fun _ =>
      (Same.refl _).bind fun _ => (Same.mapM _ fun _ => ih _ _).bind fun _ => .refl _
  | pair t u iht ihu =>
    cases v with
    | pair a b => exact (iht ρ a).bind fun _ => ihu ρ b
    | _ => exact .refl _

theorem bindParams_equiv (h : F.Equiv G) (ps : List (String × Ty)) (vs : List Val) (ρ : Env) :
    bindParams F ps vs ρ ≈ bindParams G ps vs ρ := by
  induction ps generalizing vs ρ with
  | nil => cases vs <;> exact .refl _
  | cons p ps ih =>
    cases vs with
    | nil => exact .refl _
    | cons v vs => exact (p.2.admit_equiv h ρ v).bind fun _ => ih _ _

theorem checkRequires_equiv (h : F.Equiv G) (es : List Expr) (ρ : Env) :
    checkRequires F es ρ ≈ checkRequires G es ρ := by
  induction es with
  | nil => exact .refl _
  | cons e es ih =>
    exact (e.eval_equiv h ρ).bind fun _ => (Same.refl _).bind fun _ =>
      (Same.refl _).bind fun _ => ih

theorem Fun.apply_equiv (h : F.Equiv G) (f : Fun) (args : List Val) :
    f.apply F args ≈ f.apply G args :=
  (bindParams_equiv h _ _ _).bind fun _ => (checkRequires_equiv h _ _).bind fun _ =>
    (Stmt.execAll_equiv h _ _).bind fun _ => (f.ret.eval_equiv h _).bind fun _ =>
      (f.result.admit_equiv h _ _).bind fun _ => .refl _

/-- An implementation of the function `name` of `p` with its proof. -/
structure Kernel (p : Program) where
  name : String
  /-- The arguments the implementation supports. Others run the function body. -/
  accepts : List Val → Bool
  run : List Val → Comp Val
  sound : ∀ args, accepts args = true → run args ≈ p.eval name args

/-- Run the first kernel of `f` that accepts the arguments, or else the body of `f`. -/
def Fun.applyWith {p : Program} (ks : List (Kernel p)) (F : Funs) (f : Fun) (args : List Val) :
    Comp Val :=
  match ks.find? fun k => k.name == f.name && k.accepts args with
  | some k => k.run args
  | none => f.apply F args

/-- The meaning of every function of `p` when executed with the kernels. -/
def Program.link (p : Program) (ks : List (Kernel p)) : Funs :=
  p.foldl (fun F f => F.define f.name (f.applyWith ks F)) fun _ _ => .abort

/-- Later functions do not change the meaning of an earlier name. -/
private theorem eval_later (later : Program) (F : Funs) (name : String)
    (h : ∀ f ∈ later, f.name ≠ name) :
    later.foldl (fun F f => F.define f.name (f.apply F)) F name = F name := by
  induction later generalizing F with
  | nil => rfl
  | cons f later ih =>
    rw [List.foldl_cons, ih _ fun g hg => h g (by simp [hg])]
    simp [Funs.define, (h f (by simp)).symm]

/-- In a program without duplicate names, a function means its body applied to the meanings of
the functions before it. -/
theorem Program.eval_split (before : Program) (f : Fun) (after : Program)
    (h : ∀ g ∈ after, g.name ≠ f.name) :
    Program.eval (before ++ f :: after) f.name = f.apply (Program.eval before) := by
  unfold Program.eval
  rw [List.foldl_append, List.foldl_cons, eval_later _ _ _ h]
  simp [Funs.define]

theorem Program.eval_append (before after : Program) (name : String)
    (h : ∀ f ∈ after, f.name ≠ name) :
    Program.eval (before ++ after) name = Program.eval before name := by
  unfold Program.eval
  rw [List.foldl_append, eval_later _ _ _ h]

/-- **Replacement is safe.** With any set of kernels, every function keeps its distribution. -/
theorem Program.link_equiv (p : Program) (ks : List (Kernel p))
    (names : (p.map Fun.name).Nodup) : (p.link ks).Equiv p.eval := by
  suffices go : ∀ (after before : Program) (F G : Funs), p = before ++ after →
      G = Program.eval before → F.Equiv G →
      (after.foldl (fun F f => F.define f.name (f.applyWith ks F)) F).Equiv
        (after.foldl (fun F f => F.define f.name (f.apply F)) G) from
    go p [] _ _ rfl rfl fun _ _ => .refl _
  intro after
  induction after with
  | nil => exact fun _ _ _ _ _ h => h
  | cons f after ih =>
    intro before F G hp hG h
    refine ih (before ++ [f]) _ _ (by simp [hp]) (by simp [hG, Program.eval]) ?_
    intro g args
    by_cases hg : g = f.name
    · simp only [Funs.define, hg, ite_true]
      unfold Fun.applyWith
      split
      · rename_i k hk
        have hk := List.find?_some hk
        simp only [Bool.and_eq_true, beq_iff_eq] at hk
        have same := Program.eval_split before f after fun g hg he => by
          rw [hp, List.map_append, List.map_cons, List.nodup_append] at names
          exact (List.nodup_cons.mp names.2.1).1 (he ▸ List.mem_map_of_mem hg)
        have hs := k.sound args hk.2
        rwa [hk.1, congrArg Program.eval hp, same, ← hG] at hs
      · exact f.apply_equiv h args
    · simpa only [Funs.define, hg, ite_false] using h g args

end AlgoIR
