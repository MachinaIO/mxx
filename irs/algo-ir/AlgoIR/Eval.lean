import AlgoIR.Link

/-!
# Lemmas for computing the meaning of concrete functions
-/

namespace AlgoIR

open AlgoIR.Comp

/-- The family `(g i)_{i < n}`. -/
def Val.tab (n : ℕ) (g : ℕ → Val) : Val := .fam ((List.range n).map g).toArray

@[simp] theorem Val.toFam_tab (n : ℕ) (g : ℕ → Val) :
    (Val.tab n g).toFam = ret ((List.range n).map g).toArray := rfl

theorem Val.tab_congr {n : ℕ} {g h : ℕ → Val} (e : ∀ i < n, g i = h i) :
    Val.tab n g = Val.tab n h := by
  unfold Val.tab
  rw [List.map_congr_left fun i hi => e i (List.mem_range.mp hi)]

@[simp] theorem Val.toNat_cast (n : ℕ) : (Val.int (n : ℤ)).toNat = ret n := rfl

theorem Val.toNat_eq {z : ℤ} {n : ℕ} (h : z = n) : (Val.int z).toNat = ret n := by rw [h]; rfl

@[simp] theorem Val.toInt_int (z : ℤ) : (Val.int z).toInt = ret z := rfl
@[simp] theorem Val.add_int (a b : ℤ) : (Val.int a).add (.int b) = ret (.int (a + b)) := rfl
@[simp] theorem Val.sub_int (a b : ℤ) : (Val.int a).sub (.int b) = ret (.int (a - b)) := rfl
@[simp] theorem Val.mul_int (a b : ℤ) : (Val.int a).mul (.int b) = ret (.int (a * b)) := rfl

@[simp] theorem Val.beq_int (a b : ℤ) : (Val.int a == Val.int b) = (a == b) := by
  change Val.beq _ _ = _
  rw [Val.beq]

theorem Comp.guard_of {b : Bool} (h : b = true) : Comp.guard b = ret () := by rw [h]; rfl

variable {F : Funs} {ρ : Env}

theorem Expr.eval_call {f : String} {params args : List Expr} {us vs : List Val}
    (hu : Expr.evalArgs F params ρ = ret us) (hv : Expr.evalArgs F args ρ = ret vs) :
    (Expr.call f params args).eval F ρ = F f (us ++ vs) := by
  simp only [Expr.eval, hu, hv, ret_bind]

theorem Expr.eval_family {i : String} {n e : Expr} {m : ℕ} {g : ℕ → Val}
    (hn : n.eval F ρ = ret (.int m))
    (he : ∀ k < m, e.eval F (ρ.set i (.int k)) = ret (g k)) :
    (Expr.family i n e).eval F ρ = ret (.tab m g) := by
  simp only [Expr.eval, hn, ret_bind, Val.toNat_cast]
  rw [mapM_ret _ fun k hk => he k (List.mem_range.mp hk)]
  rfl

theorem Expr.eval_sum {i : String} {n e : Expr} {m : ℕ} {g : ℕ → ℤ}
    (hn : n.eval F ρ = ret (.int m))
    (he : ∀ k < m, e.eval F (ρ.set i (.int k)) = ret (.int (g k))) :
    (Expr.sum i n e).eval F ρ = ret (.int (∑ k ∈ Finset.range m, g k)) := by
  simp only [Expr.eval, hn, ret_bind, Val.toNat_cast]
  rw [mapM_ret (g := g) _ fun k hk => by rw [he k (List.mem_range.mp hk)]; rfl]
  simp only [ret_bind, pure_def, Finset.sum, Finset.range_val, Multiset.range, Multiset.map_coe,
    Multiset.sum_coe]

theorem Expr.eval_get {x i : Expr} {m k : ℕ} {g : ℕ → Val} (hx : x.eval F ρ = ret (.tab m g))
    (hi : i.eval F ρ = ret (.int k)) (hk : k < m) : (Expr.get x i).eval F ρ = ret (g k) := by
  simp [Expr.eval, hx, hi, hk]

theorem Ty.admit_zmod {q : Expr} {m : ℕ} {z : ℤ} (hq : q.eval F ρ = ret (.int m)) (h0 : 0 ≤ z)
    (h1 : z < m) : (Ty.zmod q).admit F ρ (.int z) = ret () := by
  simp [Ty.admit, hq, h0, h1]

theorem Ty.admit_prod {i : String} {n : Expr} {t : Ty} {m : ℕ} {g : ℕ → Val}
    (hn : n.eval F ρ = ret (.int m))
    (ht : ∀ k < m, t.admit F (ρ.set i (.int k)) (g k) = ret ()) :
    (Ty.prod i n t).admit F ρ (.tab m g) = ret () := by
  simp only [Ty.admit, hn, ret_bind, Val.toNat_cast, Val.toFam_tab]
  rw [Comp.guard_of (by simp), ret_bind, mapM_ret (g := fun _ => ()) _ fun k hk => ?_]
  · rfl
  · have hk := List.mem_range.mp hk
    simpa [hk] using ht k hk

theorem Ty.admit_vec {n : Expr} {t : Ty} {m : ℕ} {g : ℕ → Val} (hn : n.eval F ρ = ret (.int m))
    (ht : ∀ k < m, t.admit F ρ (g k) = ret ()) : (Ty.vec n t).admit F ρ (.tab m g) = ret () := by
  simp only [Ty.admit, hn, ret_bind, Val.toNat_cast, Val.toFam_tab]
  rw [Comp.guard_of (by simp), ret_bind, mapM_ret (g := fun _ => ()) _ fun k hk => ?_]
  · rfl
  · have hk := List.mem_range.mp hk
    simpa [hk] using ht k hk

theorem Stmt.execAll_note {text : String} {ss : List Stmt} :
    Stmt.execAll F (.note text :: ss) ρ = Stmt.execAll F ss ρ := by
  simp [Stmt.execAll, Stmt.exec]

theorem bindParams_cons {x : String} {t : Ty} {ps : List (String × Ty)} {v : Val} {vs : List Val}
    {σ : Env} (ht : t.admit F ρ v = ret ()) (hps : bindParams F ps vs (ρ.set x v) = ret σ) :
    bindParams F ((x, t) :: ps) (v :: vs) ρ = ret σ := by
  rw [bindParams, ht, ret_bind, hps]

theorem Stmt.execAll_assign {x : String} {e : Expr} {ss : List Stmt} {v : Val} {σ : Env}
    (he : e.eval F ρ = ret v) (hss : Stmt.execAll F ss (ρ.set x v) = ret σ) :
    Stmt.execAll F (.assign x e :: ss) ρ = ret σ := by
  simp [Stmt.execAll, Stmt.exec, he, hss]

/-- A call returns `v` once each of its five steps is known to return. -/
theorem Fun.apply_eq {f : Fun} {args : List Val} {ρ σ : Env} {v : Val}
    (bind : bindParams F (f.params ++ f.inputs) args [] = .ret ρ)
    (requires : checkRequires F f.requires ρ = .ret ())
    (body : Stmt.execAll F f.body ρ = .ret σ) (value : f.ret.eval F σ = .ret v)
    (result : f.result.admit F ρ v = .ret ()) : f.apply F args = .ret v := by
  simp only [Fun.apply, bind, requires, body, value, result, ret_bind, pure_def]

/-- Evaluate expressions and types that contain no binder or call. -/
macro "eval_simp" "[" hs:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp [Ty.admit, Expr.eval, Expr.evalArgs, Env.get, Env.set, List.lookup, $hs,*])

end AlgoIR
