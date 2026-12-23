import MxxStd.Machines.Prog.VecBound
import MxxStd.Machines.Prog.Pass
import MxxStd.Machines.Prog.UBP
import MxxStd.Machines.Prog.FrameOut
import MxxStd.Machines.Prog.Lookup

/-!
# Capped programs and loops with a family of bounds

Two tools for the per-tape bound transformers `XProg.VB` of
`SigabaNeoStd.Machines.Prog.VecBound`:

* **Capped programs.** A framed program whose primitives never append a bit (no `cons`, `snoc`,
  `consHead`, `snocHead`; coins and `eq` write one bit) keeps every tape below any cap `M ≥ 1`:
  `XProg.vb_cap` gives `VB p (fun _ => M) (capT p M) (fun _ => M)`, with the closed-form time
  `capT` (a primitive costs one sweep, a loop at most `M` rounds). Fixed-width registers (`push`),
  flags written by `eq`, and words popped bit by bit stay in this fragment, so such a program can be
  repeated without its bounds growing.
* **Loops along a family of bounds** (`VB.loopFam`): round `j` runs from the bound `B j` to
  `B (j + 1)`, for loops whose body appends to a growing word.

Plus the conditionals (`VB.ifBlank`, `VB.ifBit`), a preserved tape (`VB.preserve`) and a cleared
tape (`VB.clear`).
-/

namespace SigabaNeo.Tape

namespace XProg

/-! ### Capped primitives and programs -/

/-- The primitive appends no bit to a word. -/
def primCapB {k : ℕ} : Prim k → Bool
  | .cons .. | .snoc .. | .consHead .. | .snocHead .. => false
  | _ => true

/-- A plain program in the capped fragment. -/
def progCapB {k : ℕ} : Prog k → Bool
  | .prim p => primCapB p
  | .coin _ => true
  | .seq p q | .ifBlank _ p q | .ifBit _ p q => progCapB p && progCapB q
  | .loop _ b => progCapB b

/-- A framed program in the capped fragment. -/
def capB : {k : ℕ} → XProg k → Bool
  | _, prog p => progCapB p
  | _, frame _ p => capB p
  | _, seq p q | _, ifBlank _ p q | _, ifBit _ p q => capB p && capB q
  | _, loop _ b => capB b

/-- The time of a plain capped program from tapes at most `M`. -/
def progCapT {k : ℕ} : Prog k → ℕ → ℕ
  | .prim _, M => 2 * (M + 1) + 3
  | .coin _, M => 2 * M + 4
  | .seq p q, M => progCapT p M + progCapT q M
  | .ifBlank _ p q, M | .ifBit _ p q, M => max (progCapT p M) (progCapT q M) + 1
  | .loop _ b, M => M * (2 * M + 3 + progCapT b M + 1) + 2

/-- The time of a capped framed program from tapes at most `M`. -/
def capT : {k : ℕ} → XProg k → ℕ → ℕ
  | _, prog p, M => progCapT p M
  | _, frame _ p, M => capT p M
  | _, seq p q, M => capT p M + capT q M
  | _, ifBlank _ p q, M | _, ifBit _ p q, M => max (capT p M) (capT q M) + 1
  | _, loop _ b, M => M * (2 * M + 3 + capT b M + 1) + 2

theorem lenT_le_cap {k : ℕ} (p : Prim k) (hp : primCapB p = true) {M : ℕ} (hM : 1 ≤ M)
    {ℓ : Fin k → ℕ} (hℓ : ℓ ≤ fun _ => M) : p.lenT ℓ ≤ fun _ => M := by
  intro t
  have h : ∀ i, ℓ i ≤ M := fun i => hℓ i
  show p.lenT ℓ t ≤ M
  cases p with
  | clear i => simp only [Prim.lenT, Function.update_apply]; split_ifs <;> [omega; exact h t]
  | copy i j => simp only [Prim.lenT, Function.update_apply]; split_ifs <;> [exact h j; exact h t]
  | carry f i j => exact h t
  | tail i =>
    simp only [Prim.lenT, Function.update_apply]; split_ifs <;> [(have := h i; omega); exact h t]
  | pop i j =>
    simp only [Prim.lenT, Function.update_apply]
    split_ifs <;> first | exact h t | (have := h i; omega)
  | eq i j f => simp only [Prim.lenT, Function.update_apply]; split_ifs <;> [exact hM; exact h t]
  | cons | snoc | consHead | snocHead => simp [primCapB] at hp

/-- **Plain capped programs keep the cap.** -/
theorem prog_vb_cap {k : ℕ} : ∀ (p : Prog k), progCapB p = true → ∀ (M : ℕ), 1 ≤ M →
    ∀ ℓ : Fin k → ℕ, ℓ ≤ (fun _ => M) →
      Prog.timeBoundT p ℓ ≤ progCapT p M ∧ Prog.lenBoundT p ℓ ≤ fun _ => M
  | .prim p, hp, M, hM, ℓ, hℓ => by
    refine ⟨?_, lenT_le_cap p hp hM hℓ⟩
    show 2 * (supB ℓ + p.pad) + 3 ≤ 2 * (M + 1) + 3
    have := supB_le_of fun i => hℓ i
    have := pad_le p
    omega
  | .coin i, _, M, hM, ℓ, hℓ => by
    refine ⟨?_, fun t => ?_⟩
    · show 2 * supB ℓ + 4 ≤ 2 * M + 4
      have := supB_le_of fun i => hℓ i
      omega
    · show Function.update ℓ i 1 t ≤ M
      simp only [Function.update_apply]; split_ifs
      · exact hM
      · exact hℓ t
  | .seq p q, hp, M, hM, ℓ, hℓ => by
    simp only [progCapB, Bool.and_eq_true] at hp
    obtain ⟨h1, h2⟩ := prog_vb_cap p hp.1 M hM ℓ hℓ
    obtain ⟨h3, h4⟩ := prog_vb_cap q hp.2 M hM _ h2
    exact ⟨Nat.add_le_add h1 h3, h4⟩
  | .ifBlank i p q, hp, M, hM, ℓ, hℓ => by
    simp only [progCapB, Bool.and_eq_true] at hp
    obtain ⟨h1, h2⟩ := prog_vb_cap p hp.1 M hM ℓ hℓ
    obtain ⟨h3, h4⟩ := prog_vb_cap q hp.2 M hM ℓ hℓ
    refine ⟨?_, fun t => max_le (h2 t) (h4 t)⟩
    show max _ _ + 1 ≤ max _ _ + 1
    omega
  | .ifBit i p q, hp, M, hM, ℓ, hℓ => by
    simp only [progCapB, Bool.and_eq_true] at hp
    obtain ⟨h1, h2⟩ := prog_vb_cap p hp.1 M hM ℓ hℓ
    obtain ⟨h3, h4⟩ := prog_vb_cap q hp.2 M hM ℓ hℓ
    refine ⟨?_, fun t => max_le (h2 t) (h4 t)⟩
    show max _ _ + 1 ≤ max _ _ + 1
    omega
  | .loop i b, hp, M, hM, ℓ, hℓ => by
    have hb : progCapB b = true := hp
    have hinv : Prog.loopStepT i b (fun _ => M) ≤ fun _ => M :=
      (prog_vb_cap b hb M hM _ ((tailB_le i _).trans le_rfl)).2
    refine ⟨(Prog.timeBoundT_loop_le_of_inv i b hℓ hinv).trans ?_,
      Prog.lenBoundT_loop_le_of_inv i b hℓ hinv⟩
    have h1 := (prog_vb_cap b hb M hM _ (tailB_le i (fun _ => M))).1
    have h2 : supB (fun _ : Fin k => M) ≤ M := supB_const_le M
    have h3 : ℓ i ≤ M := hℓ i
    show ℓ i * (2 * supB (fun _ => M) + 3 + Prog.timeBoundT b (tailB i fun _ => M) + 1) + 2 ≤
      M * (2 * M + 3 + progCapT b M + 1) + 2
    exact Nat.add_le_add_right (Nat.mul_le_mul h3 (by omega)) 2

/-- **Capped framed programs keep the cap**: from tapes at most `M ≥ 1`, a capped program takes at
most `capT p M` steps and leaves every tape at most `M`. -/
theorem vb_cap : ∀ {k : ℕ} (p : XProg k), capB p = true → ∀ (M : ℕ), 1 ≤ M →
    VB p (fun _ => M) (capT p M) (fun _ => M)
  | _, prog p, hp, M, hM => fun ℓ hℓ => prog_vb_cap p hp M hM ℓ hℓ
  | _, frame e p, hp, M, hM => by
    have h := vb_cap p hp M hM
    refine (VB.frame e (a := fun _ => M) h).mono le_rfl le_rfl fun t => ?_
    rcases embedF_cases e (fun _ => M) (fun _ => M) t with ⟨-, h1⟩ | ⟨j, -, h1⟩ <;> rw [h1]
  | _, seq p q, hp, M, hM => by
    simp only [capB, Bool.and_eq_true] at hp
    exact VB.seq (vb_cap p hp.1 M hM) (vb_cap q hp.2 M hM)
  | _, ifBlank i p q, hp, M, hM => by
    simp only [capB, Bool.and_eq_true] at hp
    intro ℓ hℓ
    obtain ⟨h1, h2⟩ := vb_cap p hp.1 M hM ℓ hℓ
    obtain ⟨h3, h4⟩ := vb_cap q hp.2 M hM ℓ hℓ
    refine ⟨?_, fun t => max_le (h2 t) (h4 t)⟩
    show max _ _ + 1 ≤ max _ _ + 1
    omega
  | _, ifBit i p q, hp, M, hM => by
    simp only [capB, Bool.and_eq_true] at hp
    intro ℓ hℓ
    obtain ⟨h1, h2⟩ := vb_cap p hp.1 M hM ℓ hℓ
    obtain ⟨h3, h4⟩ := vb_cap q hp.2 M hM ℓ hℓ
    refine ⟨?_, fun t => max_le (h2 t) (h4 t)⟩
    show max _ _ + 1 ≤ max _ _ + 1
    omega
  | k, loop i b, hp, M, hM => by
    have hb : capB b = true := hp
    intro ℓ hℓ
    have hinv : loopStepT i b (fun _ => M) ≤ fun _ => M :=
      (vb_cap b hb M hM _ (tailB_le i _)).2
    refine ⟨(timeBoundT_loop_le_of_inv i b hℓ hinv).trans ?_, lenBoundT_loop_le_of_inv i b hℓ hinv⟩
    have h1 := (vb_cap b hb M hM _ (tailB_le i (fun _ => M))).1
    have h2 : supB (fun _ : Fin k => M) ≤ M := supB_const_le M
    have h3 : ℓ i ≤ M := hℓ i
    show ℓ i * (2 * supB (fun _ => M) + 3 + timeBoundT b (tailB i fun _ => M) + 1) + 2 ≤
      M * (2 * M + 3 + capT b M + 1) + 2
    exact Nat.add_le_add_right (Nat.mul_le_mul h3 (by omega)) 2

/-! ### Conditionals, preserved and cleared tapes -/

variable {k : ℕ}

theorem VB.ifBlank (i : Fin k) {p q : XProg k} {a b c : Fin k → ℕ} {T U : ℕ} (hp : VB p a T b)
    (hq : VB q a U c) : VB (XProg.ifBlank i p q) a (max T U + 1) (fun t => max (b t) (c t)) :=
  fun ℓ hℓ => ⟨by
    show max _ _ + 1 ≤ _
    have := (hp ℓ hℓ).1; have := (hq ℓ hℓ).1; omega,
    fun t => max_le_max ((hp ℓ hℓ).2 t) ((hq ℓ hℓ).2 t)⟩

theorem VB.ifBit (i : Fin k) {p q : XProg k} {a b c : Fin k → ℕ} {T U : ℕ} (hp : VB p a T b)
    (hq : VB q a U c) : VB (XProg.ifBit i p q) a (max T U + 1) (fun t => max (b t) (c t)) :=
  fun ℓ hℓ => ⟨by
    show max _ _ + 1 ≤ _
    have := (hp ℓ hℓ).1; have := (hq ℓ hℓ).1; omega,
    fun t => max_le_max ((hp ℓ hℓ).2 t) ((hq ℓ hℓ).2 t)⟩

/-- A tape the program never writes keeps its bound. -/
theorem VB.preserve {p : XProg k} {a b : Fin k → ℕ} {T : ℕ} (h : VB p a T b) (t : Fin k)
    (ht : p.Preserves t) : VB p a T (Function.update b t (a t)) := fun ℓ hℓ => by
  refine ⟨(h ℓ hℓ).1, fun u => ?_⟩
  by_cases hu : u = t
  · subst hu
    rw [Function.update_self, lenBoundT_of_preserves p u ht ℓ]
    exact hℓ u
  · rw [Function.update_of_ne hu]; exact (h ℓ hℓ).2 u

/-- A primitive with any bound transformer above its own. -/
theorem VB.prim' (p : Prim k) {a b : Fin k → ℕ} {M : ℕ} (hM : ∀ i, a i ≤ M) (hb : p.lenT a ≤ b) :
    VB (prog (.prim p)) a (2 * (M + 1) + 3) b :=
  (VB.prim p hM).mono le_rfl le_rfl hb

/-- **Clearing a tape** sets its bound to `0`. -/
theorem VB.clear (t : Fin k) {a : Fin k → ℕ} {M : ℕ} (hM : ∀ i, a i ≤ M) :
    VB (prog (.prim (.clear t))) a (2 * (M + 1) + 3) (Function.update a t 0) :=
  VB.prim' (.clear t) hM le_rfl

/-! ### Loops along a family of bounds -/

/-- **A loop along a family of bounds**: from a bound `a ≤ B 0` whose counter is at most `N`, if
round `j < N` runs from `B j` (the counter lowered) to `B (j + 1)` within `T` steps, every
`B j` (`j ≤ N`) is at most `S` on every tape and below `Bout`, the loop takes at most
`N (2 S + T + 4) + 2` steps and ends below `Bout`. -/
theorem VB.loopFam (i : Fin k) (body : XProg k) (B : ℕ → Fin k → ℕ) {a Bout : Fin k → ℕ}
    {N T S : ℕ} (ha : a ≤ B 0) (hN : a i ≤ N)
    (hB : ∀ j < N, VB body (tailB i (B j)) T (B (j + 1)))
    (hS : ∀ j ≤ N, ∀ t, B j t ≤ S) (hout : ∀ j ≤ N, B j ≤ Bout) :
    VB (loop i body) a (N * (2 * S + 3 + T + 1) + 2) Bout := by
  intro ℓ hℓ
  have hli : ℓ i ≤ N := (hℓ i).trans hN
  have hit : ∀ j ≤ ℓ i, (loopStepT i body)^[j] ℓ ≤ B j := by
    intro j
    induction j with
    | zero => intro _; exact hℓ.trans ha
    | succ j ih =>
      intro hj
      rw [Function.iterate_succ_apply']
      exact (hB j (by omega) _ (tailB_mono i (ih (by omega)))).2
  refine ⟨(timeBoundT_loop_le i body ℓ (R := 2 * S + 3 + T) fun j hj => ?_).trans ?_,
    iterSupT_le fun j hj => (hit j hj).trans (hout j (hj.trans hli))⟩
  · have h1 := hit j hj.le
    have h2 : supB ((loopStepT i body)^[j] ℓ) ≤ S :=
      supB_le_of fun t => (h1 t).trans (hS j (by omega) t)
    have h3 := (hB j (by omega) _ (tailB_mono i h1)).1
    show 2 * supB _ + 3 + timeBoundT body _ ≤ _
    omega
  · exact Nat.add_le_add_right (Nat.mul_le_mul_right _ hli) 2

/-! ### Clearing a list of tapes -/

/-- Clear the tape `t` and the tapes `ts`. -/
def clearsP (t : Fin k) : List (Fin k) → Prog k
  | [] => .prim (.clear t)
  | u :: us => .seq (.prim (.clear t)) (clearsP u us)

theorem run_clearsP (t : Fin k) : ∀ (ts : List (Fin k)) (s : Store k),
    Prog.run (clearsP t ts) s = fun x => if x = t ∨ x ∈ ts then [] else s x
  | [], s => by
    funext x; simp only [clearsP, Prog.run_clear, Function.update_apply, List.not_mem_nil,
      or_false]
  | u :: us, s => by
    funext x
    simp only [clearsP, Prog.run_seq, Prog.run_clear, run_clearsP u us, Function.update_apply,
      List.mem_cons]
    by_cases h1 : x = t <;> by_cases h2 : x = u <;> simp [h1, h2]

theorem coinFree_clearsP (t : Fin k) : ∀ ts : List (Fin k), (clearsP t ts).CoinFree
  | [] => rfl
  | u :: us => by
    simpa [Prog.CoinFree, clearsP, Prog.coinFreeB] using coinFree_clearsP u us

theorem wf_clearsP (t : Fin k) : ∀ ts : List (Fin k), (clearsP t ts).WF
  | [] => trivial
  | u :: us => ⟨trivial, wf_clearsP u us⟩

/-- **Clearing tapes** sets their bounds to `0`. -/
theorem VB.clearsP (t : Fin k) : ∀ (ts : List (Fin k)) {a : Fin k → ℕ} {M : ℕ},
    (∀ i, a i ≤ M) →
    VB (prog (clearsP t ts)) a ((ts.length + 1) * (2 * (M + 1) + 3))
      (fun x => if x = t ∨ x ∈ ts then 0 else a x)
  | [], a, M, hM => by
    refine (VB.clear t hM).mono le_rfl (by simp) fun x => ?_
    simp only [Function.update_apply, List.not_mem_nil, or_false]; exact le_rfl
  | u :: us, a, M, hM => by
    have h1 := VB.clear t hM
    have hM' : ∀ i, Function.update a t 0 i ≤ M := fun i => by
      simp only [Function.update_apply]; split_ifs <;> [omega; exact hM i]
    have h2 := VB.clearsP u us hM'
    have h := VB.seq h1 h2
    refine h.mono le_rfl (by simp only [List.length_cons]; ring_nf; omega) fun x => ?_
    simp only [Function.update_apply, List.mem_cons]
    by_cases h1 : x = t <;> by_cases h2 : x = u <;> simp [h1, h2]

theorem progCapB_clearsP (t : Fin k) : ∀ ts : List (Fin k), progCapB (clearsP t ts) = true
  | [] => rfl
  | u :: us => by simp [clearsP, progCapB, primCapB, progCapB_clearsP u us]


/-! ### Decidable well-formedness of frame-free programs -/

/-- `p` never writes tape `i` (frames are not inspected: `false`). -/
def xPresB {k : ℕ} (i : Fin k) : XProg k → Bool
  | prog p => p.preservesB i
  | frame _ _ => false
  | seq p q | ifBlank _ p q | ifBit _ p q => xPresB i p && xPresB i q
  | loop j b => j != i && xPresB i b

theorem preserves_of_xPresB {i : Fin k} : ∀ {p : XProg k}, xPresB i p = true → p.Preserves i
  | prog _, h => Prog.preserves_of_preservesB h
  | frame _ _, h => by simp [xPresB] at h
  | seq p q, h | ifBlank _ p q, h | ifBit _ p q, h => by
    simp only [xPresB, Bool.and_eq_true] at h
    exact ⟨preserves_of_xPresB h.1, preserves_of_xPresB h.2⟩
  | loop j b, h => by
    simp only [xPresB, Bool.and_eq_true, bne_iff_ne] at h
    exact ⟨h.1, preserves_of_xPresB h.2⟩

/-- Every loop body leaves its counter alone (frames are not inspected: `false`). -/
def xWfB {k : ℕ} : XProg k → Bool
  | prog p => p.wfB
  | frame _ _ => false
  | seq p q | ifBlank _ p q | ifBit _ p q => xWfB p && xWfB q
  | loop i b => xWfB b && xPresB i b

theorem wf_of_xWfB : ∀ {p : XProg k}, xWfB p = true → p.WF
  | prog _, h => Prog.wf_of_wfB h
  | frame _ _, h => by simp [xWfB] at h
  | seq p q, h | ifBlank _ p q, h | ifBit _ p q, h => by
    simp only [xWfB, Bool.and_eq_true] at h
    exact ⟨wf_of_xWfB h.1, wf_of_xWfB h.2⟩
  | loop i b, h => by
    simp only [xWfB, Bool.and_eq_true] at h
    exact ⟨wf_of_xWfB h.1, preserves_of_xPresB h.2⟩

/-! ### Closed-form times of capped programs -/

/-- The coefficient of the time of a plain capped program. -/
def progCapC {k : ℕ} : Prog k → ℕ
  | .prim _ | .coin _ => 7
  | .seq p q | .ifBlank _ p q | .ifBit _ p q => progCapC p + progCapC q + 1
  | .loop _ b => progCapC b + 6

/-- The degree of the time of a plain capped program. -/
def progCapD {k : ℕ} : Prog k → ℕ
  | .prim _ | .coin _ => 1
  | .seq p q | .ifBlank _ p q | .ifBit _ p q => max (progCapD p) (progCapD q)
  | .loop _ b => max (progCapD b) 1 + 1

theorem one_le_progCapD {k : ℕ} : ∀ p : Prog k, 1 ≤ progCapD p
  | .prim _ | .coin _ => le_rfl
  | .seq p _ | .ifBlank _ p _ | .ifBit _ p _ => (one_le_progCapD p).trans (le_max_left _ _)
  | .loop _ _ => by simp [progCapD]

theorem pow_le_pow_of_le' {M a b : ℕ} (h : a ≤ b) : (M + 1) ^ a ≤ (M + 1) ^ b :=
  Nat.pow_le_pow_right (Nat.succ_pos M) h

theorem progCapT_le {k : ℕ} (M : ℕ) : ∀ p : Prog k,
    progCapT p M ≤ progCapC p * (M + 1) ^ progCapD p
  | .prim _ => by simp only [progCapT, progCapC, progCapD, pow_one]; omega
  | .coin _ => by simp only [progCapT, progCapC, progCapD, pow_one]; omega
  | .seq p q => by
    have h1 := progCapT_le M p
    have h2 := progCapT_le M q
    have e1 := pow_le_pow_of_le' (M := M) (le_max_left (progCapD p) (progCapD q))
    have e2 := pow_le_pow_of_le' (M := M) (le_max_right (progCapD p) (progCapD q))
    simp only [progCapT, progCapC, progCapD]
    nlinarith [Nat.one_le_pow (max (progCapD p) (progCapD q)) (M + 1) (Nat.succ_pos M)]
  | .ifBlank _ p q | .ifBit _ p q => by
    have h1 := progCapT_le M p
    have h2 := progCapT_le M q
    have e1 := pow_le_pow_of_le' (M := M) (le_max_left (progCapD p) (progCapD q))
    have e2 := pow_le_pow_of_le' (M := M) (le_max_right (progCapD p) (progCapD q))
    have e3 := Nat.one_le_pow (max (progCapD p) (progCapD q)) (M + 1) (Nat.succ_pos M)
    simp only [progCapT, progCapC, progCapD]
    have : max (progCapT p M) (progCapT q M) ≤ progCapT p M + progCapT q M := max_le_add_of_nonneg
      (Nat.zero_le _) (Nat.zero_le _)
    nlinarith
  | .loop _ b => by
    have h1 := progCapT_le M b
    set d := progCapD b
    set D := max d 1 + 1
    have e1 : (M + 1) ^ d * (M + 1) ≤ (M + 1) ^ D := by
      rw [← pow_succ]; exact pow_le_pow_of_le' (by omega)
    have e2 : (M + 1) * (M + 1) ≤ (M + 1) ^ D := by
      rw [← pow_two]; exact pow_le_pow_of_le' (by omega)
    have e3 : M + 1 ≤ (M + 1) ^ D := by
      calc M + 1 = (M + 1) ^ 1 := (pow_one _).symm
        _ ≤ _ := pow_le_pow_of_le' (by omega)
    have e4 := Nat.one_le_pow D (M + 1) (Nat.succ_pos M)
    show M * (2 * M + 3 + progCapT b M + 1) + 2 ≤ (progCapC b + 6) * (M + 1) ^ D
    nlinarith

/-- The coefficient of the time of a capped framed program. -/
def capC : {k : ℕ} → XProg k → ℕ
  | _, prog p => progCapC p
  | _, frame _ p => capC p
  | _, seq p q | _, ifBlank _ p q | _, ifBit _ p q => capC p + capC q + 1
  | _, loop _ b => capC b + 6

/-- The degree of the time of a capped framed program. -/
def capD : {k : ℕ} → XProg k → ℕ
  | _, prog p => progCapD p
  | _, frame _ p => capD p
  | _, seq p q | _, ifBlank _ p q | _, ifBit _ p q => max (capD p) (capD q)
  | _, loop _ b => max (capD b) 1 + 1

/-- **The time of a capped program in closed form**: `capT p M ≤ capC p · (M + 1) ^ capD p`. -/
theorem capT_le (M : ℕ) : ∀ {k : ℕ} (p : XProg k), capT p M ≤ capC p * (M + 1) ^ capD p
  | _, prog p => progCapT_le M p
  | _, frame _ p => capT_le M p
  | _, seq p q => by
    have h1 := capT_le M p
    have h2 := capT_le M q
    have e1 := pow_le_pow_of_le' (M := M) (le_max_left (capD p) (capD q))
    have e2 := pow_le_pow_of_le' (M := M) (le_max_right (capD p) (capD q))
    simp only [capT, capC, capD]
    nlinarith [Nat.one_le_pow (max (capD p) (capD q)) (M + 1) (Nat.succ_pos M)]
  | _, ifBlank _ p q | _, ifBit _ p q => by
    have h1 := capT_le M p
    have h2 := capT_le M q
    have e1 := pow_le_pow_of_le' (M := M) (le_max_left (capD p) (capD q))
    have e2 := pow_le_pow_of_le' (M := M) (le_max_right (capD p) (capD q))
    have e3 := Nat.one_le_pow (max (capD p) (capD q)) (M + 1) (Nat.succ_pos M)
    simp only [capT, capC, capD]
    have : max (capT p M) (capT q M) ≤ capT p M + capT q M := max_le_add_of_nonneg
      (Nat.zero_le _) (Nat.zero_le _)
    nlinarith
  | _, loop _ b => by
    have h1 := capT_le M b
    set d := capD b
    set D := max d 1 + 1
    have e1 : (M + 1) ^ d * (M + 1) ≤ (M + 1) ^ D := by
      rw [← pow_succ]; exact pow_le_pow_of_le' (by omega)
    have e2 : (M + 1) * (M + 1) ≤ (M + 1) ^ D := by
      rw [← pow_two]; exact pow_le_pow_of_le' (by omega)
    have e3 : M + 1 ≤ (M + 1) ^ D := by
      calc M + 1 = (M + 1) ^ 1 := (pow_one _).symm
        _ ≤ _ := pow_le_pow_of_le' (by omega)
    have e4 := Nat.one_le_pow D (M + 1) (Nat.succ_pos M)
    show M * (2 * M + 3 + capT b M + 1) + 2 ≤ (capC b + 6) * (M + 1) ^ D
    nlinarith

/-- A sequence of plain programs is the plain sequence. -/
theorem VB.progSeq {p q : Prog k} {a b c : Fin k → ℕ} {T U : ℕ} (hp : VB (prog p) a T b)
    (hq : VB (prog q) b U c) : VB (prog (.seq p q)) a (T + U) c :=
  VB.seq (p := prog p) (q := prog q) hp hq

/-- A plain program with a uniform bound. -/
theorem VB.ofUBP {p : Prog k} {M T M' : ℕ} (h : Prog.UBP p M T M') :
    VB (prog p) (fun _ => M) T (fun _ => M') := fun ℓ hℓ => ⟨(h ℓ hℓ).1, fun i => (h ℓ hℓ).2 i⟩


/-! ### Appending a frame, writing a constant word -/

/-- The time of `frameApP` with a cap `M` on every tape and a source of at most `N` bits. -/
def frameApT (N M : ℕ) : ℕ := 4 * (2 * (M + 1) + 3) + (N * (2 * M + 3 + 3 * (2 * (M + 1) + 3) + 1) + 2)

/-- **The bounds of `frameApP`**: the target grows by `2 |a| + 1`, the counter ends below `|a|`. -/
theorem VB.frameApP {r a S c : Fin k} (hra : r ≠ a) (hrS : r ≠ S) (hrc : r ≠ c) (haS : a ≠ S)
    (hac : a ≠ c) (hSc : S ≠ c) {A : Fin k → ℕ} {M : ℕ} (hM : ∀ t, A t ≤ M)
    (hr : A r + 2 * A a + 1 ≤ M) :
    VB (frameApP r a S c) A (frameApT (A a) M)
      (Function.update (Function.update A r (A r + 2 * A a + 1)) c (A a)) := by
  have hMa := hM a
  have hMr := hM r
  have hA1 : ∀ t, Function.update A S (A a) t ≤ M := fun t => by
    simp only [Function.update_apply]; split_ifs <;> simp_all
  have hA2 : ∀ t, Function.update (Function.update A S (A a)) c (A a) t ≤ M := fun t => by
    have := hA1 t
    simp only [Function.update_apply] at this ⊢; split_ifs at this ⊢ <;> simp_all
  have h1 := VB.prim (.copy S a) hM
  have h2 := VB.prim' (.copy c a) hA1 (b := Function.update (Function.update A S (A a)) c (A a))
    (fun t => by simp only [Prim.lenT, Function.update_apply]; split_ifs <;> simp_all)
  let B : ℕ → Fin k → ℕ := fun i =>
    Function.update (Function.update (Function.update A S (A a)) c (A a)) r (A r + 2 * i)
  have hB : ∀ i ≤ A a, ∀ t, B i t ≤ M := fun i hi t => by
    have := hM t
    simp only [B, Function.update_apply]; split_ifs <;> omega
  have hbody : ∀ i < A a, VB (XProg.seq (prog (.prim (.snoc r true)))
      (XProg.seq (prog (.prim (.snocHead r S))) (prog (.prim (.tail S))))) (tailB c (B i))
      (3 * (2 * (M + 1) + 3)) (B (i + 1)) := by
    intro i hi
    have hT : ∀ t, tailB c (B i) t ≤ M := fun t => (tailB_le c (B i) t).trans (hB i hi.le t)
    have g1 := VB.prim (.snoc r true) hT
    have hT1 : ∀ t, Prim.lenT (.snoc r true) (tailB c (B i)) t ≤ M := fun t => by
      have := hM t
      simp only [Prim.lenT, Function.update_apply, tailB, B]
      split_ifs <;> simp_all <;> omega
    have g2 := VB.prim (.snocHead r S) hT1
    have hT2 : ∀ t, Prim.lenT (.snocHead r S) (Prim.lenT (.snoc r true) (tailB c (B i))) t ≤ M :=
      fun t => by
        have := hM t
        simp only [Prim.lenT, Function.update_apply, tailB, B]
        split_ifs <;> simp_all <;> omega
    have g3 := VB.prim (.tail S) hT2
    refine (VB.seq g1 (VB.seq g2 g3)).mono le_rfl (by omega) fun t => ?_
    simp only [Prim.lenT, Function.update_apply, tailB, B]
    split_ifs <;> simp_all <;> omega
  have h3 := VB.loopFam c _ B (a := Function.update (Function.update A S (A a)) c (A a))
    (Bout := B (A a)) (N := A a) (S := M)
    (by intro t; simp only [B, Function.update_apply]; split_ifs <;> simp_all)
    (by simp) hbody hB (fun i hi t => by
      simp only [B, Function.update_apply]; split_ifs <;> omega)
  have hB' : ∀ t, B (A a) t ≤ M := hB (A a) le_rfl
  have h4 := VB.prim (.snoc r false) hB'
  have hB'' : ∀ t, Prim.lenT (.snoc r false) (B (A a)) t ≤ M := fun t => by
    have := hM t
    simp only [Prim.lenT, Function.update_apply, B]; split_ifs <;> simp_all <;> omega
  have h5 := VB.prim (.clear S) hB''
  have h := VB.seq h1 (VB.seq (VB.seq h2 h3) (VB.seq h4 h5))
  refine h.mono le_rfl (le_of_eq (by simp only [frameApT]; ring)) fun t => ?_
  simp only [Prim.lenT, Function.update_apply, B]
  split_ifs <;> simp_all

/-- **Writing a constant word** `w` on tape `o` from tapes at most `M`. -/
theorem VB.putW (o : Fin k) (w : List Bool) {A : Fin k → ℕ} {M : ℕ} (hM : ∀ t, A t ≤ M) :
    VB (prog (Prog.putW o w)) A ((w.length + 1) * (2 * (M + (w.length + 1)) + 5))
      (Function.update A o w.length) := fun ℓ hℓ => by
  refine ⟨?_, ?_⟩
  · have := Prog.timeBoundT_le_pcount (Prog.putW o w) (Prog.loopFree_putW o w) ℓ
      (fun t => (hℓ t).trans (hM t))
    rwa [Prog.pcount_putW] at this
  · show Prog.lenBoundT (Prog.putW o w) ℓ ≤ _
    rw [Prog.lenBoundT_putW]
    exact update_le_update hℓ o le_rfl

end XProg

end SigabaNeo.Tape
