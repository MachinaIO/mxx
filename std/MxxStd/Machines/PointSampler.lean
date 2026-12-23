import MxxStd.Machines.RejectSample
import MxxStd.Machines.Prog.FrameSize

/-!
# Sampling a list of points by rejection, on tapes

`samplerX cnt m b c : XProg 18` writes, from blank tapes, on tape `0` the concatenation of the
frames of `cnt` independent points, each drawn by `m` attempts of a uniform `b`-bit number, the
first attempt `≤ c` being kept (`0` if none is); every other tape ends blank. Each point is
written as `Nat.bits` of its value (least significant bit first).

Layout: tape `0` the output, `1` the point counter, `2` the loop counter, `3`, `4` the scratch of
`frameApP`, and the tapes `5, …, 17` the tapes of the one-point sampler `Reject.pointP`
(`ePt j = j + 5`), whose templates (`b` zeros and the threshold `c` in `b` bits) are written once.

## Main results

* `law_samplerX`: the law of the sampler: `catPow` of the law of one framed point.
* `vb_samplerX`: its time and per-tape bounds, in closed form (`samplerT`).
-/

namespace SigabaNeo.Tape.Reject

open Cslib Cslib.Probability SigabaNeo.Encode Prog XProg
open scoped Prog

/-! ### Layout -/

/-- The tapes of the one-point sampler inside the sampler. -/
def ePt : Fin 13 ↪ Fin 18 :=
  ⟨fun j => ⟨j.val + 5, by omega⟩, fun a b h => by
    simpa [Fin.ext_iff] using h⟩

@[simp] theorem ePt_val (j : Fin 13) : (ePt j).val = j.val + 5 := rfl

theorem embedF_ePt {α : Type} (f : Fin 18 → α) (g : Fin 13 → α) :
    embedF ePt f g = fun l => if h : 5 ≤ l.val then g ⟨l.val - 5, by omega⟩ else f l := by
  funext l
  rcases embedF_cases ePt f g l with ⟨hn, h⟩ | ⟨j, rfl, h⟩
  · rw [h]
    by_cases h5 : 5 ≤ l.val
    · exfalso
      have hl : ePt ⟨l.val - 5, by omega⟩ = l := by
        ext; simp only [ePt_val]; omega
      rw [← hl, partialInv_self] at hn
      exact absurd hn (by simp)
    · simp [h5]
  · rw [h]
    have h5 : 5 ≤ (ePt j).val := by simp
    simp only [h5, dite_true]
    congr 1

/-- One round: sample a point on the point tapes, append its frame to tape `0`, clear the point
and the flag. -/
def roundX (m : ℕ) : XProg 18 :=
  .seq (.frame ePt (pointP m)) (.seq (frameApP 0 5 3 4) (.prog (clearsP 5 [6])))

/-- **The sampler**: write the templates, run `cnt` rounds, clear the templates. -/
def samplerX (cnt m b c : ℕ) : XProg 18 :=
  .seq (natP 9 2 b) (.seq (.prog (putW 10 (msbBits b c)))
    (.seq (withCount 1 2 cnt (forN 2 1 (roundX m))) (.prog (clearsP 9 [10]))))

/-! ### The law -/

/-- The round's invariant: the point tapes hold the templates `zb`, `cn` and are otherwise blank,
and the scratch of `frameApP` is blank. -/
def RoundInv (zb cn : List Bool) (s : Store 18) : Prop :=
  (∀ j, s (ePt j) = attSt zb cn false [] j) ∧ s 3 = [] ∧ s 4 = []

/-- The law of one framed point: `m` attempts of `b` bits, the first one `≤ c` kept. -/
noncomputable def pointLaw (m b c : ℕ) : PMF (List Bool) :=
  (ProbComp.eval (OracleComp.replicate m (ProbComp.uniform (Fin (2 ^ b))))).map
    fun vs => Turing.MultiTapeTM.frame (firstLE c vs).bits

theorem roundInv_update {zb cn : List Bool} {s : Store 18} (h : RoundInv zb cn s) (t : Fin 18)
    (ht : t.val < 3) (w : List Bool) : RoundInv zb cn (Function.update s t w) := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨fun j => ?_, ?_, ?_⟩
  · rw [Function.update_of_ne (by intro e; rw [← e] at ht; simp at ht; omega)]; exact h1 j
  · rw [Function.update_of_ne (by intro e; subst e; simp at ht)]; exact h2
  · rw [Function.update_of_ne (by intro e; subst e; simp at ht)]; exact h3

theorem law_roundTail (t : Store 18) (h3 : t 3 = []) (h4 : t 4 = []) :
    (XProg.seq (frameApP 0 5 3 4) (.prog (clearsP 5 [6]))).law t =
      PMF.pure (fun x => if x = 5 ∨ x ∈ [(6 : Fin 18)] then []
        else Function.update t 0 (t 0 ++ Turing.MultiTapeTM.frame (t 5)) x) := by
  rw [XProg.law_seq, law_frameApP (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) t h3 h4, PMF.pure_bind, law_prog, law_eq_run_of_coinFree _ (coinFree_clearsP _ _),
    run_clearsP]

/-- **One round appends one framed point.** -/
theorem appendLaw_roundX (m : ℕ) (zb cn : List Bool) (hc : cn.length = zb.length) :
    AppendLaw (roundX m) 0 (RoundInv zb cn) (pointLaw m zb.length (ofMSB cn)) := by
  intro s hs
  obtain ⟨h1, h2, h3⟩ := hs
  have hpt : (fun j => s (ePt j)) = attSt zb cn false [] := funext h1
  rw [roundX, XProg.law_seq, XProg.law_frame, hpt, law_pointP zb cn hc m, PMF.map_comp,
    PMF.bind_map, pointLaw, PMF.map_comp, ← PMF.bind_pure_comp]
  congr 1
  funext vs
  simp only [Function.comp_apply]
  rw [law_roundTail _ (by rw [embedF_ePt]; simpa using h2) (by rw [embedF_ePt]; simpa using h3)]
  congr 1
  have e : ∀ j : Fin 13, s (ePt j) = attSt zb cn false [] j := h1
  funext x
  obtain ⟨x, hx⟩ := x
  rw [embedF_ePt]
  have e5 : s 5 = [] := e 0
  have e6 : s 6 = [] := e 1
  have e7 : s 7 = [] := e 2
  have e8 : s 8 = [] := e 3
  have e9 : s 9 = zb := e 4
  have e10 : s 10 = cn := e 5
  have e11 : s 11 = [] := e 6
  have e12 : s 12 = [] := e 7
  have e13 : s 13 = [] := e 8
  have e14 : s 14 = [] := e 9
  have e15 : s 15 = [] := e 10
  have e16 : s 16 = [] := e 11
  have e17 : s 17 = [] := e 12
  interval_cases x <;> simp [Function.update_apply, attSt, outSt, Fin.ext_iff, e5, e6, e7, e8,
    e9, e10, e11, e12, e13, e14, e15, e16, e17, h2, h3]

/-- **The law of the sampler**: from blank tapes, tape `0` gets `cnt` independent framed points,
every other tape ends blank. -/
theorem law_samplerX (cnt m b c : ℕ) (hc : c < 2 ^ b) :
    (samplerX cnt m b c).law (fun _ => []) =
      (catPow (pointLaw m b c) cnt).map fun u => Function.update (fun _ => []) 0 u := by
  set zb := List.replicate b false
  set cn := msbBits b c
  have hzb : zb.length = b := List.length_replicate
  have hcn : cn.length = zb.length := by rw [hzb]; exact length_msbBits b c
  have hofc : ofMSB cn = c := by rw [ofMSB_msbBits, Nat.mod_eq_of_lt hc]
  have hround := appendLaw_roundX m zb cn hcn
  rw [hzb, hofc] at hround
  have hfor := AppendLaw.forN (t := (1 : Fin 18)) (n := cnt) hround
    (fun s w hs => roundInv_update hs 0 (by decide) w)
    (fun s w hs => roundInv_update hs 2 (by decide) w) (by decide)
  have hwc := AppendLaw.withCount (t := (1 : Fin 18)) (c := (2 : Fin 18)) hfor
    (fun s w hs => roundInv_update hs 1 (by decide) w) (by decide) (by decide)
  let s₁ : Store 18 := Function.update (Function.update (fun _ => []) 9 zb) 10 cn
  have hs₁ : RoundInv zb cn s₁ ∧ s₁ 1 = [] ∧ s₁ 2 = [] := by
    refine ⟨⟨fun j => ?_, rfl, rfl⟩, rfl, rfl⟩
    fin_cases j <;> rfl
  rw [samplerX, XProg.law_seq, law_natP (by decide) b _ rfl, PMF.pure_bind, XProg.law_seq,
    law_prog, law_eq_run_of_coinFree _ (coinFree_putW _ _), run_putW, PMF.pure_bind,
    XProg.law_seq, hwc s₁ hs₁, PMF.bind_map, ← PMF.bind_pure_comp]
  congr 1
  funext u
  simp only [Function.comp_apply]
  rw [law_prog, law_eq_run_of_coinFree _ (coinFree_clearsP _ _), run_clearsP]
  congr 1
  funext x
  fin_cases x <;> simp [s₁, Function.update_apply]

/-! ### Time and bounds -/

/-- The growth of tape `0` per round. -/
def gS (b : ℕ) : ℕ := 6 * (b + 1) + 1

/-- A cap on every tape during the sampler. -/
def supS (cnt b : ℕ) : ℕ := cnt * gS b + 3 * (b + 1) + cnt + b + 1

/-- The time of one round. -/
def roundT (m b S : ℕ) : ℕ :=
  m * attempt.capT (b + 1) + (2 * (b + 1 + 1) + 3) + convT (b + 1) + frameApT (3 * (b + 1)) S +
    ([(6 : Fin 18)].length + 1) * (2 * (S + 1) + 3)

/-- The bounds before round `j`. -/
def BS (cnt b j : ℕ) : Fin 18 → ℕ := fun t =>
  if t = 0 then j * gS b else if t = 1 ∨ t = 2 then cnt else if t = 9 ∨ t = 10 then b
  else if t = 4 then 3 * (b + 1) else 0

theorem BS_le (cnt b j : ℕ) (hj : j ≤ cnt) (t : Fin 18) : BS cnt b j t ≤ supS cnt b := by
  have := Nat.mul_le_mul_right (gS b) hj
  simp only [BS, supS]; split_ifs <;> omega

/-- **One round's bounds.** -/
theorem vb_roundX (cnt m b j : ℕ) (hj : j < cnt) :
    VB (roundX m) (tailB 2 (BS cnt b j)) (roundT m b (supS cnt b)) (BS cnt b (j + 1)) := by
  have hpt := vb_pointP m (M := b + 1) (a := fun i => tailB 2 (BS cnt b j) (ePt i)) (by omega)
    (fun i => by
      fin_cases i <;> simp (config := {decide := true}) [BS, tailB, Function.update_apply])
  have h1 := VB.frame ePt hpt
  let A' : Fin 18 → ℕ := fun t =>
    if t = 0 then j * gS b else if t = 1 ∨ t = 2 then cnt else if t = 9 ∨ t = 10 then b
    else if t = 4 ∨ t = 5 ∨ t = 6 then 3 * (b + 1) else 0
  have hle : embedF ePt (tailB 2 (BS cnt b j))
      (ptOut (fun i => tailB 2 (BS cnt b j) (ePt i)) (b + 1)) ≤ A' := by
    intro t
    rw [embedF_ePt]
    fin_cases t <;> simp (config := {decide := true}) [ptOut, BS, tailB, A', Function.update_apply]
  have hjg := Nat.mul_le_mul_right (gS b) (Nat.succ_le_of_lt hj)
  have hA : ∀ t, A' t ≤ supS cnt b := fun t => by
    simp only [A', supS]; split_ifs <;> simp only [gS] at hjg ⊢ <;> nlinarith
  have h2 := VB.frameApP (r := 0) (a := 5) (S := 3) (c := 4) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) hA (by simp only [A', gS, supS] at hjg ⊢; simp; nlinarith)
  have hA2 : ∀ t, Function.update (Function.update A' 0 (A' 0 + 2 * A' 5 + 1)) 4 (A' 5) t ≤
      supS cnt b := fun t => by
    simp only [Function.update_apply]
    split_ifs
    · exact hA 5
    · simp only [A', gS, supS] at hjg ⊢; simp; nlinarith
    · exact hA t
  have h3 := VB.clearsP (5 : Fin 18) [6] hA2
  refine (VB.seq (h1.mono le_rfl le_rfl hle) (VB.seq h2 h3)).mono le_rfl ?_ ?_
  · simp only [roundT, A']; simp; omega
  · intro t
    fin_cases t <;> simp [BS, A', Function.update_apply, gS] <;> ring_nf <;> omega

/-- The time of the sampler. -/
def samplerT (cnt m b : ℕ) : ℕ :=
  (2 * b + 1) * (4 * supS cnt b + 12) +
    (b + 1) * (2 * (supS cnt b + (b + 1)) + 5) +
    ((2 * cnt + 1) * (4 * supS cnt b + 12) +
      ((2 * (supS cnt b + 1) + 3) +
        (cnt * (2 * supS cnt b + 3 + roundT m b (supS cnt b) + 1) + 2)) +
      (2 * (supS cnt b + 1) + 3)) +
    ([(10 : Fin 18)].length + 1) * (2 * (supS cnt b + 1) + 3)

/-- **The time and bounds of the sampler** from blank tapes: every tape stays below
`supS cnt b`. -/
theorem vb_samplerX (cnt m b c : ℕ) :
    VB (samplerX cnt m b c) (fun _ => 0) (samplerT cnt m b) (fun _ => supS cnt b) := by
  have hbS : b ≤ supS cnt b := by simp only [supS]; omega
  have hcS : cnt ≤ supS cnt b := by simp only [supS]; omega
  have h0 : ∀ i : Fin 18, (fun _ => 0 : Fin 18 → ℕ) i ≤ supS cnt b := fun _ => Nat.zero_le _
  have v1 := VB.natP (t := (9 : Fin 18)) (c := 2) (by decide) b h0 hbS
  let A1 : Fin 18 → ℕ := fun t => if t = 9 ∨ t = 2 then b else 0
  have e1 : natB (9 : Fin 18) 2 b (fun _ => 0) ≤ A1 := by
    intro t; fin_cases t <;> simp (config := {decide := true}) [natB, A1]
  have hA1 : ∀ t, A1 t ≤ supS cnt b := fun t => by simp only [A1]; split_ifs <;> omega
  have v2 := VB.putW (10 : Fin 18) (msbBits b c) hA1
  rw [length_msbBits] at v2
  let A2 : Fin 18 → ℕ := fun t => if t = 9 ∨ t = 2 ∨ t = 10 then b else 0
  have e2 : Function.update A1 10 b ≤ A2 := by
    intro t; fin_cases t <;> simp (config := {decide := true}) [A1, A2, Function.update_apply]
  have hA2 : ∀ t, A2 t ≤ supS cnt b := fun t => by simp only [A2]; split_ifs <;> omega
  have v3 := VB.natP (t := (1 : Fin 18)) (c := 2) (by decide) cnt hA2 hcS
  have hA3 : ∀ t, natB (1 : Fin 18) 2 cnt A2 t ≤ supS cnt b := fun t => by
    simp only [natB, A2]; split_ifs <;> omega
  have v4 := VB.prim' (.copy (2 : Fin 18) 1) hA3 (b := BS cnt b 0) (by
    intro t; fin_cases t <;> simp (config := {decide := true}) [natB, A2, BS, Prim.lenT,
      Function.update_apply])
  have v5 := VB.loopFam 2 (roundX m) (BS cnt b) (a := BS cnt b 0) (N := cnt) (S := supS cnt b)
    (Bout := BS cnt b cnt) le_rfl (by simp [BS]) (fun j hj => vb_roundX cnt m b j hj)
    (fun j hj t => BS_le cnt b j hj t) (fun j hj t => by
      have := Nat.mul_le_mul_right (gS b) hj
      simp only [BS]; split_ifs <;> omega)
  have hB : ∀ t, BS cnt b cnt t ≤ supS cnt b := BS_le cnt b cnt le_rfl
  have v6 := VB.clear (1 : Fin 18) hB
  have hB' : ∀ t, Function.update (BS cnt b cnt) 1 0 t ≤ supS cnt b := fun t => by
    simp only [Function.update_apply]; split_ifs <;> [omega; exact hB t]
  have v7 := VB.clearsP (9 : Fin 18) [10] hB'
  have v := VB.seq (v1.mono le_rfl le_rfl e1) (VB.seq (v2.mono le_rfl le_rfl e2)
    (VB.seq (VB.seq v3 (VB.seq (VB.seq v4 v5) v6)) v7))
  refine v.mono le_rfl (le_of_eq (by simp only [samplerT]; ring)) fun t => ?_
  simp only
  split_ifs
  · exact Nat.zero_le _
  · exact hB' t

/-- **The time of the sampler** from blank tapes. -/
theorem timeBoundT_samplerX (cnt m b c : ℕ) :
    timeBoundT (samplerX cnt m b c) (fun _ => 0) ≤ samplerT cnt m b :=
  (vb_samplerX cnt m b c (fun _ => 0) le_rfl).1

/-- The sampler is well formed. -/
theorem wf_samplerX (cnt m b c : ℕ) : (samplerX cnt m b c).WF := by
  have hr : (roundX m).WF :=
    ⟨wf_pointP m, wf_frameApP (by decide) (by decide), wf_clearsP _ _⟩
  have hp : (roundX m).Preserves 2 :=
    ⟨fun j hj => absurd hj (by intro h; have := congrArg Fin.val h; simp at this),
      preserves_of_xPresB (by decide), Prog.preserves_of_preservesB (by decide)⟩
  exact ⟨wf_natP (by decide) b, wf_putW _ _,
    wf_withCount (by decide) (wf_forN hr hp), wf_clearsP _ _⟩

theorem supS_le (cnt b : ℕ) : supS cnt b ≤ 8 * ((cnt + 1) * (b + 2)) := by
  simp only [supS, gS]; nlinarith

theorem frameApT_le (N M : ℕ) : frameApT N M ≤ (N + 1) * (8 * M + 30) := by
  simp only [frameApT]; nlinarith

/-- **The time of the sampler in closed form**: `O(cnt · (m + cnt) · b²)`. -/
theorem samplerT_le (cnt m b : ℕ) :
    samplerT cnt m b ≤ 4000 * ((cnt + 1) * (m + cnt + 1) * (b + 2) ^ 2) := by
  have hS := supS_le cnt b
  have hA := capT_attempt_le (b + 1)
  have hV := convT_le (b + 1)
  have hF := frameApT_le (3 * (b + 1)) (supS cnt b)
  simp only [samplerT, roundT, List.length_cons, List.length_nil]
  generalize supS cnt b = S at hS hF
  generalize attempt.capT (b + 1) = A at hA
  generalize frameApT (3 * (b + 1)) S = F at hF
  generalize convT (b + 1) = V at hV
  set X := cnt + 1
  set Z := b + 2
  set Y := m + cnt + 1
  have hX : cnt ≤ X := by omega
  have hXY : X ≤ Y := by omega
  have hbZ : b + 2 ≤ Z := le_rfl
  have hF' : F ≤ 3 * Z * (64 * (X * Z) + 30) := by
    refine hF.trans ?_
    have : 3 * (b + 1) + 1 ≤ 3 * Z := by omega
    exact Nat.mul_le_mul this (by omega)
  have hRm : m * A ≤ Y * (219 * Z ^ 2) := Nat.mul_le_mul (by omega) hA
  have q1 : cnt * (m * A) ≤ X * (Y * (219 * Z ^ 2)) := Nat.mul_le_mul hX hRm
  have q2 : cnt * F ≤ X * (3 * Z * (64 * (X * Z) + 30)) := Nat.mul_le_mul hX hF'
  have q3 : cnt * V ≤ X * (200 * Z ^ 2) := Nat.mul_le_mul hX hV
  have q4 : cnt * S ≤ X * (8 * (X * Z)) := Nat.mul_le_mul hX hS
  have q5 : (2 * b + 1) * (4 * S + 12) ≤ (2 * Z) * (32 * (X * Z) + 12) :=
    Nat.mul_le_mul (by omega) (by omega)
  have q6 : (b + 1) * (2 * (S + (b + 1)) + 5) ≤ Z * (16 * (X * Z) + 2 * Z + 5) :=
    Nat.mul_le_mul (by omega) (by omega)
  have q7 : (2 * cnt + 1) * (4 * S + 12) ≤ (2 * X) * (32 * (X * Z) + 12) :=
    Nat.mul_le_mul (by omega) (by omega)
  have q8 : cnt * (2 * Z + 3) ≤ X * (2 * Z + 3) := Nat.mul_le_mul hX le_rfl
  have hX1 : 1 ≤ X := by omega
  have hZ1 : 1 ≤ Z := by omega
  have hY1 : 1 ≤ Y := by omega
  have r1 : X * X * Z * Z ≤ X * Y * Z * Z := by
    have := Nat.mul_le_mul_left X hXY
    have := Nat.mul_le_mul_right (Z * Z) this
    simpa [Nat.mul_assoc] using this
  have r2 : X * Z ≤ X * Y * Z * Z := by
    have : 1 * 1 ≤ Y * Z := Nat.mul_le_mul hY1 hZ1
    have := Nat.mul_le_mul_left (X * Z) this
    calc X * Z = X * Z * (1 * 1) := by ring
      _ ≤ X * Z * (Y * Z) := this
      _ = X * Y * Z * Z := by ring
  have r3 : Z * Z ≤ X * Y * Z * Z := by
    have : 1 * 1 ≤ X * Y := Nat.mul_le_mul hX1 hY1
    have := Nat.mul_le_mul_right (Z * Z) this
    calc Z * Z = 1 * 1 * (Z * Z) := by ring
      _ ≤ X * Y * (Z * Z) := this
      _ = X * Y * Z * Z := by ring
  have r4 : X ≤ X * Y * Z * Z := by
    have : 1 * 1 * 1 ≤ Y * Z * Z := Nat.mul_le_mul (Nat.mul_le_mul hY1 hZ1) hZ1
    have := Nat.mul_le_mul_left X this
    calc X = X * (1 * 1 * 1) := by ring
      _ ≤ X * (Y * Z * Z) := this
      _ = X * Y * Z * Z := by ring
  have r5 : Z ≤ X * Y * Z * Z := le_trans (by nlinarith) r3
  have r6 : 1 ≤ X * Y * Z * Z := le_trans hZ1 r5
  have r7 : X * Z * Z ≤ X * Y * Z * Z := by
    have := Nat.mul_le_mul_right (Z * Z) (Nat.mul_le_mul_left X hY1)
    calc X * Z * Z = X * 1 * (Z * Z) := by ring
      _ ≤ X * Y * (Z * Z) := this
      _ = X * Y * Z * Z := by ring
  have r8 : X * X * Z ≤ X * Y * Z * Z := by
    have := Nat.mul_le_mul (Nat.mul_le_mul_left X hXY) hZ1
    calc X * X * Z = X * X * 1 * Z := by ring
      _ ≤ X * Y * Z * Z := Nat.mul_le_mul_right Z this
  have hS' : S ≤ 8 * (X * Z) := hS
  have e : 4000 * (X * Y * Z ^ 2) = 4000 * (X * Y * Z * Z) := by ring
  rw [e]
  clear_value X Y Z
  linarith [q1, q2, q3, q4, q5, q6, q7, q8, r1, r2, r3, r4, r5, r6, r7, r8, hS']

/-! ### The number of states -/

theorem size_natP_le {k : ℕ} (t c : Fin k) : ∀ n : ℕ, (natP t c n).size ≤ 200 * (n + 1)
  | 0 => by rw [natP]; simp [Prog.size, Prim.pad]
  | n + 1 => by
    have ih := size_natP_le t c ((n + 1) / 2)
    have hd : (dblP t c).size = 135 := by
      simp [dblP, XProg.forN, bitAp, Prog.size, Prim.pad]
    have hb : (bitAp t false).size = 60 := by simp [bitAp, Prog.size, Prim.pad]
    rw [natP]
    split_ifs
    · simp only [XProg.size_seq, hd]; omega
    · simp only [XProg.size_seq, hd, hb]; omega

theorem size_putW {k : ℕ} (o : Fin k) : ∀ w : List Bool, (Prog.putW o w).size = 36 + 60 * w.length
  | [] => by simp [Prog.putW, Prog.size, Prim.pad]
  | b :: w => by
    simp only [Prog.putW, Prog.size, size_putW o w, Prim.pad, List.length_cons]; ring

theorem size_attempts : ∀ m : ℕ, (attempts m).size = 1022 * m + 36
  | 0 => rfl
  | m + 1 => by
    rw [attempts, XProg.size_seq, size_attempts m, show attempt.size = 1022 from rfl]; ring

/-- **The number of states of the sampler**: linear in the attempts, the bits and the count. -/
theorem size_samplerX_le (cnt m b c : ℕ) :
    (samplerX cnt m b c).size ≤ 200 * (b + 1) + 60 * b + 200 * (cnt + 1) + 1022 * m + 2000 := by
  have h1 := size_natP_le (9 : Fin 18) 2 b
  have h2 := size_natP_le (1 : Fin 18) 2 cnt
  have h3 := size_putW (10 : Fin 18) (msbBits b c)
  rw [length_msbBits] at h3
  have hc : (pointP m).size = 1022 * m + 36 + 629 := by
    rw [pointP, XProg.size_seq, size_attempts]; rfl
  have hr : (roundX m).size = 1022 * m + 36 + 629 + 363 + 72 := by
    rw [roundX, XProg.size_seq, XProg.size_frame, hc]; rfl
  simp only [samplerX, XProg.withCount, XProg.forN, XProg.size_seq, XProg.size_loop,
    XProg.size_prog, hr]
  rw [h3]
  have e1 : (clearsP (9 : Fin 18) [10]).size = 72 := rfl
  have e2 : (Prog.prim (Prim.copy (2 : Fin 18) 1)).size = 36 := rfl
  have e3 : (Prog.prim (Prim.clear (1 : Fin 18))).size = 36 := rfl
  rw [e1, e2, e3]
  omega

end SigabaNeo.Tape.Reject
