import MxxStd.Foundations.MerklePuzzle.MachineSpec
import MxxStd.Machines.TagWork
import MxxStd.Machines.Prog.LeadingDegree
import MxxStd.Machines.Prog.FramedKit

/-!
# The machine of Alice₁ in the Merkle-puzzle protocol

`alice₁Machine κ : Machine 2` realizes `MachineSpec.alice₁ κ`. From `N₀` on it runs four phases on
24 work tapes (it never reads its input):

1. `prepX κ` (closed): the point sampler `Reject.samplerX κ κ (width κ) (κ²)` writes
   `state xs` on tape `0`; a copy goes to tape `18`, and the template `replicate L false`
   (`L = quadraticTagLen κ`) to tape `23` (`TagLoop.wsT`).
2. The query loop `TagLoop.roundM` repeated until tape `18` is blank: the tags of the points, in
   order, framed on tape `19`.
3. `outX` (closed): tape `1 := encodeTuple [msg₁ a, state xs]`.
4. Emit tape `1`.

Below `N₀` it is a machine that emits `encodeTuple [[], []]`.

## Main results

* `phasePoints_runsWords`, `phaseTags_runsWords`: the reusable phases (sample `κ` points; query
  and store their tags), as `RunsWords` statements; Bob runs the same two phases.
* `alice₁Machine_realizes`: the first conjunct of `MachineSpec.HasLaws`.
* `alice₁_tightCost`: the cost, with queries charged at most `κ + |x|`, is `Θ̃(κ³)`.
-/

namespace SigabaNeo.MerklePuzzle.MachineSpec

open Cslib SigabaNeo SigabaNeo.Foundations SigabaNeo.Tape SigabaNeo.Encode Filter Turing

/-! ### The law of one point and of the points -/

theorem firstValid_val (κ : ℕ) (vs : List (Fin (2 ^ width κ))) :
    (firstValid κ (vs.map Fin.val)).val = Reject.firstLE (κ ^ 2) vs := by
  unfold firstValid Reject.firstLE
  rw [List.find?_map]
  have hp : ((fun v => decide (v < κ ^ 2 + 1)) ∘ Fin.val : Fin (2 ^ width κ) → Bool) =
      fun v => decide (v.val ≤ κ ^ 2) := by
    funext v; simp [Nat.lt_succ_iff]
  rw [hp]
  rcases h : vs.find? (fun v => decide (v.val ≤ κ ^ 2)) with _ | v
  · rw [h]; rfl
  · have hv := List.find?_some h
    simp only [decide_eq_true_eq] at hv
    rw [h]
    simp [hv]

/-- The law of one framed point is the sampler's. -/
theorem pointLaw_eq (κ : ℕ) :
    Reject.pointLaw κ (width κ) (κ ^ 2) =
      (ProbComp.eval (samplePoint κ)).map fun x => MultiTapeTM.frame (encodePoint x) := by
  rw [Reject.pointLaw, samplePoint, ProbComp.eval_map, PMF.map_comp]
  congr 1
  funext vs
  simp only [Function.comp_apply, encodePoint, MultiTapeTM.encNat_apply, firstValid_val]

theorem catPow_map_eval {α : Type} (A : ProbComp α) (f : α → List Bool) : ∀ n : ℕ,
    catPow ((ProbComp.eval A).map f) n =
      (ProbComp.eval (OracleComp.replicate n A)).map fun l => l.flatMap f
  | 0 => by simp [OracleComp.replicate, PMF.pure_map]
  | n + 1 => by
    rw [catPow_succ', catPow_map_eval A f n, OracleComp.replicate_succ, ProbComp.eval_bind,
      PMF.bind_map, PMF.map_bind]
    congr 1
    funext a
    simp only [Function.comp_apply, ProbComp.eval_map, PMF.map_comp]
    congr 1

theorem state_eq_flatMap {κ : ℕ} (xs : Points κ) :
    state xs = (List.ofFn xs).flatMap fun x => MultiTapeTM.frame (encodePoint x) := by
  show List.flatMap _ (List.ofFn fun i => encodePoint (xs i)) = _
  rw [show (List.ofFn fun i => encodePoint (xs i)) = (List.ofFn xs).map encodePoint by
      rw [List.map_ofFn]; rfl, List.flatMap_map]
  rfl

/-- **The points' law**: `κ` framed points by the sampler are `state xs` for `xs ← samplePoints`. -/
theorem catPow_pointLaw (κ : ℕ) :
    catPow (Reject.pointLaw κ (width κ) (κ ^ 2)) κ =
      (ProbComp.eval (samplePoints κ)).map state := by
  rw [pointLaw_eq, catPow_map_eval, samplePoints, ← OracleComp.map_ofFn_replicateFin,
    ProbComp.eval_map, PMF.map_comp]
  congr 1
  funext xs
  exact (state_eq_flatMap xs).symm

/-! ### Phase 1: the points -/

/-- The sampler's tapes inside the 24 tapes. -/
def e18 : Fin 18 ↪ Fin 24 := ⟨fun j => ⟨j.val, by omega⟩, fun a b h => by simpa [Fin.ext_iff] using h⟩

@[simp] theorem e18_val (j : Fin 18) : (e18 j).val = j.val := rfl

theorem embedF_e18 {α : Type} (f : Fin 24 → α) (g : Fin 18 → α) :
    embedF e18 f g = fun l => if h : l.val < 18 then g ⟨l.val, h⟩ else f l := by
  funext l
  rcases embedF_cases e18 f g l with ⟨hn, h⟩ | ⟨j, rfl, h⟩
  · rw [h]
    by_cases h5 : l.val < 18
    · exfalso
      have hl : e18 ⟨l.val, h5⟩ = l := by ext; simp
      rw [← hl, partialInv_self] at hn
      exact absurd hn (by simp)
    · simp [h5]
  · rw [h]
    have h5 : (e18 j).val < 18 := by simp
    simp only [h5, dite_true]
    rfl

/-- The tag length. -/
abbrev tagL (κ : ℕ) : ℕ := quadraticTagLen κ

/-- **Phase 1**: sample the points onto tape `0`, copy them to tape `18`, write the template of
the tag length on tape `23`. -/
def prepX (κ : ℕ) : XProg 24 :=
  .seq (.frame e18 (Reject.samplerX κ κ (width κ) (κ ^ 2)))
    (.seq (.prog (.prim (.copy 18 0))) (XProg.natP 23 5 (tagL κ)))

/-- The words of the points. -/
def ptWords {κ : ℕ} (xs : Points κ) : List (List Bool) := List.ofFn fun i => encodePoint (xs i)

theorem encodeTuple_ptWords {κ : ℕ} (xs : Points κ) : encodeTuple (ptWords xs) = state xs := rfl

theorem lt_two_pow_width (κ : ℕ) : κ ^ 2 < 2 ^ width κ := Nat.lt_size_self _

/-- **The law of phase 1.** -/
theorem law_prepX (κ : ℕ) :
    (prepX κ).law (fun _ => []) = (ProbComp.eval (samplePoints κ)).map
      fun xs => TagLoop.wsT (state xs) (tagL κ) (ptWords xs, []) := by
  rw [prepX, XProg.law_seq, XProg.law_frame]
  rw [show (fun j => (fun _ => ([] : List Bool)) (e18 j)) = fun _ => [] from rfl,
    Reject.law_samplerX κ κ (width κ) (κ ^ 2) (lt_two_pow_width κ), catPow_pointLaw,
    PMF.map_comp, PMF.map_comp, PMF.bind_map, ← PMF.bind_pure_comp]
  congr 1
  funext xs
  simp only [Function.comp_apply]
  rw [XProg.law_seq, XProg.law_prim, PMF.pure_bind, XProg.law_natP (by decide) _ _ (by
    simp [Prim.apply, embedF_e18])]
  congr 1
  funext t
  rw [embedF_e18]
  obtain ⟨t, ht⟩ := t
  simp only [Prim.apply, Function.update_apply, TagLoop.wsT, Fin.ext_iff, encodeTuple_ptWords]
  interval_cases t <;> simp <;> rfl

theorem wf_prepX (κ : ℕ) : (prepX κ).WF :=
  ⟨Reject.wf_samplerX _ _ _ _, trivial, XProg.wf_natP (by decide) _⟩

/-- A cap on the sampler's tapes. -/
abbrev supP (κ : ℕ) : ℕ := Reject.supS κ (width κ)

/-- The time of phase 1. -/
def prepT (κ : ℕ) : ℕ :=
  Reject.samplerT κ κ (width κ) + (2 * (supP κ + tagL κ + 1) + 3) +
    (2 * tagL κ + 1) * (4 * (supP κ + tagL κ) + 12)

theorem timeBoundT_prepX (κ : ℕ) : XProg.timeBoundT (prepX κ) (fun _ => 0) ≤ prepT κ := by
  have v1 := XProg.VB.frame (a := fun _ : Fin 24 => 0) e18 (Reject.vb_samplerX κ κ (width κ) (κ ^ 2))
  have h1 : ∀ t, embedF e18 (fun _ : Fin 24 => 0) (fun _ => supP κ) t ≤ supP κ + tagL κ := by
    intro t; rw [embedF_e18]; simp only; split_ifs <;> omega
  have v2 := XProg.VB.prim (.copy (18 : Fin 24) 0) h1
  have h2 : ∀ t, Prim.lenT (.copy (18 : Fin 24) 0)
      (embedF e18 (fun _ : Fin 24 => 0) (fun _ => supP κ)) t ≤ supP κ + tagL κ := by
    intro t
    simp only [Prim.lenT, Function.update_apply]
    split_ifs
    · exact h1 0
    · exact h1 t
  have v3 := XProg.VB.natP (t := (23 : Fin 24)) (c := 5) (by decide) (tagL κ) h2 (by omega)
  have v := XProg.VB.seq v1 (XProg.VB.seq v2 v3)
  refine (v (fun _ => 0) le_rfl).1.trans (le_of_eq ?_)
  simp only [prepT]
  ring

/-! ### The machine's phases -/

section Phases

open Turing

/-- **Phase 1 (the points)**: from blank tapes, `κ` points are drawn and written as
`TagLoop.wsT (state xs) L (ptWords xs, [])`. -/
theorem phasePoints_runsWords (κ : ℕ) (x out₀ : List Bool) :
    (liftClosed (O := Fin 2) (XProg.compile (prepX κ))).RunsWords x (fun _ => []) out₀ (prepT κ)
      (ProbOracleComp.sample (samplePoints κ))
      (fun xs => TagLoop.wsT (state xs) (tagL κ) (ptWords xs, [])) (fun _ => []) := by
  have h := RunsWords.ofClosed (O := Fin 2)
    (XProg.compile_runsWordsT (prepX κ) (wf_prepX κ) x (fun _ => 0) (fun _ => []) out₀
      (fun _ => le_refl 0))
  have h' := (h.mono (timeBoundT_prepX κ)).congr
    (program' := (fun xs => TagLoop.wsT (state xs) (tagL κ) (ptWords xs, [])) <$>
      ProbOracleComp.sample (samplePoints κ)) (fun σ oracle st => by
      rw [ProbOracleComp.runWith_map, ProbOracleComp.runWith_sample, ProbOracleComp.runWith_sample,
        PMF.map_comp]
      have : ProbComp.eval (XProg.denote (prepX κ) fun _ => []) = _ := law_prepX κ
      rw [this, PMF.map_comp]
      rfl)
  exact TagLoop.runsWords_of_map_inv _ h'

/-- A cap on every tape during the query loop. -/
def capM (κ : ℕ) : ℕ := κ * (2 * width κ + 1) + κ * (2 * tagL κ + 1) + tagL κ + 1

theorem length_encodePoint_le_width {κ : ℕ} (x : Point κ) : (encodePoint x).length ≤ width κ := by
  simp only [encodePoint, MultiTapeTM.encNat_apply, Nat.size_eq_bits_len, width]
  exact Nat.size_le_size (Nat.lt_succ_iff.mp x.isLt)

theorem length_state_le' {κ : ℕ} (xs : Points κ) : (state xs).length ≤ κ * (2 * width κ + 1) := by
  rw [← encodeTuple_ptWords]
  have := TagLoop.length_encodeTuple_le (width κ) (ptWords xs) (by
    intro u hu
    simp only [ptWords, List.mem_ofFn] at hu
    obtain ⟨i, rfl⟩ := hu
    exact length_encodePoint_le_width _)
  simpa [ptWords] using this

/-- The queries of the points' words are the tags. -/
theorem mapM_ofFn_query {n : ℕ} (L : ℕ) (g : Fin n → List Bool) :
    (List.ofFn g).mapM (fun u => List.take L <$> ProbOracleComp.query ((0 : Fin 2), u)) =
      (List.ofFn <$> OracleComp.pi fun i =>
        (List.take L <$> ProbOracleComp.query ((0 : Fin 2), g i) : Prog2 (List Bool))) := by
  induction n with
  | zero => simp [OracleComp.pi]
  | succ n ih =>
    rw [List.ofFn_succ, List.mapM_cons, OracleComp.pi_succ, ih (fun i => g i.succ)]
    simp [map_bind, bind_map_left, List.ofFn_succ]

theorem mapM_ptWords {κ : ℕ} (xs : Points κ) :
    (ptWords xs).mapM (fun u => List.take (tagL κ) <$> ProbOracleComp.query ((0 : Fin 2), u)) =
      List.ofFn <$> tags xs :=
  mapM_ofFn_query (tagL κ) _

/-- **Phase 2 (the tags)**: from the points' store, the loop queries the points' tags in order
and ends on `TagLoop.wsT (state xs) L ([], List.ofFn a)`. -/
theorem phaseTags_runsWords (κ : ℕ) (hκ : 1 ≤ κ) (xs : Points κ) (x out₀ : List Bool) :
    (MultiTapePTM.repeatUntilBlank 18 (TagLoop.roundM (0 : Fin 2))).RunsWords x
      (TagLoop.wsT (state xs) (tagL κ) (ptWords xs, [])) out₀ (TagLoop.loopT κ (capM κ) (tagL κ))
      ((fun bs => ([], bs)) <$>
        (ptWords xs).mapM (fun u => List.take (tagL κ) <$> ProbOracleComp.query ((0 : Fin 2), u)))
      (TagLoop.wsT (state xs) (tagL κ)) (fun _ => []) := by
  have hlen : (ptWords xs).length = κ := List.length_ofFn
  have h := TagLoop.runsWords_tagLoop (0 : Fin 2) (state xs) (tagL κ) (capM κ) (ptWords xs)
    (by intro h; have := congrArg List.length h; simp [hlen] at this; omega)
    (by have := length_state_le' xs; simp only [capM]; omega)
    (by rw [encodeTuple_ptWords]; have := length_state_le' xs; simp only [capM]; omega)
    (by rw [hlen]; simp only [capM]; omega) (by simp only [capM]; omega) x out₀
  rwa [hlen] at h

end Phases

/-! ### Phases 3 and 4: the output word -/

theorem encodeTuple_pair (a b : List Bool) :
    encodeTuple [a, b] = MultiTapeTM.frame a ++ MultiTapeTM.frame b := by
  rw [TagLoop.encodeTuple_cons, TagLoop.encodeTuple_cons]
  show _ ++ (_ ++ []) = _
  rw [List.append_nil]

/-- **Phase 3**: tape `1 := encodeTuple [answers, P0]`. -/
def outX : XProg 24 := .seq (XProg.frameApP 1 19 6 7) (XProg.frameApP 1 0 6 7)

/-- The store after phase 3. -/
def outStore (P0 : List Bool) (L : ℕ) (σ : List (List Bool) × List (List Bool)) : Store 24 :=
  Function.update (TagLoop.wsT P0 L σ) 1 (encodeTuple [encodeTuple σ.2, P0])

theorem law_outX (P0 : List Bool) (L : ℕ) (σ : List (List Bool) × List (List Bool)) :
    outX.law (TagLoop.wsT P0 L σ) = PMF.pure (outStore P0 L σ) := by
  rw [outX, XProg.law_seq, XProg.law_frameApP (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) _ rfl rfl, PMF.pure_bind, XProg.law_frameApP (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) _ rfl rfl]
  congr 1
  rw [Function.update_idem, Function.update_self, Function.update_of_ne (by decide)]
  show Function.update _ 1 ([] ++ MultiTapeTM.frame (encodeTuple σ.2) ++ MultiTapeTM.frame P0) = _
  rw [outStore, encodeTuple_pair, List.nil_append]

theorem wf_outX : outX.WF := ⟨XProg.wf_frameApP (by decide) (by decide),
  XProg.wf_frameApP (by decide) (by decide)⟩

/-- The time of phase 3 from tapes at most `M`. -/
def outT (M : ℕ) : ℕ := XProg.frameApT M (9 * M + 4) + XProg.frameApT (3 * M + 1) (9 * M + 4)

theorem timeBoundT_outX (M : ℕ) (ℓ : Fin 24 → ℕ) (hℓ : ∀ t, ℓ t ≤ M) :
    XProg.timeBoundT outX ℓ ≤ outT M ∧ XProg.lenBoundT outX ℓ 1 ≤ 9 * M + 4 := by
  have hA : ∀ t : Fin 24, (fun _ => M) t ≤ 9 * M + 4 := fun _ => show M ≤ 9 * M + 4 by omega
  have v1 := XProg.VB.frameApP (r := (1 : Fin 24)) (a := 19) (S := 6) (c := 7) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) hA (by omega)
  have hB : ∀ t, Function.update (Function.update (fun _ : Fin 24 => M) 1 (M + 2 * M + 1)) 7 M t ≤
      3 * M + 1 := fun t => by
    simp only [Function.update_apply]; split_ifs <;> omega
  have hB' : ∀ t : Fin 24, (fun _ => 3 * M + 1) t ≤ 9 * M + 4 :=
    fun _ => show 3 * M + 1 ≤ 9 * M + 4 by omega
  have v2 := XProg.VB.frameApP (r := (1 : Fin 24)) (a := 0) (S := 6) (c := 7) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) hB' (by omega)
  have v := XProg.VB.seq v1 (v2.mono hB le_rfl le_rfl)
  obtain ⟨h1, h2⟩ := v ℓ hℓ
  refine ⟨h1, (h2 1).trans ?_⟩
  simp [Function.update_apply]
  omega

/-- **Phase 4**: emit tape `1`. -/
noncomputable def emitM : MultiTapePTM 24 Bool Bool (Fin 2) :=
  liftClosed (MultiTapePTM.ofDeterministic (emitTM (1 : Fin 24)) : MultiTapePTM 24 Bool Bool Empty)

theorem emitM_runsWords (x : List Bool) (s : Store 24) (out₀ : List Bool) :
    emitM.RunsWords x s out₀ (2 * (s 1).length + 2) (pure ()) (fun _ => s) (fun _ => s 1) := by
  have h := runsWords_of_runFrom_emit (tm := emitTM (1 : Fin 24)) (e := fun s => s 1)
    (emitTM_runFrom (1 : Fin 24) x s out₀)
  have h' := RunsWords.ofClosed (O := Fin 2) (h.congr (program' := ProbOracleComp.sample (pure s))
    fun _ _ _ => by simp)
  have h'' := h'.congr (program' := (fun _ => s) <$> (pure () : Prog2 Unit))
    fun _ _ _ => by simp
  exact TagLoop.runsWords_of_map_inv _ h''

/-- Phases 3 and 4 from a loop store whose tapes are at most `M`. -/
theorem outEmit_runsWords (P0 : List Bool) (L M : ℕ) (σ : List (List Bool) × List (List Bool))
    (hM : ∀ t, (TagLoop.wsT P0 L σ t).length ≤ M) (x out₀ : List Bool) :
    ((liftClosed (O := Fin 2) (XProg.compile outX)).seq emitM).RunsWords x (TagLoop.wsT P0 L σ)
      out₀ (outT M + (2 * (9 * M + 4) + 2)) (pure ()) (fun _ => outStore P0 L σ)
      (fun _ => [] ++ outStore P0 L σ 1) := by
  obtain ⟨hT, hlen⟩ := timeBoundT_outX M _ hM
  have h3 := (TagLoop.runsWords_closed (O := Fin 2) wf_outX (law_outX P0 L σ) x out₀).mono hT
  have h3' := h3.congr (program' := (fun _ => outStore P0 L σ) <$> (pure () : Prog2 Unit))
    fun _ _ _ => by simp
  have h3'' := TagLoop.runsWords_of_map_inv _ h3'
  have hfit : (outStore P0 L σ 1).length ≤ 9 * M + 4 := by
    have h19 := hM 19
    have h0 := hM 0
    simp only [TagLoop.wsT] at h19 h0
    simp at h19 h0
    have e : outStore P0 L σ 1 = MultiTapeTM.frame (encodeTuple σ.2) ++ MultiTapeTM.frame P0 := by
      rw [outStore, Function.update_self, encodeTuple_pair]
    rw [e]
    simp [MultiTapeTM.frame]
    omega
  have h4 := (emitM_runsWords x (outStore P0 L σ) (out₀ ++ [])).mono
    (time' := 2 * (9 * M + 4) + 2) (by omega)
  exact MultiTapePTM.RunsWords.seq_pure_left h3'' h4

/-! ### The main machine -/

/-- The four phases. -/
noncomputable def mainM (κ : ℕ) :=
  (liftClosed (O := Fin 2) (XProg.compile (prepX κ))).seq
    ((MultiTapePTM.repeatUntilBlank 18 (TagLoop.roundM (0 : Fin 2))).seq
      ((liftClosed (O := Fin 2) (XProg.compile outX)).seq emitM))

/-- The running time of the main machine. -/
def mainT (κ : ℕ) : ℕ :=
  prepT κ + (TagLoop.loopT κ (capM κ) (tagL κ) + (outT (capM κ) + (2 * (9 * capM κ + 4) + 2)))

/-- The queries of the tags, as the loop makes them. -/
noncomputable def tagQueries {κ : ℕ} (xs : Points κ) : Prog2 (List (List Bool)) :=
  (ptWords xs).mapM fun u => List.take (tagL κ) <$> ProbOracleComp.query ((0 : Fin 2), u)

/-- The program the main machine realizes. -/
noncomputable def mainProg (κ : ℕ) :
    Prog2 (Points κ × ((List (List Bool) × List (List Bool)) × Unit)) :=
  ProbOracleComp.sample (samplePoints κ) >>= fun xs =>
    (fun b => (xs, b)) <$> (((fun bs => (([] : List (List Bool)), bs)) <$> tagQueries xs) >>=
      fun a => (fun b => (a, b)) <$> (pure () : Prog2 Unit))

theorem state_injective (κ : ℕ) : Function.Injective (state (n := κ)) := by
  intro xs ys h
  have h' : ptWords xs = ptWords ys := encodeTuple_injective h
  funext i
  have := congrFun (List.ofFn_injective h') i
  exact Fin.ext (MultiTapeTM.encNat.injective this)

theorem wsT_bound {κ : ℕ} (xs : Points κ) (bs : List (List Bool)) (hbs : bs.length = κ)
    (hb : ∀ b ∈ bs, b.length ≤ tagL κ) (t : Fin 24) :
    (TagLoop.wsT (state xs) (tagL κ) ([], bs) t).length ≤ capM κ := by
  have h1 := length_state_le' xs
  have h2 := TagLoop.length_encodeTuple_le (tagL κ) bs hb
  rw [hbs] at h2
  simp only [TagLoop.wsT]
  split_ifs
  · simp only [capM]; omega
  · rw [show encodeTuple ([] : List (List Bool)) = [] from rfl]; simp
  · simp only [capM]; omega
  · simp only [capM, List.length_replicate]; omega
  · simp

/-- Phases 2 to 4 from the points' store. -/
theorem inner_runsWords (κ : ℕ) (hκ : 1 ≤ κ) (x : List Bool) (xs : Points κ) :
    ((MultiTapePTM.repeatUntilBlank 18 (TagLoop.roundM (0 : Fin 2))).seq
      ((liftClosed (O := Fin 2) (XProg.compile outX)).seq emitM)).RunsWords x
      (TagLoop.wsT (state xs) (tagL κ) (ptWords xs, [])) ([] ++ [])
      (TagLoop.loopT κ (capM κ) (tagL κ) + (outT (capM κ) + (2 * (9 * capM κ + 4) + 2)))
      (((fun bs => (([] : List (List Bool)), bs)) <$> tagQueries xs) >>=
        fun a => (fun b => (a, b)) <$> (pure () : Prog2 Unit))
      (fun p => outStore (state xs) (tagL κ) p.1)
      (fun p => [] ++ ([] ++ outStore (state xs) (tagL κ) p.1 1)) := by
  unfold tagQueries
  refine MultiTapePTM.RunsWords.seq_bind
    (ws₁ := TagLoop.wsT (state xs) (tagL κ)) (emit₁ := fun _ => [])
    (prog₂ := fun _ => (pure () : Prog2 Unit))
    (ws₂ := fun a _ => outStore (state xs) (tagL κ) a)
    (emit₂ := fun a _ => [] ++ outStore (state xs) (tagL κ) a 1)
    (fun a b h => TagLoop.wsT_injective _ _ (congrArg Prod.fst h))
    (phaseTags_runsWords κ hκ xs x _) ?_
  intro a OS oracle st st' ha
  rw [ProbOracleComp.runWith_map, PMF.support_map] at ha
  obtain ⟨⟨bs, sb⟩, hbs, he⟩ := ha
  simp only [Prod.map, Prod.mk.injEq, id] at he
  obtain ⟨rfl, -⟩ := he
  obtain ⟨h1, h2⟩ := TagLoop.mem_support_mapM_take (0 : Fin 2) (tagL κ) _ bs st sb hbs
  rw [show (ptWords xs).length = κ from List.length_ofFn] at h1
  exact outEmit_runsWords (state xs) (tagL κ) (capM κ) ([], bs) (wsT_bound xs bs h1 h2) x _

/-- **The run of the main machine** from blank tapes. -/
theorem mainM_runsWords (κ : ℕ) (hκ : 1 ≤ κ) (x : List Bool) :
    (mainM κ).RunsWords x (fun _ => []) [] (mainT κ) (mainProg κ)
      (fun p => outStore (state p.1) (tagL κ) p.2.1)
      (fun p => [] ++ ([] ++ ([] ++ outStore (state p.1) (tagL κ) p.2.1 1))) := by
  have hinner := inner_runsWords κ hκ x
  unfold mainM mainProg mainT
  have := MultiTapePTM.RunsWords.seq_bind
    (ws₁ := fun xs => TagLoop.wsT (state xs) (tagL κ) (ptWords xs, [])) (emit₁ := fun _ => [])
    (prog₂ := fun xs => ((fun bs => (([] : List (List Bool)), bs)) <$> tagQueries xs) >>=
        fun a => (fun b => (a, b)) <$> (pure () : Prog2 Unit))
    (ws₂ := fun xs b => outStore (state xs) (tagL κ) b.1)
    (emit₂ := fun xs b => [] ++ ([] ++ outStore (state xs) (tagL κ) b.1 1))
    (t₂ := TagLoop.loopT κ (capM κ) (tagL κ) + (outT (capM κ) + (2 * (9 * capM κ + 4) + 2)))
    (fun xs ys h => state_injective κ (by
      have := congrFun (congrArg Prod.fst h) 0
      simpa [TagLoop.wsT] using this))
    (phasePoints_runsWords κ x []) (fun xs _ _ _ _ _ => hinner xs)
  exact this

/-! ### The machine of Alice₁ -/

/-- A machine with channels from a fair-coin machine with finitely many states. -/
noncomputable def ofPTMFin {k ops : ℕ} {S : Type} [Finite S] (m : MultiTapePTM k Bool S (Fin ops))
    (T : ℕ) : Machine ops :=
  @Machine.ofPTMOps ops k S (Fintype.ofFinite S) m T

theorem ofPTMFin_runWith {k ops : ℕ} {S : Type} [Finite S] {m : MultiTapePTM k Bool S (Fin ops)}
    {x : List Bool} {t T : ℕ} {α : Type}
    {P : ProbOracleComp (fun _ : Fin ops × List Bool => List Bool) α}
    {ws : α → Fin k → List Bool} {emit : α → List Bool}
    (h : m.RunsWords x (fun _ => []) [] t P ws emit) (hT : t ≤ T) {σ : Type}
    (oracle : Fin ops × List Bool → StateT σ PMF (List Bool)) (s : σ) :
    (ofPTMFin m T).runWith oracle x s =
      (ProbOracleComp.runWith oracle P s).map (fun r => (emit r.1, r.2)) := by
  letI := Fintype.ofFinite S
  exact Machine.runWith_ofPTMOps_of_runsWords h hT oracle s

/-- The clock is the sum of the phase bounds. -/
def clock₁ (κ : ℕ) : ℕ := mainT κ

/-- The main machine of Alice₁ (used from `N₀` on). -/
noncomputable def mainMachine (κ : ℕ) : Machine 2 := ofPTMFin (mainM κ) (clock₁ κ)

/-- The trivial output word. -/
def trivWord : List Bool := encodeTuple [[], []]

/-- The clock of the trivial machine (inputs at most `2 κ + 1` long). -/
def trivT (κ : ℕ) : ℕ := XProg.totalTimeT (.prog (Prog.putW 1 trivWord)) (0 : Fin 2) 1 (2 * κ + 1)

/-- The machine of Alice₁ below `N₀`: write `encodeTuple [[], []]`. -/
noncomputable def trivMachine (κ : ℕ) : Machine 2 :=
  (FramedKit.machineC (.prog (Prog.putW 1 trivWord)) (0 : Fin 2) 1 (trivT κ)).liftOps 2

/-- **The machine of Alice₁.** -/
noncomputable def alice₁Machine (κ : ℕ) : Machine 2 :=
  if κ < N₀ then trivMachine κ else mainMachine κ

theorem length_input (κ : ℕ) : (encodeTuple [pw κ]).length = 2 * κ + 1 := by
  rw [TagLoop.encodeTuple_cons]
  show (MultiTapeTM.frame (pw κ) ++ []).length = _
  simp [MultiTapeTM.frame, pw]
  omega

theorem trivMachine_realizes (κ : ℕ) (hκ : κ < N₀) :
    Realizes (trivMachine κ) (encodeTuple [pw κ]) (alice₁ κ) := by
  intro σ oracle s
  rw [trivMachine, Machine.runWith_liftOps, FramedKit.run_machineC _
    (show XProg.WF (.prog (Prog.putW (1 : Fin 2) trivWord)) from Prog.wf_putW _ _) 0 1
    (T := trivT κ) le_rfl _ (length_input κ).le, XProg.law_prog, Prog.law_eq_run_of_coinFree _ (Prog.coinFree_putW _ _),
    PMF.pure_map, Prog.run_putW, PMF.pure_map, alice₁, if_pos hκ, ProbOracleComp.runWith_pure]
  simp [trivWord]

/-- **The law of Alice₁ from `N₀` on.** -/
theorem mainMachine_realizes (κ : ℕ) (hκ : ¬ κ < N₀) :
    Realizes (mainMachine κ) (encodeTuple [pw κ]) (alice₁ κ) := by
  intro σ oracle s
  have h1 : 1 ≤ κ := by simp only [N₀] at hκ; omega
  have h := mainM_runsWords κ h1 (encodeTuple [pw κ])
  rw [mainMachine, ofPTMFin_runWith h (by simp [clock₁]) oracle s,
    alice₁, if_neg hκ]
  rw [show (fun r : (Points κ × ((List (List Bool) × List (List Bool)) × Unit)) × σ =>
      ([] ++ ([] ++ ([] ++ outStore (state r.1.1) (tagL κ) r.1.2.1 1)), r.2)) =
      Prod.map (fun p => [] ++ ([] ++ ([] ++ outStore (state p.1) (tagL κ) p.2.1 1))) id from rfl,
    ← ProbOracleComp.runWith_map]
  congr 1
  simp only [mainProg, tagQueries, mapM_ptWords, map_bind, bind_map_left, Functor.map_map]
  simp [outStore, msg₁, map_bind, bind_pure_comp, Functor.map_map]

/-- **The law of Alice₁** (the first conjunct of `MachineSpec.HasLaws`). -/
theorem alice₁Machine_realizes (κ : ℕ) :
    Realizes (alice₁Machine κ) (encodeTuple [pw κ]) (alice₁ κ) := by
  unfold alice₁Machine
  split_ifs with hκ
  · exact trivMachine_realizes κ hκ
  · exact mainMachine_realizes κ hκ

/-! ### Closed-form bounds -/

section Bounds

theorem width_le (κ : ℕ) : width κ ≤ 2 * Nat.size κ := by
  unfold width
  rw [Nat.size_le, pow_mul]
  rcases Nat.eq_zero_or_pos κ with rfl | hκ
  · simp
  · exact Nat.pow_lt_pow_left (by simpa [sq] using Nat.lt_size_self κ) (by norm_num) |>.trans_le
      (le_of_eq (by rw [← pow_mul, ← pow_mul, mul_comm]))

theorem tagL_le (κ : ℕ) : tagL κ ≤ 4 * Nat.size κ + 8 := by
  have h : Nat.log2 (κ + 1) < Nat.size κ + 1 := by
    rw [Nat.log2_lt (by omega), pow_succ]
    have := Nat.lt_size_self κ
    omega
  simp only [tagL, quadraticTagLen]
  omega

theorem capM_le (κ : ℕ) : capM κ + 1 ≤ 44 * ((κ + 1) * (Nat.size κ + 1)) := by
  have hw := width_le κ
  have hL := tagL_le κ
  simp only [capM]
  nlinarith

theorem preT_le (M : ℕ) : TagLoop.preT M ≤ 3000 * (M + 1) ^ 2 := by
  simp only [TagLoop.preT, TagLoop.popTb]; nlinarith

theorem postT_le (M : ℕ) : TagLoop.postT M ≤ 600 * (M + 1) ^ 2 := by
  simp only [TagLoop.postT, XProg.frameApT]; nlinarith

theorem roundT_le (M L : ℕ) (hL : L ≤ M) : TagLoop.roundT M L + 1 ≤ 4000 * (M + 1) ^ 2 := by
  have := preT_le M
  have := postT_le M
  simp only [TagLoop.roundT]; nlinarith

theorem outT_le (M : ℕ) : outT M + (2 * (9 * M + 4) + 2) ≤ 1000 * (M + 1) ^ 2 := by
  simp only [outT, XProg.frameApT]; nlinarith

theorem prepT_le (κ : ℕ) : prepT κ ≤ 400000 * ((κ + 1) * (Nat.size κ + 1)) ^ 2 := by
  have hw := width_le κ
  have hL := tagL_le κ
  have hs := Reject.samplerT_le κ κ (width κ)
  have hS := Reject.supS_le κ (width κ)
  simp only [prepT, supP]
  set X := κ + 1
  set s := Nat.size κ + 1
  have hX : 1 ≤ X := by omega
  have hs1 : 1 ≤ s := by omega
  have hw' : width κ + 2 ≤ 2 * s + 2 := by omega
  have h1 : X * (κ + κ + 1) * (width κ + 2) ^ 2 ≤ X * (2 * X) * (4 * s) ^ 2 := by
    have : width κ + 2 ≤ 4 * s := by omega
    gcongr <;> omega
  have h2 : Reject.supS κ (width κ) ≤ 32 * (X * s) := by
    refine hS.trans ?_
    have : width κ + 2 ≤ 4 * s := by omega
    nlinarith
  generalize Reject.samplerT κ κ (width κ) = A at hs
  generalize Reject.supS κ (width κ) = S at h2
  generalize tagL κ = L at hL
  have hL' : L ≤ 4 * s + 4 := by omega
  have hA : A ≤ 128000 * (X * X * s * s) := by
    refine hs.trans ?_
    calc 4000 * (X * (κ + κ + 1) * (width κ + 2) ^ 2) ≤ 4000 * (X * (2 * X) * (4 * s) ^ 2) :=
          Nat.mul_le_mul_left _ h1
      _ = 128000 * (X * X * s * s) := by ring
  have q1 : L * S ≤ (4 * s + 4) * (32 * (X * s)) := Nat.mul_le_mul hL' h2
  have q2 : L * L ≤ (4 * s + 4) * (4 * s + 4) := Nat.mul_le_mul hL' hL'
  have r1 : X * s * s ≤ X * X * s * s := by
    have := Nat.mul_le_mul_right (s * s) (Nat.mul_le_mul_left X hX)
    calc X * s * s = X * 1 * (s * s) := by ring
      _ ≤ X * X * (s * s) := this
      _ = X * X * s * s := by ring
  have r2 : s * s ≤ X * X * s * s := by
    have := Nat.mul_le_mul_right (s * s) (Nat.mul_le_mul hX hX)
    calc s * s = 1 * 1 * (s * s) := by ring
      _ ≤ X * X * (s * s) := this
      _ = X * X * s * s := by ring
  have r3 : X * s ≤ X * X * s * s := by
    have h := Nat.mul_le_mul_left (X * s) hs1
    calc X * s = X * s * 1 := by ring
      _ ≤ X * s * s := h
      _ ≤ X * X * s * s := r1
  have r4 : s ≤ X * X * s * s := le_trans (by nlinarith) r2
  have r5 : 1 ≤ X * X * s * s := le_trans hs1 r4
  have e : 400000 * (X * s) ^ 2 = 400000 * (X * X * s * s) := by ring
  rw [e]
  clear_value X s
  nlinarith [q1, q2, r1, r2, r3, r4, r5, hA, h2, hL']

theorem mainT_le (κ : ℕ) :
    mainT κ ≤ 100000000 * ((κ + 1) * (Nat.size κ + 1)) ^ 3 := by
  have hp := prepT_le κ
  have hc := capM_le κ
  have hL : tagL κ ≤ capM κ := by simp only [capM]; omega
  have hr := roundT_le (capM κ) (tagL κ) hL
  have ho := outT_le (capM κ)
  simp only [mainT, TagLoop.loopT]
  set P := (κ + 1) * (Nat.size κ + 1)
  have hP : κ + 1 ≤ P := Nat.le_mul_of_pos_right _ (by omega)
  generalize capM κ = M at hr ho hc
  generalize prepT κ = A at hp
  generalize TagLoop.roundT M (tagL κ) = R at hr
  generalize outT M + (2 * (9 * M + 4) + 2) = O at ho
  have hM2 : (M + 1) ^ 2 ≤ 44 ^ 2 * P ^ 2 := by
    calc (M + 1) ^ 2 ≤ (44 * P) ^ 2 := Nat.pow_le_pow_left hc 2
      _ = 44 ^ 2 * P ^ 2 := by ring
  have h1 : κ * (R + 1) ≤ P * (4000 * (44 ^ 2 * P ^ 2)) :=
    Nat.mul_le_mul (by omega) (hr.trans (Nat.mul_le_mul_left _ hM2))
  have hP1 : 1 ≤ P := by omega
  have hP2 : P ^ 2 ≤ P ^ 3 := Nat.pow_le_pow_right hP1 (by norm_num)
  nlinarith

end Bounds

/-! ### The cost -/

section Cost

/-- A traversal whose entries each cost at most `n` costs at most `inputs.length * n`. -/
theorem isCostBounded_mapM {ι : Type} {spec : OracleSpec ι} {α β : Type} {cost : ι → ℕ}
    {program : α → OracleComp spec β} {n : ℕ} {inputs : List α}
    (h : ∀ a ∈ inputs, OracleComp.IsCostBounded cost (program a) n) :
    OracleComp.IsCostBounded cost (inputs.mapM program) (inputs.length * n) := by
  induction inputs with
  | nil => exact .pure _ _
  | cons a inputs ih =>
    rw [List.mapM_cons, List.length_cons, Nat.add_mul, one_mul, Nat.add_comm]
    exact (h a List.mem_cons_self).bind fun b =>
      ((ih fun a' ha' => h a' (List.mem_cons_of_mem a ha')).bind fun bs => .pure (b :: bs) 0)

theorem ofPTMFin_oracleCost_le {k ops : ℕ} {S : Type} [Finite S]
    {m : MultiTapePTM k Bool S (Fin ops)} {T : ℕ} (c : Fin ops × List Bool → ℕ) (b : ℕ)
    (h : ∀ x, ∃ (t : ℕ) (α : Type)
      (P : ProbOracleComp (fun _ : Fin ops × List Bool => List Bool) α)
      (ws : α → Fin k → List Bool) (emit : α → List Bool),
      m.RunsWords x (fun _ => []) [] t P ws emit ∧ t ≤ T ∧
        OracleComp.IsCostBounded (Sum.elim (fun _ => 0) c) P b) :
    (ofPTMFin m T).oracleCost c ≤ b := by
  letI := Fintype.ofFinite S
  exact Machine.oracleCost_ofPTMOps_le c b h

/-- The queries of the main program cost at most `κ (κ + width κ)`. -/
theorem isCostBounded_mainProg (κ : ℕ) (c : Fin 2 × List Bool → ℕ)
    (hc : ∀ q, c q ≤ κ + q.2.length) :
    OracleComp.IsCostBounded (Sum.elim (fun _ => 0) c) (mainProg κ) (κ * (κ + width κ)) := by
  have hq : ∀ xs : Points κ, OracleComp.IsCostBounded (Sum.elim (fun _ => 0) c)
      (tagQueries xs) (κ * (κ + width κ)) := by
    intro xs
    unfold tagQueries
    refine OracleComp.IsCostBounded.mono (isCostBounded_mapM (n := κ + width κ) fun u hu => ?_)
      (by rw [show (ptWords xs).length = κ from List.length_ofFn])
    refine (OracleComp.isCostBounded_map_iff _ _ _).2
      (OracleComp.IsCostBounded.mono (ProbOracleComp.isCostBounded_query c ((0 : Fin 2), u)) ?_)
    refine (hc _).trans ?_
    obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hu
    have := length_encodePoint_le_width (xs i)
    simp only
    omega
  unfold mainProg
  refine OracleComp.IsCostBounded.mono (n := 0 + κ * (κ + width κ))
    ((ProbOracleComp.isCostBounded_sample c (samplePoints κ)).bind fun xs => ?_) (by simp)
  refine (OracleComp.isCostBounded_map_iff _ _ _).2 ?_
  exact OracleComp.IsCostBounded.mono (n := κ * (κ + width κ) + 0)
    (((OracleComp.isCostBounded_map_iff _ _ _).2 (hq xs)).bind fun a =>
      (OracleComp.isCostBounded_map_iff _ _ _).2 (OracleComp.IsCostBounded.pure () 0)) (by simp)

/-- The number of states of a machine. -/
noncomputable def stateCard {k : ℕ} {S O : Type} (_m : MultiTapePTM k Bool S O) : ℕ := Nat.card S

/-- Phases 2 to 4 (independent of `κ`). -/
noncomputable def restM :=
  (MultiTapePTM.repeatUntilBlank 18 (TagLoop.roundM (0 : Fin 2))).seq
    ((liftClosed (O := Fin 2) (XProg.compile outX)).seq emitM)

/-- The number of states of the main machine: that of the sampling phase plus a constant. -/
theorem states_mainMachine (κ : ℕ) :
    (mainMachine κ).states = (prepX κ).size + stateCard restM := by
  show @Fintype.card _ (Fintype.ofFinite _) = _
  rw [Fintype.card_eq_nat_card, Nat.card_sum, Nat.card_eq_fintype_card (α := (prepX κ).State),
    XProg.card_state]
  rfl

theorem size_prepX_le (κ : ℕ) : (prepX κ).size ≤ 6000 * ((κ + 1) * (Nat.size κ + 1)) := by
  have h1 := Reject.size_samplerX_le κ κ (width κ) (κ ^ 2)
  have h2 := Reject.size_natP_le (23 : Fin 24) 5 (tagL κ)
  have h3 : (Prog.prim (Prim.copy (18 : Fin 24) 0)).size ≤ 60 := by simp [Prog.size, Prim.pad]
  have hw := width_le κ
  have hL := tagL_le κ
  simp only [prepX, XProg.size_seq, XProg.size_frame, XProg.size_prog]
  nlinarith

/-- The cost of the trivial machine, apart from its clock. -/
noncomputable def descTriv : ℕ :=
  let A := FramedKit.machineC (.prog (Prog.putW (1 : Fin 2) trivWord)) (0 : Fin 2) 1 0
  6 * A.states * 3 ^ A.tapes * 3 ^ 2 * Machine.entryBits A.tapes A.states 2

theorem trivMachine_costWith (κ : ℕ) (c : Fin 2 × List Bool → ℕ) :
    (trivMachine κ).costWith c = trivT κ + descTriv := by
  rw [trivMachine, Machine.costWith_liftOps]
  rfl

/-- A bound on the clocks of the trivial machine below `N₀`. -/
def trivB : ℕ := (Finset.range N₀).sup trivT

/-- The description length of the main machine. -/
noncomputable def descMain (κ : ℕ) : ℕ := (mainMachine κ).descLen

theorem mainMachine_costWith_le (κ : ℕ) (hκ : 1 ≤ κ) (c : Fin 2 × List Bool → ℕ)
    (hc : ∀ q, c q ≤ κ + q.2.length) :
    (mainMachine κ).costWith c ≤ clock₁ κ + descMain κ + κ * (κ + width κ) := by
  have h := ofPTMFin_oracleCost_le (m := mainM κ) (T := clock₁ κ) c (κ * (κ + width κ))
    fun x => ⟨_, _, _, _, _, mainM_runsWords κ hκ x, by simp [clock₁],
      isCostBounded_mainProg κ c hc⟩
  show clock₁ κ + descMain κ + (mainMachine κ).oracleCost c ≤ _
  exact Nat.add_le_add_left h _

theorem descMain_le : ∃ K, ∀ κ, descMain κ ≤ K * ((κ + 1) * (Nat.size κ + 1)) ^ 3 := by
  have hR := states_mainMachine
  set R := stateCard restM
  refine ⟨6 * 3 ^ 24 * 3 ^ 2 * (6110 + R) ^ 2, fun κ => ?_⟩
  have hz := size_prepX_le κ
  have hsz : Nat.size (mainMachine κ).states ≤ (mainMachine κ).states :=
    Nat.size_le.2 (Nat.lt_two_pow_self)
  have h2 : Nat.size 2 = 2 := by decide
  have hP : 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.one_le_iff_ne_zero.2 (by positivity)
  generalize (κ + 1) * (Nat.size κ + 1) = P at hz hP ⊢
  have hs : (mainMachine κ).states ≤ (6110 + R) * P := by
    rw [hR]; nlinarith
  have he : Machine.entryBits 24 (mainMachine κ).states 2 ≤ (6110 + R) * P := by
    simp only [Machine.entryBits, h2]
    rw [hR] at hsz ⊢
    nlinarith
  have hP2 : P ^ 2 ≤ P ^ 3 := Nat.pow_le_pow_right hP (by norm_num)
  show 6 * (mainMachine κ).states * 3 ^ 24 * 3 ^ 2 * Machine.entryBits 24 (mainMachine κ).states 2
    ≤ _
  generalize (mainMachine κ).states = st at hs he
  generalize Machine.entryBits 24 st 2 = E at he
  have hm := Nat.mul_le_mul hs he
  calc 6 * st * 3 ^ 24 * 3 ^ 2 * E = 6 * 3 ^ 24 * 3 ^ 2 * (st * E) := by ring
    _ ≤ 6 * 3 ^ 24 * 3 ^ 2 * ((6110 + R) * P * ((6110 + R) * P)) := Nat.mul_le_mul_left _ hm
    _ = 6 * 3 ^ 24 * 3 ^ 2 * (6110 + R) ^ 2 * P ^ 2 := by ring
    _ ≤ 6 * 3 ^ 24 * 3 ^ 2 * (6110 + R) ^ 2 * P ^ 3 := Nat.mul_le_mul_left _ hP2

/-- An upper bound on the cost of Alice₁ at every `κ`. -/
noncomputable def costBound (κ : ℕ) : ℕ :=
  trivB + descTriv + (clock₁ κ + descMain κ + κ * (κ + width κ))

theorem alice₁Machine_costWith_le (κ : ℕ) (c : Fin 2 × List Bool → ℕ)
    (hc : ∀ q, c q ≤ κ + q.2.length) : (alice₁Machine κ).costWith c ≤ costBound κ := by
  unfold alice₁Machine costBound
  split_ifs with hκ
  · rw [trivMachine_costWith]
    have : trivT κ ≤ trivB := Finset.le_sup (f := trivT) (Finset.mem_range.2 hκ)
    omega
  · have := mainMachine_costWith_le κ (by simp only [N₀] at hκ; omega) c hc
    omega

/-- The phase bounds cover the cubic witness even without any extra fuel. -/
private theorem mainT_lower (κ : ℕ) : κ^3 ≤ mainT κ := by
  have hm : κ ≤ capM κ := by
    have := Nat.le_mul_of_pos_right κ (show 0 < 2*width κ+1 by omega)
    unfold capM
    omega
  have hb : κ * κ ≤ TagLoop.preT (capM κ) := by
    unfold TagLoop.preT
    apply le_trans _ (Nat.le_add_left ..)
    apply le_trans _ (Nat.le_add_right ..)
    apply le_trans _ (Nat.le_add_right ..)
    exact Nat.mul_le_mul hm (by omega)
  have hr : κ * κ ≤ TagLoop.roundT (capM κ) (tagL κ) + 1 := by
    unfold TagLoop.roundT
    omega
  have h := Nat.mul_le_mul_left κ hr
  rw [show κ^3 = κ*(κ*κ) by ring]
  exact h.trans ((Nat.le_add_right ..).trans (Nat.le_add_left ..))

theorem le_alice₁_execution (κ : ℕ) (hκ : N₀ ≤ κ) (c : Fin 2 × List Bool → ℕ) :
    κ ^ 3 ≤ 6 * (alice₁Machine κ).executionCost c := by
  obtain ⟨xs,hxs⟩ := (samplePoints κ).eval.support_nonempty
  have hl : (ptWords xs).length = κ := List.length_ofFn
  have hn : ptWords xs ≠ [] := by
    intro e
    rw [e,List.length_nil] at hl
    simp only [N₀] at hκ
    omega
  have hp := Trace.Words.of_sample (phasePoints_runsWords κ [] []) hxs
  obtain ⟨l,_,h₁,h₂⟩ := TagLoop.loop_work (0 : Fin 2) [] (state xs) (tagL κ)
    (ptWords xs) [] hn
  rw [hl] at h₁
  have h : Trace.Prefix (mainM κ) [] (fun _ => []) (0+l) :=
    hp.continueWith (h₂.prefix.left _)
  have hw : min (clock₁ κ) (0+l) ≤ (mainMachine κ).pathCost c := h.pathCost _ _
  have hc : κ^3 ≤ clock₁ κ := mainT_lower κ
  unfold alice₁Machine
  rw [ite_eq_right (by omega),Machine.executionCost]
  omega

theorem costBound_le : ∃ K D, ∀ κ, costBound κ ≤
    K * ((κ + 1) * (Nat.size κ + 1) * ((κ + 1) * (Nat.size κ + 1)) *
      ((κ + 1) * (Nat.size κ + 1))) + D := by
  obtain ⟨KD, hKD⟩ := descMain_le
  refine ⟨100000004 + KD, trivB + descTriv, fun κ => ?_⟩
  have h1 := mainT_le κ
  have h2 := hKD κ
  have hw := width_le κ
  have hP : 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.one_le_iff_ne_zero.2 (by positivity)
  have hk : κ + 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.le_mul_of_pos_right _ (by omega)
  have hs : Nat.size κ + 1 ≤ (κ + 1) * (Nat.size κ + 1) := Nat.le_mul_of_pos_left _ (by omega)
  unfold costBound clock₁
  generalize (κ + 1) * (Nat.size κ + 1) = P at h1 h2 hP hk hs ⊢
  have e : P * P * P = P ^ 3 := by ring
  rw [e]
  have h3 : κ ^ 3 ≤ P ^ 3 := Nat.pow_le_pow_left (by omega) 3
  have h4 : κ * (κ + width κ) ≤ 3 * P ^ 3 := by
    have : κ + width κ ≤ 3 * P := by omega
    have h5 : κ * (κ + width κ) ≤ P * (3 * P) := Nat.mul_le_mul (by omega) this
    have h6 : P ^ 2 ≤ P ^ 3 := Nat.pow_le_pow_right hP (by norm_num)
    nlinarith
  nlinarith

theorem leadingDegree_costBound : LeadingDegree costBound 3 := by
  obtain ⟨K, D, hKD⟩ := costBound_le
  have hid : LeadingDegree (fun κ => κ + 1) 1 :=
    LeadingDegree.of_polyCost ⟨1, fun n => by simp⟩
  have hsz : LeadingDegree (fun κ => Nat.size κ + 1) 0 :=
    (LeadingDegree.size.add (LeadingDegree.of_polyCost (PolyCost.const 1))).mono fun _ => le_rfl
  have hb : LeadingDegree (fun κ => (κ + 1) * (Nat.size κ + 1)) (1 + 0) := hid.mul hsz
  have hb3 : LeadingDegree (fun κ => (κ + 1) * (Nat.size κ + 1) *
      ((κ + 1) * (Nat.size κ + 1)) * ((κ + 1) * (Nat.size κ + 1))) (1 + 0 + (1 + 0) + (1 + 0)) :=
    (hb.mul hb).mul hb
  have hc : LeadingDegree (fun _ => K) 0 := LeadingDegree.of_polyCost (PolyCost.const _)
  have hd : LeadingDegree (fun _ => D) 0 := LeadingDegree.of_polyCost (PolyCost.const _)
  have h := (hc.mul hb3).add hd
  have e : max (0 + (1 + 0 + (1 + 0) + (1 + 0))) 0 = 3 := rfl
  rw [e] at h
  exact h.mono hKD

/-- **Alice₁ costs `Θ̃(κ³)`** when each query costs at most `κ` plus its length (as
`O.queryCost` does). -/
theorem alice₁_tightCost (c : ℕ → Fin 2 × List Bool → ℕ) (hc : ∀ κ q, c κ q ≤ κ + q.2.length) :
    TightCost (fun κ => (alice₁Machine κ).executionCost (c κ)) (.polynomial 3 (by norm_num)) := by
  refine TightCost.of_polynomial (a := 3) (by norm_num) ?_ 6 ?_
  · exact_mod_cast (leadingDegree_costBound.mono fun κ =>
      ((alice₁Machine κ).executionCost_le_costWith (c κ)).trans
        (alice₁Machine_costWith_le κ (c κ) (hc κ))).costLe (by norm_num)
  · refine Filter.eventually_atTop.2 ⟨N₀, fun κ hκ => ?_⟩
    have h := le_alice₁_execution κ hκ (c κ)
    norm_num only [Rat.cast_ofNat]
    exact_mod_cast h

end Cost

end SigabaNeo.MerklePuzzle.MachineSpec
