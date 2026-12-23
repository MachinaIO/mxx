import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerEncCost
import MxxImplPEExpLUT.Core.ExpLUT.Prog.EncTightInit
import MxxImplPEExpLUT.Core.ExpLUT.Prog.SetupConf

/-! Per-tape lengths, state count and clock of the loader for the encryption VM. -/
namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Tape Prog EncW

private noncomputable def loaderSize (D : Dims) (n S : ℕ) :=
  ((EncW.Layer.encInitOps D n S).map InitOp.cost).sum

private theorem loader_count (D : Dims) (n S : ℕ) :
    (EncW.Layer.encInitOps D n S).length = 82 := by
  simp [EncW.Layer.encInitOps, EncW.Layer.publicInitOps, EncW.Layer.coinInitOps, EncW.Layer.templateInitOps]

local macro "loader_degree" : tactic =>
  `(tactic| repeat' first
    | with_reducible assumption
    | with_reducible exact PolyCost.const _
    | with_reducible apply PolyCost.add
    | with_reducible apply PolyCost.mul
    | with_reducible apply PolyCost.pow
    | with_reducible apply PolyCost.sub
    | with_reducible apply PolyCost.div)

private def loaderCap (D : Dims) (n : ℕ) :=
  100000*((n+1)*(D.b+1)*(D.K+1)^3*(D.N*D.K+1)+(D.mb+1)*(D.N*D.K+1)+D.N+1)

set_option maxRecDepth 8000 in
private theorem loader_bounds (D : Dims) (n S : ℕ) : loaderSize D n S ≤ 3*loaderCap D n := by
  have mv : Tape.Prog.mvP.size ≤ 10000 := by decide +kernel
  have pub : ((EncW.Layer.publicInitOps D n).map InitOp.cost).sum ≤ loaderCap D n := by
    simp only [EncW.Layer.publicInitOps,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
      InitOp.cost,fixedSize,BCol,Wb,Jh,Col,Dig,Prog.len_sum,Enum.length_prod,Prog.len_fin,loaderCap]
    ring_nf
    omega
  have coins : ((EncW.Layer.coinInitOps D n).map InitOp.cost).sum ≤ loaderCap D n := by
    simp only [EncW.Layer.coinInitOps,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
      InitOp.cost,fixedSize,BCol,Wb,Jh,Col,Dig,Prog.len_sum,Enum.length_prod,Prog.len_fin,loaderCap]
    ring_nf
    omega
  have rot (i : Fin 8) : EncW.Layer.rotationLength D S i ≤ 2*D.N := by
    rw [EncW.Layer.rotationLength_eq]; exact Nat.sub_le ..
  have g : EncW.gD D ≤ 1+2*D.N := Nat.add_le_add_left (Nat.div_le_self ..) _
  change _ ≤ 1+2*2^D.e at g
  change ∀ i, _ ≤ 2*2^D.e at rot
  have ks := Nat.sub_le D.K 1
  have tmpl : ((EncW.Layer.templateInitOps D n S).map InitOp.cost).sum ≤ loaderCap D n := by
    simp only [EncW.Layer.templateInitOps,finRange8,List.map_append,List.sum_append,
      List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,zeroInit,InitOp.cost,List.length_replicate,
      wd,FixedEnc.length,fixedSize,BCol,Wb,Jh,Col,Dig,Prog.len_sum,Enum.length_prod,Prog.len_fin,loaderCap]
    have := rot 0; have := rot 1; have := rot 2; have := rot 3
    have := rot 4; have := rot 5; have := rot 6; have := rot 7
    ring_nf
    omega
  unfold loaderSize EncW.Layer.encInitOps
  simp only [List.map_append,List.sum_append]
  omega

private theorem loader_size_degree (S b : ℕ) :
    PolyCost (fun n => loaderSize (dimensions b n) n S) 11 := by
  have hN : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hK : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2, fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow, ←mul_assoc]⟩
  have hu : PolyCost (unitSize b) 1 := ⟨b+16, fun n => by simp [unitSize]⟩
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hN.mul hK)).add ((PolyCost.const 408).mul hu)
  have hi : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  apply PolyCost.mono (g := fun n => 3*loaderCap (dimensions b n) n) _ (fun n => loader_bounds _ _ _)
  simp only [loaderCap, show ∀ n, (dimensions b n).b = b from fun _ => rfl]
  apply PolyCost.weaken
  · loader_degree
  · decide

noncomputable def loaderCapacity (S t : ℕ) :=
  let D := dimensions (address S) (t+1)
  loaderSize D (t+1) S + EncW.Layer.publicLength D t

theorem loader_capacity_degree (S : ℕ) : PolyCost (loaderCapacity S) 11 := by
  have layers : PolyCost (fun t : ℕ => t+1) 1 := ⟨1, fun _ => by simp⟩
  have pk := (public_degree (address S)).succIndex.add (((PolyCost.const 8).mul layers).add (PolyCost.const 1))
  apply ((loader_size_degree S (address S)).succIndex.add pk).mono
  intro t
  simp only [loaderCapacity, EncW.Layer.publicLength,public_size]
  exact le_rfl

noncomputable def loaderEntry (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Tape.Prog.lenBoundT (EncW.Layer.normalizeInputsP (dimensions (address S) (t+1)) t)
    (normalizationInput S hS t)

theorem loader_bounds_at_entry (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let D := dimensions (address S) (t+1)
    let X := loaderCapacity S t
    let p := EncW.Layer.encInitP D (t+1) S
    let l := loaderEntry S hS t
    (∀ i, p.lenBoundT l (coreTape i) ≤ EncTight.initB (EncW.Layer.encInitOps D (t+1) S) (fun _ => 0) i) ∧
    (∀ i, p.lenBoundT l i ≤ X) ∧ p.timeBoundT l ≤ (X+83)*(32*X+32) := by
  let D := dimensions (address S) (t+1)
  let X := loaderCapacity S t
  let ops := EncW.Layer.encInitOps D (t+1) S
  have hs : loaderSize D (t+1) S ≤ X := Nat.le_add_right ..
  have pub : EncW.Layer.publicLength D t ≤ X := Nat.le_add_left ..
  have coin := (coinLength_le_public D t).trans ((public_size D (t+1)).ge.trans
    (show EncW.fixedSize (mpkEncAt D (t+1)) ≤ EncW.Layer.publicLength D t from Nat.le_add_right ..))
  have fit : ∀ i, loaderEntry S hS t i ≤ X := by
    intro i
    rw [loaderEntry, core_input]
    split_ifs
    · exact coin.trans pub
    · exact pub
    · exact Nat.zero_le _
  have core : ∀ i, loaderEntry S hS t (coreTape i) ≤ 0 := by
    intro i
    rw [loaderEntry, core_input]
    have ne (j : Fin 326) (hj : 321 ≤ j.val) : coreTape i ≠ j := by
      intro e
      have := congrArg Fin.val e
      change i.val = j.val at this
      omega
    simp [ne 321 (by decide), ne 322 (by decide)]
  have cert := EncTight.initB_spec X ops (fun op h => (initOp_cost_le_sum op _ h).trans
    (hs.trans (Nat.le_mul_of_pos_left _ (by decide)))) _ _ fit core
  refine ⟨cert.1,cert.2.1,cert.2.2.trans (Nat.mul_le_mul_right _ ?_)⟩
  change loaderSize D (t+1) S + ops.length + 1 ≤ X+83
  rw [show ops.length = 82 from loader_count ..]
  omega

theorem loader_clock_degree (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (EncW.Layer.encInitP (dimensions (address S) (t+1)) (t+1) S).timeBoundT
      (loaderEntry S hS t)) 22 := by
  have h := loader_capacity_degree S
  exact ((h.add (.const 83)).mul (((PolyCost.const 32).mul h).add (.const 32))).mono
    fun t => (loader_bounds_at_entry S hS t).2.2

theorem loader_program_degree (S : ℕ) :
    PolyCost (fun n => (EncW.Layer.encInitP (dimensions (address S) n) n S).size) 11 := by
  apply ((PolyCost.const 36).add (loader_size_degree S (address S))).mono
  intro n
  exact (size_initProgram _).le

noncomputable def beforeCoreClock (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  frontClock S hS t + (EncW.Layer.encInitP (dimensions (address S) (t+1)) (t+1) S).timeBoundT (loaderEntry S hS t)

private theorem sum_clock_tight (f g : ℕ → ℕ) (hf : PolyCost f 22) (hg : PolyCost g 22)
    (lower : ∀ t, (t+1)^22 ≤ f t) :
    TightCost (fun t => f t + g t) (.polynomial 22 (by decide)) := by
  have upper : PolyCost (fun t => f t + g t) 22 := @PolyCost.add f g 22 22 hf hg
  apply TightCost.of_polynomial _ (upper.costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun t => by
    rw [one_mul]
    have h := (Nat.pow_le_pow_left (Nat.le_succ t) 22).trans ((lower t).trans (Nat.le_add_right (f t) (g t)))
    convert (show (t:ℝ)^22 ≤ ((f t+g t : ℕ):ℝ) by exact_mod_cast h) using 1
    norm_num

theorem beforeCore_clock_tight (S : ℕ) (hS : 0 < S) :
    TightCost (beforeCoreClock S hS) (.polynomial 22 (by decide)) :=
  sum_clock_tight (frontClock S hS)
    (fun t => (EncW.Layer.encInitP (dimensions (address S) (t+1)) (t+1) S).timeBoundT (loaderEntry S hS t))
    (front_degree S hS) (loader_clock_degree S hS) (front_clock_lower S hS)

end AdvancedEncryption.ExpLUT.LayerFamily
