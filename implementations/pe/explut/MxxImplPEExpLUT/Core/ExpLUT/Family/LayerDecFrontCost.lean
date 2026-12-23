import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerDecTemplateCost

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.PE.TapeBanks

attribute [local irreducible] PolyCost
set_option maxRecDepth 10000

private noncomputable def fields : Tape.Prog 352 := first 105 (compile splitFields).flat

private theorem mapped_bound (p : Tape.Prog a) (u : Fin a → Fin b) (M : ℕ)
    (ng : p.NoGrow) (depth : p.tbD = 2) :
    Tape.Prog.UBP (p.map u) M (p.tbC*(M+1)^2) M := by
  apply (Tape.Prog.ubp_global (p.map u) M).mono
  · rw [Tape.Prog.timeBound_map, ← depth]
    exact Tape.Prog.timeBound_le p ng M
  · rw [Tape.Prog.lenBound_map,Tape.Prog.lenBound_eq p ng]

private theorem fields_bound (M : ℕ) :
    Tape.Prog.UBP fields M ((compile splitFields).flat.tbC*(M+1)^2) M :=
  mapped_bound (compile splitFields).flat (Fin.castAdd 105) M
    (noGrow_flat_compile splitFields) (by decide +kernel)

/-- The exact prefix of the compiled decryptor before traversal of the first layer. -/
noncomputable def front (S t : ℕ) : Tape.Prog 352 :=
  .seq parseD (.seq (decTemplates S t) fields)

noncomputable abbrev frontInput (S : ℕ) (hS : 0 < S) (t : ℕ) :=
  Tape.Prog.inputBound (351 : Fin 352) (decInputSize S hS t)

private theorem seq_len (p q : Tape.Prog k) (l : Fin k → ℕ) :
    (p.seq q).lenBoundT l = q.lenBoundT (p.lenBoundT l) := rfl

private theorem prefix_bounds {k : ℕ} (p b : Tape.Prog k) (q : ℕ → Tape.Prog k)
    (l : ℕ → Fin k → ℕ) (C : ℕ)
    (pc : PolyCost (fun t => p.timeBoundT (l t)) 22)
    (qc : PolyCost (fun t => (q t).timeBoundT (p.lenBoundT (l t))) 22)
    (space : PolyCost (fun t => supB ((q t).lenBoundT (p.lenBoundT (l t)))) 11)
    (field : ∀ M, Tape.Prog.UBP b M (C*(M+1)^2) M) :
    PolyCost (fun t => (p.seq ((q t).seq b)).timeBoundT (l t)) 22 ∧
    PolyCost (fun t => supB ((p.seq ((q t).seq b)).lenBoundT (l t))) 11 := by
  let r t := (q t).lenBoundT (p.lenBoundT (l t))
  have f t := field (supB (r t)) (r t) (le_supB _)
  have clock := ((PolyCost.const C).mul ((space.add (PolyCost.const 1)).pow 2)).mono
    (fun t => (f t).1)
  exact ⟨pc.add (qc.add clock),space.mono fun t => Finset.sup_le fun j _ => (f t).2 j⟩

theorem front_bounds (S : ℕ) (hS : 0 < S) :
    PolyCost (fun t => (front S t).timeBoundT (frontInput S hS t)) 22 ∧
    PolyCost (fun t => supB ((front S t).lenBoundT (frontInput S hS t))) 11 := by
  have h := decTemplates_bounds S (fun t => parseD.lenBoundT (frontInput S hS t))
    (parser_space_upper S hS)
  unfold front
  exact prefix_bounds parseD fields (decTemplates S) (frontInput S hS) _
    (parser_clock_upper S hS) h.1 h.2.1 fields_bound

theorem front_clock_tight (S : ℕ) (hS : 0 < S) :
    TightCost (fun t => (front S t).timeBoundT (frontInput S hS t)) (.polynomial 22 (by decide)) := by
  apply TightCost.of_polynomial _ ((front_bounds S hS).1.costLe (by decide)) 1
  exact Filter.Eventually.of_forall fun t => by
    have h := (Nat.pow_le_pow_left (Nat.le_succ t) 22).trans (parser_clock_lower S hS t)
    have step := Tape.Prog.timeBoundT_seq parseD ((decTemplates S t).seq fields) (frontInput S hS t)
    have lb : t^22 ≤ (front S t).timeBoundT (frontInput S hS t) := by
      rw [front,step]; exact h.trans (Nat.le_add_right ..)
    simpa using (show (t : ℝ)^22 ≤ ((front S t).timeBoundT (frontInput S hS t) : ℝ) by exact_mod_cast lb)

/-- A template register untouched by the field splitter has its literal length on
entry to the first multiplication, independently of the lengths supplied to the parser. -/
theorem front_template_length (S t : ℕ) (l : Fin 352 → ℕ) (j : Fin 247)
    (mem : j ∈ initialized) (keep : (compile splitFields).flat.Preserves j) :
    let d := dimensions (address S) (t+1)
    (front S t).lenBoundT l (Fin.castAdd 105 j) =
      ((RingVM.enc d.N d.K (templates d (t+1))) j).length := by
  intro d
  let emb : Fin 247 ↪ Fin 352 := ⟨Fin.castAdd 105,Fin.castAdd_injective ..⟩
  rw [front,seq_len,seq_len]
  have pk := (Tape.Prog.preserves_map emb.injective j (compile splitFields).flat).2 keep
  let store := RingVM.enc d.N d.K (templates d (t+1))
  let initial := parseD.lenBoundT l
  exact (Tape.Prog.lenBoundT_of_preserves _ _ pk ((decTemplates S t).lenBoundT initial)).trans
    ((Tape.Prog.lenBoundT_map_apply emb (setTapes store initialized) initial j).trans
      (congrFun (setTapes_lengths store initialized _) j |>.trans (ite_eq_left mem)))

/-- The literal gadget matrix for all input layers remains on a physical tape.
It supplies the degree-eleven sweep length at entry to the layer traversal. -/
theorem matrix_tape_floor (S t : ℕ) (l : Fin 352 → ℕ) :
    (t+1)^11 ≤ (front S t).lenBoundT l (Fin.castAdd 105 (tWd 183)) := by
  rw [front_template_length _ _ _ _ (by decide +kernel)
    (Tape.Prog.preserves_of_preservesB (by decide +kernel))]
  let d := dimensions (address S) (t+1)
  change _ ≤ ((RingVM.encO d.N d.K (fun _ => []) (templates d (t+1))) (tWd 183)).length
  rw [RingVM.encO_tWd]
  change _ ≤ (List.replicate _ false).length
  simp only [List.length_replicate,dmPos,dmDig,dm2,dmCol,AdvancedEncryption.ExpLUT.Dig,
    AdvancedEncryption.ExpLUT.Col,SigabaNeo.Encode.Enum.length_prod,AdvancedEncryption.ExpLUT.Prog.len_fin]
  apply (layer_matrix_floor (address S) (t+1)).trans
  change (t+1)*(4*d.N*d.K^4) ≤ _
  ring_nf
  omega

private theorem regroup (a b c d e : Tape.Prog k) (l : Fin k → ℕ) :
    let head := a.seq (b.seq c)
    let body := (b.seq c).seq d
    a.timeBoundT l + (body.timeBoundT (a.lenBoundT l) +
        e.timeBoundT (body.lenBoundT (a.lenBoundT l))) =
      head.timeBoundT l + (d.timeBoundT (head.lenBoundT l) +
        e.timeBoundT (d.lenBoundT (head.lenBoundT l))) := by
  simp only [Tape.Prog.timeBoundT,Tape.Prog.lenBoundT,Nat.add_assoc]

private theorem first_seq (p q : Tape.Prog 247) :
    first 105 (p.seq q) = (first 105 p).seq (first 105 q) := rfl

private theorem body_eq (S t : ℕ) :
    decryptWords (dimensions (address S) (t+1)) (address S) t =
      (((decTemplates S t).seq fields).seq (decryptFields (dimensions (address S) (t+1)) (address S) t)) := by
  unfold decryptWords decTemplates fields
  rw [first_seq]

/-- After the prefix the machine runs the layered arithmetic, then frames the message bit. -/
theorem clock_from_front (S : ℕ) (hS : 0 < S) (t : ℕ) :
    let l := frontInput S hS t
    let f := front S t
    let v := f.lenBoundT l
    let p := decryptFields (dimensions (address S) (t+1)) (address S) t
    (machine S hS t).time = (2*decInputSize S hS t+2) +
      (f.timeBoundT l + (p.timeBoundT v + outputBit.timeBoundT (p.lenBoundT v))) + 8 := by
  intro l f v p
  refine (machine_clock S hS t).trans ?_
  simp only [body_eq,parserClock]
  exact congrArg (fun z => (2*decInputSize S hS t+2) + z + 8)
    (regroup parseD (decTemplates S t) fields p outputBit l)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
