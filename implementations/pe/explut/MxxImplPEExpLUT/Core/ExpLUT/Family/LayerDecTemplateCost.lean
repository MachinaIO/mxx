import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerDecryptionCost
import SigabaNeoStd.Machines.Prog.StraightSize

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Encode SigabaNeo.Tape.RingVM AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.PE.TapeBanks
set_option maxRecDepth 8000
set_option maxHeartbeats 1200000

private def capacity (D : Dims) (n : ℕ) :=
  500*((1+n+D.b)*(D.K+1)^3*(D.N*D.K+1)+(D.mb+1)*(D.N*D.K+1)+2^D.b+D.N+1)

private theorem template_bound (D : Dims) (n : ℕ) (r : Fin 200) :
    (templates D n r).length ≤ capacity D n := by
  have g : EncW.gD D ≤ 1+2*D.N := Nat.add_le_add_left (Nat.div_le_self ..) _
  change EncW.gD D ≤ 1+2*2^D.e at g
  unfold templates
  split <;> simp only [List.length_nil,List.length_replicate,List.length_cons,dmBC,dmJC,dmJ,dmCol,
    dmDig,dmPos,dmB,dm2,BCol,Wb,Jh,Col,Dig,Prog.len_sum,Enum.length_prod,Prog.len_fin,famMLen,capacity]
  all_goals ring_nf
  all_goals omega

private theorem physical_bound (D : Dims) (n : ℕ) (i : Fin 247) :
    ((RingVM.enc D.N D.K (templates D n)) i).length ≤ capacity D n := by
  have h := template_bound D n
  unfold RingVM.enc RingVM.encO
  split_ifs <;> first | exact h _ | (simp [capacity])
  all_goals ring_nf
  all_goals omega

private theorem capacity_degree (b : ℕ) : PolyCost (fun n => capacity (dimensions b n) n) 11 := by
  have hn : PolyCost (fun n => (dimensions b n).N) 2 := ⟨_,ring_size_upper b⟩
  have hk : PolyCost (fun n => (dimensions b n).K) 2 :=
    ⟨1024*(b+16)^2, fun n => by change 1024*((b+16)*(n+1))^2 ≤ _; rw [mul_pow,←mul_assoc]⟩
  have units : PolyCost (unitSize b) 1 := ⟨b+16,fun n => by simp [unitSize]⟩
  have hm : PolyCost (fun n => (dimensions b n).mb) 4 :=
    ((PolyCost.const 3).mul (hn.mul hk)).add ((PolyCost.const 408).mul units)
  simp only [capacity,show ∀ n, (dimensions b n).b = b from fun _ => rfl]
  have idx : PolyCost (fun n : ℕ => n) 1 := PolyCost.index
  exact (PolyCost.const 500).mul ((((((((PolyCost.const 1).add idx).add (PolyCost.const b)).mul
    ((hk.add (PolyCost.const 1)).pow 3)).mul ((hn.mul hk).add (PolyCost.const 1))).add
    ((hm.add (PolyCost.const 1)).mul ((hn.mul hk).add (PolyCost.const 1)))).add
    (PolyCost.const (2^b))).add hn |>.add (PolyCost.const 1))

private noncomputable abbrev templateBank (S t : ℕ) :=
  let D := dimensions (address S) (t+1)
  setTapes (RingVM.enc D.N D.K (templates D (t+1))) initialized

/-- Physical template installation at the start of the submitted decryption machine. -/
noncomputable def decTemplates (S t : ℕ) : Tape.Prog 352 :=
  first 105 (templateBank S t)

private theorem program_count (S : ℕ) :
    PolyCost (fun t => (templateBank S t).pcount) 11 := by
  have h := (capacity_degree (address S)).succIndex
  apply (((PolyCost.const initialized.length).mul (h.add (PolyCost.const 1))).add (PolyCost.const 1)).mono
  intro t
  exact setTapes_count _ _ (physical_bound _ _) _

theorem decTemplates_bounds (S : ℕ) (l : ℕ → Fin 352 → ℕ)
    (input : PolyCost (fun t => supB (l t)) 11) :
    PolyCost (fun t => (decTemplates S t).timeBoundT (l t)) 22 ∧
    PolyCost (fun t => supB ((decTemplates S t).lenBoundT (l t))) 11 ∧
    PolyCost (fun t => (decTemplates S t).size) 11 := by
  have free t : (templateBank S t).LoopFree := setTapes_loopFree ..
  have count := program_count S
  have peak := input.add count
  have cert t : Tape.Prog.UBP (decTemplates S t) (supB (l t))
      ((templateBank S t).pcount*(2*(supB (l t)+(templateBank S t).pcount)+5))
      (supB (l t)+(templateBank S t).pcount) := by
    apply (Tape.Prog.ubp_global _ _).mono
    · rw [decTemplates,first,Tape.Prog.timeBound_map]
      exact Tape.Prog.timeBound_le_pcount _ (free t) _
    · rw [decTemplates,first,Tape.Prog.lenBound_map]
      exact Tape.Prog.lenBound_le_pcount _ (free t) _
  have h t := cert t _ (le_supB _)
  refine ⟨(count.mul (((PolyCost.const 2).mul peak).add (PolyCost.const 5))).mono
    (fun t => (h t).1),peak.mono (fun t => Finset.sup_le fun j _ => (h t).2 j),?_⟩
  simpa only [decTemplates,first,Tape.Prog.size_map] using Tape.Prog.polySize_of_pcount _ free count

/-- The template clock on exactly the tapes left by the public harness parser. -/
theorem loaded_template_clock (S : ℕ) (hS : 0 < S) :
    let l (t : ℕ) : Fin 352 → ℕ := parseD.lenBoundT (Tape.Prog.inputBound 351 (decInputSize S hS t))
    PolyCost (fun t => (decTemplates S t).timeBoundT (l t)) 22 := by
  intro l
  have input : PolyCost (fun t => supB (l t)) 11 := parser_space_upper S hS
  exact (decTemplates_bounds S l input).1

end AdvancedEncryption.ExpLUT.LayerFamily.Address
