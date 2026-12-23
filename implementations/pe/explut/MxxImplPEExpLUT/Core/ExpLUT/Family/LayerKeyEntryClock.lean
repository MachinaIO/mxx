import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyParserCost
import SigabaNeoStd.Machines.Prog.Templates
import SigabaNeoStd.Lattices.ProgAlgo.Mersenne.VMWordWidth
import SigabaNeoStd.Machines.Prog.FlatCertificates

namespace AdvancedEncryption.ExpLUT.LayerFamily
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog

private theorem writes_eq (f : Store 105) : ∀ is, MVM.IO.setList f is = setTapes f is
  | [] => rfl
  | i::is => congrArg ((Tape.Prog.putW i (f i)).seq) (writes_eq f is)

/-- The loader installs all four physical dimension templates before KeyGen runs. -/
theorem key_entry_template (D : Dims) (l : Fin 105 → ℕ) (j : Fin 105)
    (lo : 35 ≤ j.val) (hi : j.val ≤ 38) :
    (KeyMachine.enterP D).lenBoundT l j = (MVM.enc D.N D.K (fun _ => []) j).length := by
  let pre := MVM.IO.pre D.N D.K (fun _ => 0)
  change (compile (.cp rCs 1)).lenBoundT (pre.lenBoundT l) j = _
  rw [XProg.lenBoundT_of_preserves _ _ (compile_preserves_template lo hi _)]
  have membership : ∀ a : Fin 105, 35 ≤ a.val → a.val ≤ 38 → a ∈ MVM.IO.preTapes := by decide +kernel
  simp only [pre,MVM.IO.pre,Tape.Prog.lenBoundT,writes_eq,setTapes_lengths,
    if_pos (membership j lo hi),List.replicate_zero]

theorem key_entry_workspace (D : Dims) (l : Fin 105 → ℕ) :
    (KeyMachine.enterP D).lenBoundT l tX0 ≤ 0 := by
  let pre := MVM.IO.pre D.N D.K (fun _ => 0)
  apply (compile_workspace_le (.cp rCs 1) (pre.lenBoundT l)).trans
  simp only [pre,MVM.IO.pre,Tape.Prog.lenBoundT,writes_eq,setTapes_lengths,
    if_pos (by decide +kernel : tX0 ∈ MVM.IO.preTapes),List.replicate_zero]
  rfl

/-- The physical ring-word template has exactly N*K bits after the input loader,
regardless of the lengths left by the parser. -/
theorem key_entry_word (D : Dims) (l : Fin 105 → ℕ) :
    (KeyMachine.enterP D).lenBoundT l 37 = D.N*D.K := by
  simpa [MVM.enc,MVM.encX] using key_entry_template D l 37 (by decide) (by decide)

private noncomputable abbrev entry (b t : ℕ) := KeyMachine.enterP (dimensions b (t+1))

private theorem instructions (b : ℕ) :
    (∀ t, (entry b t).flat.LoopFree) ∧ PolyCost (fun t => (entry b t).flat.pcount) 4 := by
  let fixed (t : ℕ) := MVM.enc (dimensions b (t+1)).N (dimensions b (t+1)).K (fun _ => [])
  let room (t : ℕ) := let D := dimensions b (t+1); D.N + D.K + D.N*D.K
  have fits t i : ((fixed t) i).length ≤ room t := by
    simp only [fixed,MVM.enc,MVM.encX,room]
    split_ifs <;> simp <;> omega
  have hn : PolyCost (fun t => (dimensions b (t+1)).N) 2 :=
    (show PolyCost (fun t => (dimensions b t).N) 2 from ⟨_,ring_size_upper b⟩).succIndex
  have hk : PolyCost (fun t => (dimensions b (t+1)).K) 2 :=
    ((PolyCost.const 1024).mul ((show PolyCost (unitSize b) 1 from
      ⟨b+16,fun n => by simp [unitSize]⟩).pow 2)).succIndex
  have hr : PolyCost room 4 := (hn.add hk).add (hn.mul hk)
  let load := (compile (.cp rCs 1)).flat
  have lf : load.LoopFree := trivial
  have count t := setTapes_count _ _ (fits t) MVM.IO.preTapes
  have eq t : (entry b t).flat =
      ((Tape.Prog.cp 41 0).seq ((Tape.Prog.cp 42 1).seq (setTapes (fixed t) MVM.IO.preTapes))).seq load := by
    simp only [entry,KeyMachine.enterP,XProg.flat,MVM.IO.pre,writes_eq]
    rfl
  constructor
  · intro t; rw [eq]; exact ⟨⟨trivial,trivial,setTapes_loopFree ..⟩,lf⟩
  · apply (((PolyCost.const 2).add (((PolyCost.const MVM.IO.preTapes.length).mul
      (hr.add (PolyCost.const 1))).add (PolyCost.const 1))).add (PolyCost.const load.pcount)).mono
    intro t
    rw [eq]
    have := count t
    change 1+(1+_)+_ ≤ _
    omega

/-- The submitted parser's output feeds the two-word Mersenne VM. Installing its
templates and moving the predicate cost O(n^15) and leave degree-eleven tape bounds. -/
theorem key_entry_bounds (S : ℕ) (hS : 0 < S) :
    let p t := KeyMachine.enterP (dimensions (address S) (t+1))
    let l := keyParserOutput S hS
    PolyCost (fun t => (p t).timeBoundT (l t)) 15 ∧
      PolyCost (fun t => supB ((p t).lenBoundT (l t))) 11 := by
  intro p l
  obtain ⟨free,count⟩ := instructions (address S)
  have space := key_parser_space S hS
  have peak := space.add count
  refine ⟨(count.mul (((PolyCost.const 2).mul peak).add (PolyCost.const 5))).mono (fun t =>
    (XProg.timeBoundT_le_flat _ _).trans (Tape.Prog.timeBoundT_le_pcount _ (free t) _ (le_supB _))),?_⟩
  apply peak.mono
  intro t
  rw [← XProg.lenBoundT_flat]
  exact Finset.sup_le fun i _ => Tape.Prog.lenBoundT_le_pcount _ (free t) _ (le_supB _) i

end AdvancedEncryption.ExpLUT.LayerFamily
