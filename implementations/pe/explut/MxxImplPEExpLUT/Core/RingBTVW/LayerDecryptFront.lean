import SigabaNeoStd.Machines.Prog.AbsBound
import SigabaNeoStd.Machines.Prog.FlatCertificates
import MxxImplPEExpLUT.Core.RingBTVW.LayerKeyFront
import SigabaNeoStd.Machines.Prog.FramedKit
import SigabaNeoStd.Machines.Prog.Lookup

namespace AdvancedEncryption.RingBTVW.LayerProgram.DecFront

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.Prog PE.BranchingProgram Turing

private def ports (d : Fin 8) : Fin 4 → Fin 8 := ![7,d,5,6]
private def conversion : Fin 2 → Fin 8 := ![1,4]

/-- Read the header, secret-key word, public predicate, and ciphertext in harness order. -/
def unpack : Tape.Prog 8 :=
  .seq (.map (ports 2) unfrP) <| .seq (clr 2) <|
  .seq (.map (ports 0) unfrP) <| .seq (.map (ports 4) unfrP) (.map (ports 3) unfrP)

private def unpacked (sk predicate cipher : List Bool) : Store 8 := ![sk,[],[],cipher,predicate,[],[],[]]

private theorem unpack_run (header sk pred ct : List Bool) :
    unpack.run (inputStore 7 (encodeTuple [header,sk,pred,ct])) = unpacked sk pred ct := by
  simp only [unpack,run_seq]
  rw [FramedKit.run_map_unfrP (u := ports 2) (by decide) _ header (encodeTuple [sk,pred,ct])
      (by simp [inputStore,ports,encodeTuple_cons]) rfl,run_clear,
    FramedKit.run_map_unfrP (u := ports 0) (by decide) _ sk (encodeTuple [pred,ct])
      (by simp [ports,encodeTuple_cons]) rfl,
    FramedKit.run_map_unfrP (u := ports 4) (by decide) _ pred (encodeTuple [ct])
      (by simp [ports,encodeTuple_cons]) rfl,
    FramedKit.run_map_unfrP (u := ports 3) (by decide) _ ct []
      (by simp [ports,encodeTuple_cons,encodeTuple_nil]) rfl]
  funext i
  fin_cases i <;> simp [inputStore,ports,unpacked]

/-- Tape zero carries the concatenated fields consumed by the dot products.
Tapes one, two and three carry the register stream, public key and ciphertext. -/
def fields (pub key ct stream : List Bool) : Store 8 :=
  ![pub ++ key ++ ct,stream,pub,ct,[],[],[],[]]

def program (S n pubBits : ℕ) : Tape.Prog 8 :=
  .seq unpack <| .seq (.map conversion (KeyFront.fromPredicate S n).flat) <|
  .seq (cp 5 0) <| .seq (appendP 2 5 pubBits) <| .seq (clr 5) (appT 0 3 5 6)

theorem program_run_word (S n : ℕ) (w : List Bool)
    (header pub key ct : List Bool) :
    (program S n pub.length).run (inputStore 7
      (encodeTuple [header,pub ++ key,w,ct])) = fields pub key ct (KeyFront.registerWord S n w) := by
  have convert := KeyFront.fromPredicate_total S n [] w
  rw [FramedKit.law_eq_run_flat_of_coinFree _ (KeyFront.fromPredicate_det ..)] at convert
  have eq {α : Type} {a b : α} (e : PMF.pure a = PMF.pure b) : a = b :=
    (PMF.mem_support_pure_iff _ _).mp (e ▸ (PMF.mem_support_pure_iff a a).mpr rfl)
  let start := unpacked (pub ++ key) w ct
  have scopedeq : start ∘ conversion = ![[],w] := by funext i; fin_cases i <;> rfl
  have block : (Tape.Prog.map conversion (KeyFront.fromPredicate S n).flat).run start =
      Function.update (unpacked (pub ++ key) [] ct) 1 (KeyFront.registerWord S n w) := by
    rw [run_map (by decide : Function.Injective conversion),scopedeq,eq convert]
    funext i
    fin_cases i <;> first
      | exact (show Function.Injective conversion by decide).extend_apply _ _ 0
      | exact (show Function.Injective conversion by decide).extend_apply _ _ 1
      | exact extend_apply_of_not_mem _ _ (by decide)
  simp only [program,run_seq,unpack_run]
  rw [block,run_copy,run_appendP (by decide),run_clear,run_appT (by decide) (by decide) (by decide)]
  funext i
  fin_cases i <;> simp [fields,unpacked]

theorem program_run {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (header pub key ct : List Bool) :
    (program S (t+1) pub.length).run (inputStore 7
      (encodeTuple [header,pub ++ key,predicateWord hS F,ct])) = fields pub key ct (encodedRegisters hS F) := by
  rw [program_run_word, KeyFront.registerWord_compiled hS F]

/-- Cost of unframing each of the four fields and clearing the header tape. -/
def unpackClock (M : ℕ) : ℕ := unfrT M + ((2*(2*M+1)+3) +
  (unfrT (2*M) + (unfrT (2*(2*M)) + unfrT (2*(2*(2*M))))))

theorem unpack_bounds {k} (u : Fin 8 → Fin k) (M : ℕ) :
    UBP (Tape.Prog.map u unpack) M (unpackClock M) (16*M) := by
  have h := (ubp_map_unfrP (u ∘ ports 2) M).seq <|
    (ubp_prim0 (.clear (u 2)) rfl (2*M)).seq <|
    (ubp_map_unfrP (u ∘ ports 0) (2*M)).seq <|
    (ubp_map_unfrP (u ∘ ports 4) (2*(2*M))).seq (ubp_map_unfrP (u ∘ ports 3) (2*(2*(2*M))))
  exact h.mono le_rfl (by omega)

private theorem append_bounds {k} (o x a b : Fin k) (M : ℕ) :
    UBP (appT o x a b) M (100*(M+1)^2) (2*M) := by
  have body (L : ℕ) : UBP (appBody o b) L ((2*(L+1)+3)+(2*(L+1+1)+3)) (L+1) :=
    (ubp_prim (.snocHead o b) L).seq (ubp_prim0 (.tail b) rfl _)
  have h := (ubp_prim0 (.copy b x) rfl M).seq <|
    ((ubp_prim0 (.copy a x) rfl M).seq (ubp_loop a _ 1 _ body M)).seq (ubp_prim0 (.clear b) rfl _)
  exact h.mono (by nlinarith) (by omega)

private theorem mapped_straight {j k} (u : Fin j → Fin k) (p : Tape.Prog j) (free : p.LoopFree) (M : ℕ) :
    UBP (Tape.Prog.map u p) M (p.pcount*(2*(M+p.pcount)+5)) (M+p.pcount) := by
  apply (ubp_global _ _).mono
  · rw [timeBound_map]
    exact timeBound_le_pcount p free M
  · rw [lenBound_map]
    exact lenBound_le_pcount p free M

/-- A global bound on the actual mapped parser, including conversion and copies.
The same estimate accounts for the largest tape left for the circuit evaluators. -/
theorem program_bounds {k} (u : Fin 8 → Fin k) (S n width M : ℕ) :
    let L := M + KeyFront.instructionCount S n + width + 1
    UBP (Tape.Prog.map u (program S n width)) M (100000*L^2) (100*L) := by
  intro L
  let P := KeyFront.instructionCount S n
  have conv := mapped_straight (u ∘ conversion) _ (KeyFront.fromPredicate_count S n).1 (16*M)
  rw [(KeyFront.fromPredicate_count S n).2] at conv
  have copyPublic := mapped_straight u _ (loopFree_appendP 2 5 width) (16*M+P)
  rw [pcount_appendP] at copyPublic
  let Z := 16*M+P+(2*width+1)
  have h := (unpack_bounds u M).seq <| conv.seq <|
    (ubp_prim0 (.copy (u 5) (u 0)) rfl _).seq <| copyPublic.seq <|
    (ubp_prim0 (.clear (u 5)) rfl Z).seq (append_bounds (u 0) (u 3) (u 5) (u 6) Z)
  change UBP ((map u unpack).seq ((map u (map conversion (KeyFront.fromPredicate S n).flat)).seq
    ((cp (u 5) (u 0)).seq ((map u (appendP 2 5 width)).seq
    ((clr (u 5)).seq (appT (u 0) (u 3) (u 5) (u 6))))))) M _ _
  rw [map_map]
  apply h.mono
  · dsimp only [unpackClock,unfrT,L,Z,P]
    ring_nf
    omega
  · dsimp only [L,Z,P]; omega

private theorem loop_clock_lower {k} (counter : Fin k) (body : Tape.Prog k) (l : Fin k → ℕ) :
    (l counter)^2 ≤ (Tape.Prog.loop counter body).timeBoundT l := by
  by_cases hz : l counter = 0
  · simp [hz]
  have first := Finset.le_sup
    (f := fun j => roundTimeT body.timeBoundT counter ((loopStepT counter body)^[j] l))
    (Finset.mem_range.mpr (Nat.pos_of_ne_zero hz))
  simp only [Function.iterate_zero_apply] at first
  have size := le_supB l counter
  have sizeRound : l counter ≤ roundTimeT body.timeBoundT counter l := by
    unfold roundTimeT
    omega
  change _ ≤ l counter * (_ + 1) + 2
  rw [pow_two]
  exact (Nat.mul_le_mul_left _ ((sizeRound.trans first).trans (Nat.le_add_right ..))).trans (Nat.le_add_right ..)

/-- The first unframing loop scans its whole input even to read a short header. -/
theorem program_clock_lower {k} (u : Fin 8 → Fin k) (S n width : ℕ) (l : Fin k → ℕ) :
    (l (u 7))^2 ≤ (Tape.Prog.map u (program S n width)).timeBoundT l := by
  let l' := Function.update l (u 5) (l (u 7))
  have h := loop_clock_lower (u 5) (Tape.Prog.map u (Tape.Prog.map (ports 2) unfrBody)) l'
  rw [show l' (u 5) = l (u 7) from Function.update_self ..] at h
  apply h.trans
  change _ ≤ ((_ + (_ + _)) + _) + _
  exact (((Nat.le_add_right ..).trans (Nat.le_add_left ..)).trans (Nat.le_add_right ..)).trans (Nat.le_add_right ..)

theorem program_cert (S n w : ℕ) : (program S n w).WF ∧ (program S n w).CoinFree := by
  apply wf_coinFree_seq
  · exact ⟨wf_of_wfB (by decide +kernel),rfl⟩
  · exact wf_coinFree_seq (wf_coinFree_map conversion (by decide)
      ⟨XProg.wf_flat _ (KeyFront.fromPredicate_wf ..),XProg.coinFree_flat _ (KeyFront.fromPredicate_det ..)⟩)
      (wf_coinFree_seq ⟨trivial,rfl⟩ (wf_coinFree_seq ⟨wf_appendP ..,coinFree_appendP ..⟩
        (wf_coinFree_seq ⟨trivial,rfl⟩ ⟨wf_appT (by decide) (by decide),by rfl⟩)))

end AdvancedEncryption.RingBTVW.LayerProgram.DecFront
