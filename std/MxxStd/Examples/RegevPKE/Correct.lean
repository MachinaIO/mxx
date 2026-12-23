import MxxStd.Examples.RegevPKE.Games
import MxxStd.Machines.Inline.SupportInv

/-!
# Exact correctness at the machine interface

The sender of the message may query the random oracle both before and
after sending it. It may even halt with the message as its final output.
The invariant covers all three cases, including malformed words.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM Code

noncomputable section
namespace Correctness

variable {κ : ℕ} {I : ROM.Impl} {h : History κ}

private def afterKey (κ : ℕ) (μ : Bool) (ks : Bits × Bits) : Prog Bool :=
  Drawable.prog (encCall κ ks.1 μ) fun ct ↦
    Drawable.prog (decCall κ ks.2 ct) fun ν ↦ Prog.ret (ν ≠ μ)

private theorem after_key (hg : Good I h) (ρ : Seed κ) (A : ArrayA κ)
    (hit : h.lookup (List.ofFn ρ) = some A) (s : Secret κ) (e : Vec (rows κ) (width κ))
    (he : e ∈ (errors (rows κ) (width κ) (noise κ)).support) (μ : Bool)
    (z : List Bits × Prog Bool × Ctx)
    (hz : z ∈ (Prog.advance (afterKey κ μ
      (publicKey (List.ofFn ρ) (A *ᵥ s + e),vector s)) (ctx I h)).support) :
    z.2.1 = .done false ∧ z.2.2.faulted = false ∧ z.2.2.oracles = [] := by
  unfold afterKey encCall at hz
  rw [Prog.advance_drawable_ofImpl (n := 1)] at hz
  simp only [ctx,run_challenge hg ρ A _ μ hit,PMF.bind_map,Function.comp_def,
    cipher_decoded, PMF.mem_support_bind_iff] at hz
  obtain ⟨r,_,hr⟩ := hz
  let ct := encrypt (A,A *ᵥ s + e) μ r
  unfold decCall at hr
  rw [Prog.advance_drawable_ofImpl (n := 1),Ext.runMachine] at hr
  have hd := run_dec (fun q ↦ (ext I).query false q.1.val q.2)
    (view (h ++ [(List.ofFn ρ,A)])) s ct
  have ok : decrypt s ct = μ :=
    decrypt_encrypt (width_ge κ) (noise_margin κ) A s he μ r
  rw [ok] at hd
  unfold decInput ct at hd
  simp only [HasBits.bits_bits,hd,PMF.pure_bind,message_decoded,Prog.ret,ne_eq,
    not_true_eq_false, decide_false,Prog.advance, PMF.mem_support_pure_iff] at hr
  subst z
  exact ⟨rfl,rfl,rfl⟩

theorem check (hg : Good I h) (μ : Bool) (z : List Bits × Prog Bool × Ctx)
    (hz : z ∈ (Prog.advance (checkMessage κ μ) (ctx I h)).support) :
    z.2.1 = .done false ∧ z.2.2.faulted = false ∧ z.2.2.oracles = [] := by
  change z ∈ (Prog.advance (Drawable.prog (genCall κ) (afterKey κ μ)) (ctx I h)).support at hz
  rw [advance_key hg] at hz
  obtain ⟨ρ,_,hz⟩ := (PMF.mem_support_bind_iff ..).mp hz
  obtain ⟨A,hA,hz⟩ := (PMF.mem_support_bind_iff ..).mp hz
  obtain ⟨s,_,hz⟩ := (PMF.mem_support_bind_iff ..).mp hz
  obtain ⟨e,he,hz⟩ := (PMF.mem_support_bind_iff ..).mp hz
  apply after_key (extend hg hA) ρ A (recorded hA) s e he μ z
  with_reducible exact hz

def Safe (κ : ℕ) (I : ROM.Impl) (s : GameState Bool) : Prop :=
  (∃ h : History κ, Good I h ∧ s = ⟨errorGame κ,ctx I h⟩) ∨
  (s.cont = .done false ∧ s.ctx.faulted = false ∧ s.ctx.oracles = [])

theorem step (o : Fin 3) (w : Bits) (s : GameState Bool) (hs : Safe κ I s)
    (z : Bits × GameState Bool) (hz : z ∈ (handler (o,w) s).support) : Safe κ I z.2 := by
  rcases hs with ⟨h,hg,rfl⟩ | ⟨hc,hf,ho⟩
  · fin_cases o
    · change z ∈ (handler ((0 : Fin 3),w)
        (⟨.receive (Prog.recvK (checkMessage κ)),ctx I h⟩ : GameState Bool)).support at hz
      cases hw : (fromBits w : Option Bool) with
      | none =>
        have hi : Prog.recvK (checkMessage κ) w = .ignore := by simp [Prog.recvK,hw]
        rw [handler_receive_ignore rfl hi,PMF.mem_support_pure_iff] at hz
        subst z
        exact .inl ⟨h,hg,rfl⟩
      | some μ =>
        have hi : Prog.recvK (checkMessage κ) w = checkMessage κ μ := by simp [Prog.recvK,hw]
        have hn : Prog.recvK (checkMessage κ) w ≠ .ignore := by rw [hi]; intro h; cases h
        rw [handler_receive rfl hn] at hz
        simp only [hi] at hz
        obtain ⟨r,hr,rfl⟩ := (PMF.mem_support_map_iff ..).mp hz
        exact .inr (check hg μ r hr)
    · change z ∈ (((ext I).query false 0 w (view h)).map
        fun r ↦ (r.1, (⟨errorGame κ,{ ctx I h with extLog := r.2 }⟩ : GameState Bool))).support at hz
      rw [query hg, PMF.map_comp, PMF.mem_support_map_iff] at hz
      obtain ⟨A,ha,rfl⟩ := hz
      exact .inl ⟨_,extend hg ha,rfl⟩
    · change z ∈ ((PMF.pure ([],view h) : PMF (Bits × List ExtEntry)).map
        fun r ↦ (r.1, (⟨errorGame κ,{ ctx I h with extLog := r.2 }⟩ : GameState Bool))).support at hz
      rw [PMF.pure_map,PMF.mem_support_pure_iff] at hz
      subst z
      exact .inl ⟨h,hg,rfl⟩
  · right
    by_cases h0 : o.val = 0
    · simp only [handler,h0,ite_true,hc,PMF.mem_support_pure_iff] at hz
      subst z
      exact ⟨hc,hf,ho⟩
    · have e := handler_ne_zero_support (q := (o,w)) h0 s.cont ho z hz
      rw [e]
      exact ⟨hc,hf,ho⟩

theorem finish_safe (w : Bits) (s : GameState Bool) (hs : Safe κ I s)
    (r : Result Bool) (hr : r ∈ (finish (w,s)).support) : r.event = false := by
  rcases hs with ⟨h,hg,rfl⟩ | ⟨hc,hf,_⟩
  · change r ∈ ((Prog.drain (Prog.recvK (checkMessage κ) w) [] (ctx I h)).map
      fun e ↦ (⟨w,e.1,e.2⟩ : Result Bool)).support at hr
    unfold Prog.recvK at hr
    cases hw : (fromBits w : Option Bool) with
    | none =>
      simp only [hw,Prog.drain,PMF.pure_map,PMF.mem_support_pure_iff] at hr
      subst r
      rfl
    | some μ =>
      rw [hw,drain_eq_advance_bind,PMF.map_bind,PMF.mem_support_bind_iff] at hr
      obtain ⟨z,hz,hr⟩ := hr
      obtain ⟨hc,hf,_⟩ := check hg μ z hz
      simp only [finState,hc,PMF.pure_map,PMF.mem_support_pure_iff] at hr
      subst r
      simp [Result.event,hf]
  · simp only [DSL.finish,hc,PMF.mem_support_pure_iff] at hr
    subst r
    simp [Result.event,hf]

end Correctness

/-- The probability of an error or a decoding fault is zero for every machine. -/
theorem correctness {I : ℕ → ROM.Impl} (hI : oracle.Holds I) (κ : ℕ) :
    PrLe 3 (errorGame κ) (input κ) (ext (I κ)) 0 := by
  intro A _
  unfold Prog.eventProb prob
  suffices hz : ((errorGame κ).run (input κ) A (ext (I κ))).toOuterMeasure
      {r | r.event = true} = 0 by rw [hz,ENNReal.toReal_zero]
  apply (PMF.toOuterMeasure_apply_eq_zero_iff ..).mpr
  apply Set.disjoint_left.mpr
  intro r hr he
  have h0 : Correctness.Safe κ (I κ) ⟨errorGame κ,{ext := ext (I κ)}⟩ :=
    .inl ⟨[],initial hI κ,rfl⟩
  have hrun := A.runWith_support_inv handler _ (fun o w s _ ↦ Correctness.step o w s)
    (input κ) _ h0
  change r ∈ ((Prog.advance (errorGame κ) {ext := ext (I κ)}).bind
    fun z ↦ (A.runWith handler (Prog.instanceWord (input κ :: z.1))
      (⟨z.2.1,z.2.2⟩ : GameState Bool)).bind finish).support at hr
  simp only [errorGame,Prog.recv,Prog.advance,PMF.pure_bind,PMF.mem_support_bind_iff] at hr
  obtain ⟨⟨w,s⟩,hs,hr⟩ := hr
  exact Bool.false_ne_true ((Correctness.finish_safe w s (hrun _ hs).2 r hr).symm.trans he)

end

end SigabaNeo.Examples.RegevPKE
