import MxxStd.Machines.Pack.MapBound
import MxxStd.Machines.Prog.CoinFreeX

namespace SigabaNeo.Tape

/-- Flattening preserves the complete vector of per-tape length bounds, including loop scratch. -/
theorem XProg.lenBoundT_flat : ∀ {k} (p : XProg k) (l : Fin k → ℕ),
    p.flat.lenBoundT l = p.lenBoundT l
  | _, .prog _, _ => rfl
  | _, .frame e p, l => by simp only [flat, Prog.lenBoundT_map, lenBoundT, lenBoundT_flat p]
  | _, .seq p q, l | _, .ifBlank _ p q, l | _, .ifBit _ p q, l => by
    simp only [flat, Prog.lenBoundT, lenBoundT, lenBoundT_flat p, lenBoundT_flat q]
  | _, .loop i p, l => by simp only [flat, Prog.lenBoundT, lenBoundT, lenBoundT_flat p]

/-- A clock lower bound for a framed computation transfers to its flattened tape machine. -/
theorem XProg.timeBoundT_le_flat : ∀ {k} (p : XProg k) (l : Fin k → ℕ),
    p.timeBoundT l ≤ p.flat.timeBoundT l
  | _, .prog _, _ => le_rfl
  | _, .frame e p, l => (timeBoundT_le_flat p _).trans (Prog.timeBoundT_le_map e p.flat l)
  | _, .seq p q, l => by
    simp only [flat, Prog.timeBoundT, timeBoundT, lenBoundT_flat]
    exact Nat.add_le_add (timeBoundT_le_flat p _) (timeBoundT_le_flat q _)
  | _, .ifBlank _ p q, l | _, .ifBit _ p q, l => by
    exact Nat.add_le_add_right (max_le_max (timeBoundT_le_flat p l) (timeBoundT_le_flat q l)) 1
  | _, .loop i p, l => by
    simp only [flat, Prog.timeBoundT, timeBoundT]
    refine Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.add_le_add_right ?_ 1)) 2
    apply Finset.sup_mono_fun
    intro j _
    have same : Prog.loopStepT i p.flat = XProg.loopStepT i p :=
      funext fun _ => lenBoundT_flat p _
    rw [same]
    exact Nat.add_le_add_left (timeBoundT_le_flat p _) _

theorem XProg.preserves_flat : ∀ {k} (p : XProg k) (i : Fin k), p.Preserves i → p.flat.Preserves i
  | _, .prog _, _, h => h
  | _, .frame e p, i, h => by
    by_cases hit : ∃ j, e j = i
    · obtain ⟨j,rfl⟩ := hit
      exact (Prog.preserves_map e.injective j _).mpr (preserves_flat p j (h j rfl))
    · exact Prog.preserves_map_of_not_mem (fun j eq => hit ⟨j,eq⟩) _
  | _, .seq p q, i, h | _, .ifBlank _ p q, i, h | _, .ifBit _ p q, i, h =>
    ⟨preserves_flat p i h.1,preserves_flat q i h.2⟩
  | _, .loop _ p, i, h => ⟨h.1,preserves_flat p i h.2⟩

theorem XProg.wf_flat : ∀ {k} (p : XProg k), p.WF → p.flat.WF
  | _, .prog _, h => h
  | _, .frame e p, h => Prog.WF.map e.injective (wf_flat p h)
  | _, .seq p q, h | _, .ifBlank _ p q, h | _, .ifBit _ p q, h => ⟨wf_flat p h.1,wf_flat q h.2⟩
  | _, .loop i p, h => ⟨wf_flat p h.1,XProg.preserves_flat p i h.2⟩

theorem XProg.coinFree_flat : ∀ {k} (p : XProg k), p.CoinFree → p.flat.CoinFree
  | _, .prog _, h => h
  | _, .frame e p, h => Prog.coinFree_mapP e (coinFree_flat p h)
  | _, .seq p q, h | _, .ifBlank _ p q, h | _, .ifBit _ p q, h => by
    simp only [XProg.CoinFree,XProg.coinFreeB,Bool.and_eq_true] at h
    exact Bool.and_eq_true_iff.mpr ⟨coinFree_flat p h.1,coinFree_flat q h.2⟩
  | _, .loop _ p, h => coinFree_flat p h

theorem Prog.wf_coinFree_seq {k} {p q : Prog k} (hp : p.WF ∧ p.CoinFree) (hq : q.WF ∧ q.CoinFree) :
    (p.seq q).WF ∧ (p.seq q).CoinFree := ⟨⟨hp.1,hq.1⟩,Bool.and_eq_true_iff.mpr ⟨hp.2,hq.2⟩⟩

theorem Prog.wf_coinFree_map {k m} (e : Fin k → Fin m) (hinj : Function.Injective e)
    {p : Prog k} (h : p.WF ∧ p.CoinFree) : (p.map e).WF ∧ (p.map e).CoinFree :=
  ⟨Prog.WF.map hinj h.1,Prog.coinFree_mapP e h.2⟩

end SigabaNeo.Tape
