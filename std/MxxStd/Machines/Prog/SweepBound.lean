import MxxStd.Machines.Prog.FixedBlocks

/-! # Composing sweep counts with straight-line code

Charge one full sweep per state outside a counted block. A sweep traverses
the maximum workspace once in each direction. A counted block supplies its
own number of additional sweeps, with no dependence on the depth of other loops.
-/

namespace SigabaNeo.Tape.Prog

variable {k : ℕ} {p q r : Prog k} {a b : ℕ}

def SweepBound (p : Prog k) (extra : ℕ) : Prop :=
  ∀ M, UBP p M ((p.size + extra) * (2 * (M + p.size) + 5)) (M + p.size)

theorem SweepBound.straight (h : p.Checked 0) : SweepBound p 0 := by
  intro M
  simpa using h.loops.resources p M

theorem SweepBound.seq (hp : SweepBound p a) (hq : SweepBound q b) :
    SweepBound (Prog.seq p q) (a+b) := by
  intro M
  have h := (hp M).seq (hq (M+p.size))
  rw [size_seq]
  apply h.mono
  · rw [show p.size + q.size + (a+b) = p.size + a + (q.size + b) by omega, Nat.add_mul (p.size+a) (q.size+b)]
    apply Nat.add_le_add <;> apply Nat.mul_le_mul_left <;> omega
  · omega

theorem SweepBound.pre (hp : p.Checked 0) (hq : SweepBound q b) :
    SweepBound (Prog.seq p q) b := by simpa using (SweepBound.straight hp).seq hq

theorem SweepBound.post (hp : SweepBound p a) (hq : q.Checked 0) :
    SweepBound (Prog.seq p q) a := hp.seq (.straight hq)

/-- The prologue establishes the template lengths needed by a counted block.
The block preserves the global length cap. -/
theorem SweepBound.block (hp : p.Checked 0) (hr : r.Checked 0)
    (hq : ∀ (M : ℕ) (ℓ : Fin k → ℕ), (∀ i, ℓ i ≤ M) →
      (∀ i, q.lenBoundT (p.lenBoundT ℓ) i ≤ M+p.size) ∧
      q.timeBoundT (p.lenBoundT ℓ) ≤ (2*(M+p.size)+3)*a) :
    SweepBound (Prog.seq p (Prog.seq q r)) a := by
  intro M ℓ hℓ
  obtain ⟨ht,hl⟩ := SweepBound.straight hp M ℓ hℓ
  obtain ⟨hl',ht'⟩ := hq M ℓ hℓ
  obtain ⟨ht'',hl''⟩ := SweepBound.straight hr (M+p.size) _ hl'
  simp only [size_seq, timeBoundT, lenBoundT]
  refine ⟨(Nat.add_le_add ht (Nat.add_le_add ht' ht'')).trans ?_, fun i => (hl'' i).trans ?_⟩
  · rw [Nat.mul_comm _ a, show p.size + (q.size + r.size) + a =
        (p.size+0) + (a + (r.size+0)) + q.size by omega,
        Nat.add_mul _ q.size, Nat.add_mul (p.size+0) (a+(r.size+0)), Nat.add_mul a (r.size+0)]
    apply le_trans _ (Nat.le_add_right ..)
    refine Nat.add_le_add ?_ (Nat.add_le_add ?_ ?_) <;> apply Nat.mul_le_mul_left <;> omega
  · omega

end SigabaNeo.Tape.Prog
