import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerSegmentClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.PE.TapeBanks

/-- A uniform bound on the lengths used in the clock recurrence survives this program. -/
def KeepsCapacity (p : Tape.Prog k) (M : ℕ) : Prop :=
  ∀ l : Fin k → ℕ, (∀ j, l j ≤ M) → ∀ j, p.lenBoundT l j ≤ M

namespace KeepsCapacity

theorem seq {p q : Tape.Prog k} {M} (a : KeepsCapacity p M) (b : KeepsCapacity q M) :
    KeepsCapacity (p.seq q) M := fun l h => b _ (a l h)

theorem map {p : Tape.Prog k} {M} (a : KeepsCapacity p M) (e : Fin k ↪ Fin m) :
    KeepsCapacity (p.map e) M := by
  intro l h j
  rw [Tape.Prog.lenBoundT_map]
  rcases embedF_cases e l _ j with ⟨_,eq⟩ | ⟨i,_,eq⟩
  · exact eq.trans_le (h j)
  · exact eq.trans_le (a _ (fun i => h (e i)) i)

theorem copy (a b : Fin k) (M : ℕ) : KeepsCapacity (.prim (.copy a b)) M :=
  fun _ h => Tape.Sym.lenBoundT_le_const _ (show (Tape.Prog.prim (.copy a b)).NoGrow from rfl) h

theorem ringCode (c : Code) (M : ℕ) : KeepsCapacity (compile c).flat M :=
  fun _ h => Tape.Sym.lenBoundT_le_const _ (noGrow_flat_compile c) h

theorem literal (i : Fin k) (w : List Bool) (hM : w.length ≤ M) :
    KeepsCapacity (Tape.Prog.putW i w) M := by
  intro l h j
  rw [Tape.Prog.lenBoundT_putW]
  by_cases eq : j = i <;> simp_all

theorem left {p : Tape.Prog 247} (h : KeepsCapacity p M) : KeepsCapacity (first 105 p) M :=
  h.map ⟨_,Fin.castAdd_injective ..⟩

theorem right {p : Tape.Prog 105} (h : KeepsCapacity p M) : KeepsCapacity (second 247 p) M :=
  h.map ⟨_,Fin.natAdd_injective ..⟩

end KeepsCapacity

theorem product_capacity (D : Dims) (j M : ℕ) (room : 2*D.N ≤ M) :
    KeepsCapacity (first 105 (productAddress D j)) M := by
  have step b : KeepsCapacity (addressRound D j b) M := by
    unfold addressRound
    split
    · apply KeepsCapacity.seq _ (KeepsCapacity.ringCode _ M)
      apply KeepsCapacity.literal
      rw [List.length_replicate]
      exact (Nat.mod_lt _ (by have := D.N_pos; omega)).le.trans room
    · exact KeepsCapacity.copy _ _ M
  have many b : KeepsCapacity (rounds D j b) M := by
    induction b with
    | zero => exact KeepsCapacity.copy _ _ M
    | succ b ih => exact ih.seq ((KeepsCapacity.ringCode _ M).seq (step b))
  exact ((KeepsCapacity.ringCode _ M).seq ((KeepsCapacity.ringCode _ M).seq (many D.b))).left

/-- Capacity at the entry of each physical layer, including the terminal layer. -/
theorem traversal_capacity (D : Dims) (bits t M : ℕ) (room : 1+2*D.N ≤ M)
    (coeff : ∀ i ≤ t, ∀ j < 2^D.b, KeepsCapacity (coefficientProgram D bits t i j) M) :
    ∀ i ≤ t+1, KeepsCapacity (traverse D bits t i) M := by
  have addr i (hi : i ≤ t) j (hj : j < 2^D.b) : KeepsCapacity (addAddress D bits t i j) M := by
    refine (product_capacity D j M (by omega)).seq ?_
    exact (KeepsCapacity.copy _ _ M).seq ((coeff i hi j hj).right.seq
      ((KeepsCapacity.copy _ _ M).seq (KeepsCapacity.ringCode _ M).left))
  have sums i (hi : i ≤ t) : ∀ j ≤ 2^D.b, KeepsCapacity (addressSum D bits t i j) M := by
    intro j
    induction j with
    | zero => intro _; exact KeepsCapacity.copy _ _ M
    | succ j ih => intro hj; exact (ih (by omega)).seq (addr i hi j (by omega))
  intro i
  induction i with
  | zero => intro _; exact KeepsCapacity.copy _ _ M
  | succ i ih =>
    intro hi
    exact (ih (by omega)).seq ((KeepsCapacity.ringCode _ M).left.seq
      ((sums i (by omega) _ le_rfl).seq (KeepsCapacity.ringCode _ M).left))

/-- Composing the full traverse and final decoding preserves one capacity for every layer
if the coefficient computations fit that capacity on their own tape bank. -/
theorem decryption_capacity (D : Dims) (bits t M : ℕ) (room : 1+2*D.N ≤ M)
    (coeff : ∀ i ≤ t, ∀ j < 2^D.b, KeepsCapacity (coefficientProgram D bits t i j) M) :
    KeepsCapacity (decryptFields D bits t) M := by
  have layers := traversal_capacity D bits t M room coeff
  have g : EncW.gD D ≤ 1+2*D.N := Nat.add_le_add_left (Nat.div_le_self ..) _
  exact (layers _ le_rfl).seq (((KeepsCapacity.literal _ _ (by simpa using g.trans room)).seq
    (KeepsCapacity.ringCode _ M)).left)

end AdvancedEncryption.ExpLUT.LayerFamily.Address
