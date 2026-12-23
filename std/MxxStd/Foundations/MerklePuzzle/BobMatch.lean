import MxxStd.Foundations.MerklePuzzle.AliceTwo
import MxxStd.Machines.Prog.FrameMatch

/-!
# Bob's matching phase in the Merkle-puzzle protocol

Bob's closed phase after his points `ys` are drawn and hashed into tags `b`: the tape program
`SigabaNeo.Tape.Prog.pairP` (`28` tapes, `SigabaNeoStd.Machines.Prog.FrameMatch`), which finds
`r = firstMatch a b` and writes Bob's output word `encodeTuple [msg₂ r, bobOut ys r]`.

**Tape conventions** (all other tapes blank, `bobStore`):

* tape `0`: Bob's input word `encodeTuple [pw κ, msg₁ a]` (`msg₁ a = encodeTuple (List.ofFn a)`);
* tape `2`: Bob's tags `msg₁ b = encodeTuple (List.ofFn b)`;
* tape `3`: Bob's points `state ys = encodeTuple (List.ofFn fun j => encodePoint (ys j))`;
* tape `1` (output, at the end): `encodeTuple [msg₂ (firstMatch a b), bobOut ys (firstMatch a b)]`.

The other tapes end with scratch contents; only tape `1` is specified.

## Main results

* `run_bobMatch`: the pure semantics: tape `1` ends with Bob's output word (for `0 < κ`).
* `bobMatch_runsWords`: the compiled closed machine `Tape.Prog.compile pairP` in the word
  specification of cslib-frontier (`MultiTapePTM.RunsWords`), from `bobStore` with words at most `M`
  long, within `600000 (M + 1)⁴` steps; with `RunsWords.ofClosed` it is a phase of a machine with
  channels. `maxLen_bobStore_le` bounds `M` when every tag is at most `T` bits long.
-/

namespace SigabaNeo.MerklePuzzle.MachineSpec

open Cslib SigabaNeo SigabaNeo.Tape

theorem firstMatch_eq_matchPair {n : ℕ} (a b : Fin n → List Bool) :
    firstMatch a b = Prog.matchPair a b := rfl

/-- The start store of Bob's matching phase. -/
def bobStore {κ : ℕ} (a b : Fin κ → List Bool) (ys : Points κ) : Store 28 :=
  Prog.pairStore (encodeTuple [pw κ, msg₁ a]) (msg₁ b) (state ys)

/-- **Bob's matching phase**: tape `1` ends with `encodeTuple [msg₂ r, bobOut ys r]`,
`r = firstMatch a b`. -/
theorem run_bobMatch {κ : ℕ} (hκ : 0 < κ) (a b : Fin κ → List Bool) (ys : Points κ) :
    Prog.run Prog.pairP (bobStore a b ys) 1 =
      encodeTuple [msg₂ (firstMatch a b), bobOut ys (firstMatch a b)] := by
  obtain ⟨n, rfl⟩ : ∃ n, κ = n + 1 := ⟨κ - 1, by omega⟩
  have h := Prog.run_pairP (pw (n + 1)) (by simp [pw]) a b (fun j => encodePoint (ys j))
  rw [← firstMatch_eq_matchPair] at h
  rw [bobStore, msg₁, msg₁, state, h]
  rcases firstMatch a b with _ | ⟨i, j⟩
  · simp [Prog.pairMsg, Prog.pairKey, msg₂, bobOut, abortKey]
  · rfl

/-- A bound on the words of `bobStore` when every tag is at most `T` bits long. -/
theorem maxLen_bobStore_le {κ : ℕ} (a b : Fin κ → List Bool) (ys : Points κ) (T : ℕ)
    (ha : ∀ i, (a i).length ≤ T) (hb : ∀ j, (b j).length ≤ T) :
    maxLen (bobStore a b ys) ≤ 2 * κ + 2 * (κ * (2 * T + 1)) + 2 + κ * (2 * (2 * Nat.size κ) + 1) := by
  have hA : (msg₁ a).length ≤ κ * (2 * T + 1) := by
    simpa [msg₁] using length_encodeTuple_le_of_forall T (List.ofFn a)
      (fun u hu => by obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hu; exact ha i)
  have hB : (msg₁ b).length ≤ κ * (2 * T + 1) := by
    simpa [msg₁] using length_encodeTuple_le_of_forall T (List.ofFn b)
      (fun u hu => by obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hu; exact hb i)
  have hY := length_state_le ys
  have hx : (encodeTuple [pw κ, msg₁ a]).length = 2 * κ + 1 + (2 * (msg₁ a).length + 1) := by
    simp [pw, encodeTuple]
  refine maxLen_update_le _ _ _ (maxLen_update_le _ _ _ (maxLen_update_le _ _ _ ?_ ?_) ?_) ?_
  · simp [maxLen]
  · rw [hx]; omega
  · omega
  · omega

/-- **Bob's matching phase as a closed phase** (`RunsWords`, for `RunsWords.ofClosed`): from
`bobStore a b ys` with words at most `M` long, the compiled program realizes the point mass at
the final store, whose tape `1` is Bob's output word (`run_bobMatch`), within
`600000 (M + 1)⁴` steps. -/
theorem bobMatch_runsWords {κ : ℕ} (a b : Fin κ → List Bool) (ys : Points κ) (x : List Bool)
    (M : ℕ) (hM : maxLen (bobStore a b ys) ≤ M) (out₀ : List Bool) :
    (Prog.compile Prog.pairP).RunsWords x (bobStore a b ys) out₀ (600000 * (M + 1) ^ 4)
      (ProbOracleComp.sample (pure (Prog.run Prog.pairP (bobStore a b ys)))) id (fun _ => []) :=
  Prog.compile_pairP_runsWords x _ M hM out₀

end SigabaNeo.MerklePuzzle.MachineSpec
