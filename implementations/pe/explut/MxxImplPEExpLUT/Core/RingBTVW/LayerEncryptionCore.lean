import MxxImplPEExpLUT.Core.RingBTVW.LayerEncryption

/-! Algebraic meaning of the indexed ciphertext fields emitted by the deterministic tape core. -/
namespace AdvancedEncryption.RingBTVW.LayerProgram.Encryption

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
  Matrix Fresh Cslib
open AdvancedEncryption.RingBTVW.Prog PE.BranchingProgram

variable {N K k n : ℕ} (hk : 2^K < 2^k) (c : Conf N K k)
local instance : Enum (paramsAt (N := N) n hk).Attr := inferInstanceAs (Enum (Input n))
local instance : Enum (paramsAt (N := N) n hk).ctBits.Index :=
  inferInstanceAs (Enum (Fin 2 × Fresh.Col k × Fin k × Fin N))

def randomMatrixCodec (n : ℕ) := FixedEnc.fun (α := Input n)
  (matTEnc (N := N) (K := K) (Fin c.d) (Fresh.Col k))

def errorCodec (n : ℕ) := FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
  (matEnc (N := N) (K := K) (Fin 1) (Fresh.Col k))

def ciphertextCodec (n : ℕ) :=
  ((FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr) (matEnc (N := N) (K := K) (Fin 2) (Fresh.Col k))).prod
    ((matEnc (Fin 1) (Fin c.d)).prod ((matEnc (Fin 1) (TrapCol k)).prod
      ((FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
        (matEnc (Fin 1) (Fresh.Col k))).prod (ringEnc N K))))).comap
    (fun ct : Ciphertext (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k) => (ct.Ψ, ct.c₀, ct.c₁, ct.cj, ct.κ)) (fun a b h => by
      cases a; cases b; simp only [Prod.mk.injEq] at h
      obtain ⟨h1, h2, h3, h4, h5⟩ := h; subst h1 h2 h3 h4 h5; rfl)

theorem qB_psi (hN : 0 < N) (hK : 0 < K) {d : ℕ} (B₀ c₀ : Matrix (Fin 1) (Fin d) (Rg N K))
    (rr : (paramsAt (N := N) n hk).Attr × RingBTVW.Fresh.Col k → (Fin d → Bool)) (i : Fin (n*8)) (x : Bool)
    (rest : List Bool) :
    Prog.qB N K (2 * k) (gswW N K k) x
      (Prog.rowsB N K d (2 * k) ((List.finRange d).flatMap fun a => (ringEnc N K).enc (B₀ 0 a))
        ((List.finRange d).flatMap fun a => (ringEnc N K).enc (c₀ 0 a))
        (((Enum.list (α := RingBTVW.Fresh.Col k)).map fun col => rr (i, col)).flatMap
          (colWord (N := N) (K := K) d) ++ rest)).1
      (Prog.rowsB N K d (2 * k) ((List.finRange d).flatMap fun a => (ringEnc N K).enc (B₀ 0 a))
        ((List.finRange d).flatMap fun a => (ringEnc N K).enc (c₀ 0 a))
        (((Enum.list (α := RingBTVW.Fresh.Col k)).map fun col => rr (i, col)).flatMap
          (colWord (N := N) (K := K) d) ++ rest)).2.1 =
      (matEnc (N := N) (K := K) (Fin 2) (RingBTVW.Fresh.Col k)).enc
        (gswPK B₀ c₀ * rMat (S := paramsAt (N := N) n hk) (R := Rg N K) rr i + bitR (R := Rg N K) x • (paramsAt (N := N) n hk).Γ.G) := by
  have hL : ((Enum.list (α := RingBTVW.Fresh.Col k)).map fun col => rr (i, col)).length = 2 * k := by
    rw [List.length_map, len_enum_col]
  rw [rowsB_enc hN hK _ _ _ hL]
  have hrow : ∀ (r : Fin 2),
      (((Enum.list (α := RingBTVW.Fresh.Col k)).map fun col => rr (i, col)).flatMap fun f =>
        (ringEnc N K).enc (∑ a, bitVal (f a) * (if r = 0 then B₀ 0 a else c₀ 0 a))) =
      (Enum.list (α := RingBTVW.Fresh.Col k)).flatMap
        (fun col => (ringEnc N K).enc ((gswPK B₀ c₀ * rMat (S := paramsAt (N := N) n hk) (R := Rg N K) rr i) r col)) := by
    intro r
    rw [List.flatMap_map]
    congr 1
    funext col
    congr 1
    simp only [Matrix.mul_apply, gswPK, rMat, Matrix.of_apply]
    exact Finset.sum_congr rfl fun a _ => mul_comm _ _
  have h0 := hrow 0
  have h1 := hrow 1
  simp only [if_true, show ((1 : Fin 2) = 0) = False from by decide, if_false] at h0 h1
  rw [qB_eq _ _ _ _ (by rw [length_flatMap_constE _ _ (fun _ _ => len_enc _), hL])
    (by rw [length_flatMap_constE _ _ (fun _ _ => len_enc _), hL]), h0, h1, ← matEnc2_eq]
  cases x
  · simp [bitR]
  · simp only [bitR, if_true, one_smul, if_true]
    rw [matEnc2_add]
    exact congrArg (addRW _ _ _) (gswW_enc hk).symm

theorem rmTEnc_cols (c : Conf N K k) (rr : (paramsAt (N := N) n hk).Attr × RingBTVW.Fresh.Col k → (Fin c.d → Bool)) :
    (randomMatrixCodec c n).enc (rMat (S := paramsAt (N := N) n hk) (R := Rg N K) rr) =
      (List.finRange (n*8)).flatMap fun (i : Fin (n*8)) =>
        ((Enum.list (α := RingBTVW.Fresh.Col k)).map fun col => rr (i, col)).flatMap
          (colWord (N := N) (K := K) c.d) := by
  show ((List.finRange (n*8)).map (fun (i : Fin (n*8)) => rMat (S := paramsAt (N := N) n hk) (R := Rg N K) rr i)).flatMap
    (matTEnc (Fin c.d) (RingBTVW.Fresh.Col k)).enc = _
  simp only [List.flatMap_map, matTEnc_enc, colWord, rMat, Matrix.of_apply]
  rfl

/-- **The ten Ring-GSW ciphertexts**, matrix by matrix. -/
theorem iStepB_list (hN : 0 < N) (hK : 0 < K) {d : ℕ} (B₀ c₀ : Matrix (Fin 1) (Fin d) (Rg N K))
    (rr : (paramsAt (N := N) n hk).Attr × RingBTVW.Fresh.Col k → (Fin d → Bool)) (xb : Fin (n*8) → Bool) :
    ∀ (l : List (Fin (n*8))) (out rest xr : List Bool),
      (Prog.iStepB N K d (2 * k) ((List.finRange d).flatMap fun a => (ringEnc N K).enc (B₀ 0 a))
        ((List.finRange d).flatMap fun a => (ringEnc N K).enc (c₀ 0 a)) (gswW N K k))^[l.length]
        (out, (l.flatMap fun (i : Fin (n*8)) => ((Enum.list (α := RingBTVW.Fresh.Col k)).map
          fun col => rr (i, col)).flatMap (colWord (N := N) (K := K) d)) ++ rest, l.map xb ++ xr) =
      ((out ++ l.flatMap fun (i : Fin (n*8)) => (matEnc (N := N) (K := K) (Fin 2) (RingBTVW.Fresh.Col k)).enc
          (gswPK B₀ c₀ * rMat (S := paramsAt (N := N) n hk) (R := Rg N K) rr i + bitR (R := Rg N K) (xb i) •
            (paramsAt (N := N) n hk).Γ.G)).drop (l.length * (2 * (2 * k) * (N * K))), rest, xr)
  | [], out, rest, xr => by simp
  | i :: l, out, rest, xr => by
    rw [List.length_cons, Function.iterate_succ_apply]
    have hstep := qB_psi (n := n) hk hN hK B₀ c₀ rr i (xb i)
      ((l.flatMap fun (i : Fin (n*8)) => ((Enum.list (α := RingBTVW.Fresh.Col k)).map
        fun col => rr (i, col)).flatMap (colWord (N := N) (K := K) d)) ++ rest)
    have hrows := rowsB_enc hN hK (fun a => B₀ 0 a) (fun a => c₀ 0 a)
      ((Enum.list (α := RingBTVW.Fresh.Col k)).map fun col => rr (i, col))
      (by rw [List.length_map, len_enum_col])
      ((l.flatMap fun (i : Fin (n*8)) => ((Enum.list (α := RingBTVW.Fresh.Col k)).map
        fun col => rr (i, col)).flatMap (colWord (N := N) (K := K) d)) ++ rest)
    simp only [Prog.iStepB, List.flatMap_cons, List.map_cons, List.cons_append, List.append_assoc,
      hd_cons, List.tail_cons]
    rw [hstep, takeD_of_length' (len_matEnc2 _), hrows, iStepB_list hN hK B₀ c₀ rr xb l,
      reg_shiftW _ _ _ (len_matEnc2 _)]

def psiEntries {n : ℕ} (Ψ : Fin (n*8) → Matrix (Fin 2) (RingBTVW.Fresh.Col k) (Rg N K)) : List (Rg N K) :=
  (List.finRange (n*8)).flatMap fun i => (List.finRange 2).flatMap fun a =>
    (Enum.list (α := RingBTVW.Fresh.Col k)).map fun col => Ψ i a col

theorem psiWord_eq (Ψ : Fin (n*8) → Matrix (Fin 2) (RingBTVW.Fresh.Col k) (Rg N K)) :
    (FixedEnc.fun (α := Fin (n*8)) (matEnc (N := N) (K := K) (Fin 2) (RingBTVW.Fresh.Col k))).enc Ψ =
      (psiEntries Ψ).flatMap (ringEnc N K).enc := by
  show ((List.finRange (n*8)).map Ψ).flatMap (fun M => ((List.finRange 2).map (fun r => M r)).flatMap
    (fun row => ((Enum.list (α := RingBTVW.Fresh.Col k)).map row).flatMap (ringEnc N K).enc)) = _
  simp only [psiEntries, List.flatMap_map, List.flatMap_assoc]

theorem len_psiEntries (Ψ : Fin (n*8) → Matrix (Fin 2) (RingBTVW.Fresh.Col k) (Rg N K)) :
    (psiEntries Ψ).length = (n*8) * (2 * (2 * k)) := by
  simp [psiEntries, List.length_flatMap, len_enum_col]
  ring <;> simp

theorem psiBits_eq (Ψ : Fin (n*8) → Matrix (Fin 2) (RingBTVW.Fresh.Col k) (Rg N K)) :
    (psiEntries Ψ).flatMap (entryBits k) =
      (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).map
        fun j => coeffBool (Ψ j.1) j.2 := by
  show _ = ((List.finRange (n*8)).product ((List.finRange 2).product ((Enum.list (α := RingBTVW.Fresh.Col k)).product
    ((List.finRange k).product (List.finRange N))))).map fun j => coeffBool (Ψ j.1) j.2
  simp only [psiEntries, List.flatMap_assoc, List.flatMap_map, entryBits, List.product, List.map_flatMap,
    List.map_map, coeffBool]
  rfl

theorem bitsOf_eq (Ψ : (paramsAt (N := N) n hk).Attr → Matrix (Fin 2) (RingBTVW.Fresh.Col k) (Rg N K))
    (j : (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index) :
    bitsOf (paramsAt (N := N) n hk) Ψ j = bitR (R := Rg N K) (coeffBool (Ψ j.1) j.2) :=
  coeffBits_isBoolean hk.le (Fin 2) (Ψ j.1) j.2

/-- **The encodings `c_j`**, along a list of indices. -/
theorem jStepE_list (s : Rg N K) (Ψ : (paramsAt (N := N) n hk).Attr → Matrix (Fin 2) (RingBTVW.Fresh.Col k) (Rg N K))
    (Bj ej : (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index →
      Matrix (Fin 1) (RingBTVW.Fresh.Col k) (Rg N K)) :
    ∀ (l : List ((paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)) (out rz rb re : List Bool),
      (Tape.Prog.jStepE N K (2 * k) ((ringEnc N K).enc s) (gadW N K k))^[l.length]
        (out, l.map (fun j => coeffBool (Ψ j.1) j.2) ++ rz,
          l.flatMap (fun j => (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc (Bj j)) ++ rb,
          l.flatMap (fun j => (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc (ej j)) ++ re) =
      ((out ++ l.flatMap (fun j => (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc
          (scalar s * (Bj j - bitsOf (paramsAt (N := N) n hk) Ψ j • (paramsAt (N := N) n hk).Γ₁.G) + ej j))).drop
          (l.length * (1 * (2 * k) * (N * K))), rz, rb, re)
  | [], out, rz, rb, re => by simp
  | j :: l, out, rz, rb, re => by
    rw [List.length_cons, Function.iterate_succ_apply]
    simp only [List.map_cons, List.flatMap_cons, List.cons_append, List.append_assoc]
    rw [jStepE_enc hk, jStepE_list s Ψ Bj ej l, reg_shiftW _ _ _ (len_rowCE _), bitsOf_eq (n := n) hk]
    rfl

theorem input_bits_word (x : Growing.Attribute n) :
    Growing.encAttribute n x = (List.finRange (n*8)).map (inputBits x) := by
  rw [← input_encoding]
  exact List.ofFn_eq_map

set_option maxHeartbeats 16000000 in
/-- **The core of `Enc`**: on the words of the public key, the date, the message bit and the
coins (with `Rm = rMat rr`), and templates of the right lengths, the output register holds the word
of `encrypt mpk (inputBits x) b r`. -/
theorem encCore_out (hN : 0 < N) (hK : 0 < K) (mpk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k)) (x : Growing.Attribute n) (b : Bool)
    (r : EncCoins (paramsAt (N := N) n hk) (Fin c.d) (TrapCol k))
    (rr : (paramsAt (N := N) n hk).Attr × RingBTVW.Fresh.Col k → (Fin c.d → Bool)) (hRm : r.Rm = rMat (S := paramsAt (N := N) n hk) rr)
    (S : Store 120) (hS : ∀ i : Fin 120, 39 ≤ i.val → S i = [])
    (h0 : (S 0).length = ciphertextBits n hk c)
    (h1 : S 1 = (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc mpk.B₀)
    (h2 : S 2 = (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc mpk.B₁)
    (h3 : S 3 = (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
      (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc mpk.Bj)
    (h4 : S 4 = (ringEnc N K).enc mpk.p) (h5 : S 5 = Growing.encAttribute n x) (h6 : S 6 = [b])
    (h7 : S 7 = (ringEnc N K).enc r.s)
    (h8 : S 8 = (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc r.e₀)
    (h9 : S 9 = (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc r.e₁)
    (h10 : S 10 = (randomMatrixCodec c n).enc (rMat (S := paramsAt (N := N) n hk) (R := Rg N K) rr))
    (h11 : S 11 = (errorCodec (N := N) hk n).enc r.ej) (h12 : S 12 = (ringEnc N K).enc r.e')
    (t13 : (S 13).length = K) (t14 : (S 14).length = N) (t15 : S 15 = List.replicate (N * K) false)
    (t16 : (S 16).length = 1) (t17 : (S 17).length = 1) (t18 : (S 18).length = k)
    (t19 : (S 19).length = c.d) (t20 : (S 20).length = nTrap k) (t21 : (S 21).length = 2 * k)
    (t22 : (S 22).length = (n*8)) (t23 : S 23 = List.replicate (2 * k * (N * K)) false)
    (t24 : S 24 = List.replicate (2 * (2 * k) * (N * K)) false)
    (t25 : (S 25).length = 2 * (2 * k) * N) (t26 : (S 26).length = 2 * k * N)
    (t27 : (S 27).length = (n*8) * (2 * (2 * k))) (t28 : (S 28).length = (k - K) * N)
    (t29 : (S 29).length = rowCount (N := N) n hk) (t30 : (S 30).length = 1 * c.d * (N * K))
    (t31 : (S 31).length = c.d * N) (t32 : (S 32).length = 1 * nTrap k * (N * K))
    (t33 : (S 33).length = nTrap k * N)
    (t34 : S 34 = List.replicate ((n*8) * (2 * (2 * k) * (N * K))) false)
    (t35 : S 35 = List.replicate ((n*8) * (2 * (2 * k)) * (k * N)) false)
    (t36 : S 36 = List.replicate (rowCount (N := N) n hk * (1 * (2 * k) * (N * K))) false)
    (t37 : (S 37).length = N * K - K) (t38 : (S 38).length = k * (N * K)) :
    (Prog.run encCoreP S) 0 = (ciphertextCodec hk c n).enc (encrypt mpk (inputBits x) b r) := by
  have t15l : (S 15).length = N * K := by rw [t15, List.length_replicate]
  simp only [encCoreP, Prog.run_seq]
  rw [run_gadPh S (fun i hi => hS i (by omega)) t13 t14 t15l t18 (by rw [t23]; simp)
    (by rw [t24]; simp; ring) t38]
  have hd1 : (S 1).length = c.d * (N * K) := by rw [h1, len_rowEnc]; simp [Enum.list]
  have hd8 : (S 8).length = c.d * (N * K) := by rw [h8, len_rowEnc]; simp [Enum.list]
  rw [run_c0Ph _ (upd_blank (upd_blank (fun i hi => hS i (by omega)) _ (by decide) _) _ (by decide) _)
    (by simpa using t13) (by simpa using t14) (by simpa using t15l) (by simpa using t16)
    (by simpa using t17) (by simpa using t19) (by simpa using t30) (by simpa using t31)
    (by simp [h7, len_enc]) (by simpa using hd1) (by simpa using hd8)]
  have hT2 : (S 2).length = nTrap k * (N * K) := by rw [h2, len_rowEnc]
  have hT9 : (S 9).length = nTrap k * (N * K) := by rw [h9, len_rowEnc]
  rw [run_c1Ph _ (upd_blank (upd_blank (upd_blank (fun i hi => hS i (by omega)) _ (by decide) _) _
      (by decide) _) _ (by decide) _)
    (by simpa using t13) (by simpa using t14) (by simpa using t15l) (by simpa using t16)
    (by simpa using t17) (by simpa using t20) (by simpa using t32) (by simpa using t33)
    (by simp [h7, len_enc]) (by simpa using hT2) (by simpa using hT9)]
  rw [run_kapPh _ (upd_blank (upd_blank (upd_blank (upd_blank (fun i hi => hS i (by omega)) _
      (by decide) _) _ (by decide) _) _ (by decide) _) _ (by decide) _)
    (by simp [hS]) (by simpa using t13) (by simpa using t14) (by simpa using t15l)
    (by simp [h7, len_enc]) (by simp [h4, len_enc]) (by simp [h12, len_enc])]
  have hgl : (gswW N K k).length = 2 * (2 * k) * (N * K) := by
    rw [← gswW_enc hk, len_matEnc2]
  rw [run_psiPh (d := c.d) (L := 2 * k) _ (upd_blank (upd_blank (upd_blank (upd_blank (upd_blank
      (fun i hi => hS i (by omega)) _ (by decide) _) _ (by decide) _) _ (by decide) _) _
      (by decide) _) _ (by decide) _)
    (by simp [hS]) (by simpa using t13) (by simpa using t14) (by simpa using t15)
    (by simpa using t19) (by simpa using t21) (by simpa using t23) (by simpa using t24)
    (by simpa using t25) (by simpa using hgl)]
  rw [run_zPh (P := (k - K) * N) _ ?z1 ?z2 ?z3 ?z4 ?z5 ?z6]
  case z1 =>
    repeat (refine upd_blank ?_ _ (by decide) _)
    exact fun i hi => hS i (by omega)
  case z2 => simp [hS]
  case z3 => simpa using t13
  case z4 => simpa using t14
  case z5 => simpa using t15l
  case z6 => simpa using t28
  have hgad : (gadW N K k).length = 2 * k * N * K := by rw [length_gadW]; ring
  rw [run_cjPh (L := 2 * k) _ ?j1 ?j2 ?j3 ?j4 ?j5 ?j6 ?j7 ?j8 ?j9 ?j10 ?j11]
  case j1 =>
    repeat (refine upd_blank ?_ _ (by decide) _)
    exact fun i hi => hS i (by omega)
  case j2 => simpa using t13
  case j3 => simpa using t14
  case j4 => simpa using t15l
  case j5 => simpa using t16
  case j6 => simpa using t17
  case j7 => simpa using t21
  case j8 => simp [t23]; try ring
  case j9 => simpa using t26
  case j10 => simp [h7, len_enc]
  case j11 => simpa using hgad
  rw [run_ctPh_out _ (by simp [hS]) (by simp [hS])]
  simp (config := { decide := true }) only [Function.update_apply, ite_true, ite_false]
  have hKk : K ≤ k := ((Nat.pow_lt_pow_iff_right (by norm_num)).mp hk).le
  set Ψ := gswCts mpk (inputBits x) r with hΨ
  have hc0 : addRW (c.d * N) K (matMulW N K 1 1 c.d (S 7) (S 1)) (S 8) =
      (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc (scalar r.s * mpk.B₀ + r.e₀) := by
    rw [h7, h1, h8]
    convert row_affine (ι := Fin c.d) r.s mpk.B₀ r.e₀ using 3 <;> simp [Enum.list]
  have hc1 : addRW (nTrap k * N) K (matMulW N K 1 1 (nTrap k) (S 7) (S 2)) (S 9) =
      (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc (scalar r.s * mpk.B₁ + r.e₁) := by
    rw [h7, h2, h9]; exact row_affine (ι := TrapCol k) r.s mpk.B₁ r.e₁
  have hkap : kapW N K (S 7) (S 4) (S 12) (S 6) (S 15) (S 37) = (ringEnc N K).enc
      (r.s * mpk.p + r.e' + (if b then (paramsAt (N := N) n hk).half else 0)) := by
    rw [h7, h4, h12, h6, t15]; exact kap_word hk hN hK _ _ _ b _ t37
  have hpsi : ((Prog.iStepB N K c.d (2 * k) (S 1)
      (addRW (c.d * N) K (matMulW N K 1 1 c.d (S 7) (S 1)) (S 8)) (gswW N K k))^[(S 22).length]
      (S 34, S 10, S 5)).1 =
      (FixedEnc.fun (α := Fin (n*8)) (matEnc (N := N) (K := K) (Fin 2) (RingBTVW.Fresh.Col k))).enc Ψ := by
    rw [hc0, h1, flatMap_enc_row, flatMap_enc_row, h10, rmTEnc_cols (n := n) hk c rr, h5, input_bits_word, t22,
      t34]
    have := iStepB_list (n := n) hk hN hK mpk.B₀ (scalar r.s * mpk.B₀ + r.e₀) rr
      (inputBits x) (List.finRange (n*8))
      (List.replicate ((n*8) * (2 * (2 * k) * (N * K))) false) [] []
    simp only [List.append_nil, List.length_finRange] at this
    rw [this, List.drop_left' (by simp)]
    show _ = ((List.finRange (n*8)).map (fun i : Fin (n*8) => Ψ i)).flatMap _
    rw [List.flatMap_map]
    dsimp only
    simp only [hΨ, gswCts, hRm]
  have hz : ((Prog.eStepC N K ((k - K) * N))^[(S 27).length]
      (S 35, (FixedEnc.fun (α := Fin (n*8)) (matEnc (N := N) (K := K) (Fin 2) (RingBTVW.Fresh.Col k))).enc
        (fun i : Fin (n*8) => Ψ i))).1 =
      (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).map
        fun j => coeffBool (Ψ j.1) j.2 := by
    have := eStepC_list (N := N) (K := K) hKk (psiEntries (fun i : Fin (n*8) => Ψ i)) (S 35) []
    rw [List.append_nil] at this
    rw [psiWord_eq, t27, ← len_psiEntries (fun i : Fin (n*8) => Ψ i), this, t35,
      List.drop_left' (by simp [len_psiEntries])]
    exact psiBits_eq (n := n) hk (fun i : Fin (n*8) => Ψ i)
  have hcj : ((Prog.jStepE N K (2 * k) (S 7) (gadW N K k))^[(S 29).length]
      (S 36, (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).map
        (fun j => coeffBool (Ψ j.1) j.2), S 3, S 11)).1 =
      (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
        (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc
        (fun j => scalar r.s * (mpk.Bj j - bitsOf (paramsAt (N := N) n hk) Ψ j • (paramsAt (N := N) n hk).Γ₁.G) +
          r.ej j) := by
    have := jStepE_list (n := n) hk r.s Ψ mpk.Bj r.ej
      (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index))
      (List.replicate (rowCount (N := N) n hk * (1 * (2 * k) * (N * K))) false) [] [] []
    simp only [List.append_nil] at this
    rw [h7, h3, h11, t29, t36]
    have e3 : (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
        (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc mpk.Bj =
        (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).flatMap
          (fun j => (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc (mpk.Bj j)) := by
      rw [fun_enc_eq, List.flatMap_map]
    have e11 : (errorCodec (N := N) hk n).enc r.ej =
        (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).flatMap
          (fun j => (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k)).enc (r.ej j)) := by
      rw [errorCodec, fun_enc_eq, List.flatMap_map]
    have hJ : (Enum.list (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)).length =
        rowCount (N := N) n hk := rfl
    rw [e3, e11, ← hJ]
    refine (congrArg Prod.fst this).trans ?_
    dsimp only
    rw [List.drop_left' (by simp only [List.length_replicate]; rfl), fun_enc_eq, List.flatMap_map]
  rw [hpsi]
  erw [hz]
  rw [hcj, hc0, hc1, hkap]
  set A := (FixedEnc.fun (α := Fin (n*8)) (matEnc (N := N) (K := K) (Fin 2) (RingBTVW.Fresh.Col k))).enc Ψ
  set B := (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).enc (scalar r.s * mpk.B₀ + r.e₀)
  set C := (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).enc (scalar r.s * mpk.B₁ + r.e₁)
  set D := (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
    (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).enc
    (fun j => scalar r.s * (mpk.Bj j - bitsOf (paramsAt (N := N) n hk) Ψ j • (paramsAt (N := N) n hk).Γ₁.G) + r.ej j)
  set E := (ringEnc N K).enc (r.s * mpk.p + r.e' + (if b then (paramsAt (N := N) n hk).half else 0))
  have lA := (FixedEnc.fun (α := Fin (n*8)) (matEnc (N := N) (K := K) (Fin 2) (RingBTVW.Fresh.Col k))).length Ψ
  have lB := (matEnc (N := N) (K := K) (Fin 1) (Fin c.d)).length (scalar r.s * mpk.B₀ + r.e₀)
  have lC := (matEnc (N := N) (K := K) (Fin 1) (TrapCol k)).length (scalar r.s * mpk.B₁ + r.e₁)
  have lD := (FixedEnc.fun (α := (paramsAt (N := N) n hk).Attr × (paramsAt (N := N) n hk).ctBits.Index)
    (matEnc (N := N) (K := K) (Fin 1) (RingBTVW.Fresh.Col k))).length
    (fun j => scalar r.s * (mpk.Bj j - bitsOf (paramsAt (N := N) n hk) Ψ j • (paramsAt (N := N) n hk).Γ₁.G) + r.ej j)
  have lf : ∀ n, (Enum.list (α := Fin n)).length = n := fun n => by simp [Enum.list]
  have eA : (S 34).length = A.length := by
    rw [t34, List.length_replicate, lA, lf, lf, len_enum_col]; ring
  have eB : (S 30).length = B.length := by
    rw [t30, lB, lf, lf]; ring
  have eC : (S 32).length = C.length := by
    rw [t32, lC, lf]; ring
  have eD : (S 36).length = D.length := by
    rw [t36, List.length_replicate, lD, lf, len_enum_col]; unfold rowCount; ring_nf <;> ac_rfl
  have eE : (S 15).length = E.length := by rw [t15l, len_enc]
  have hR : (S 0).length = A.length + B.length + C.length + D.length + E.length := by
    rw [← eA, ← eB, ← eC, ← eD, ← eE, h0, t34, t30, t32, t36, t15l, ciphertextBits, Nat.mul_comm 8 n]
    simp
  rw [eA, eB, eC, eD, eE, takeD_of_length, takeD_of_length, takeD_of_length, takeD_of_length,
    takeD_of_length, reg5 _ _ _ _ _ _ hR]
  rfl

end AdvancedEncryption.RingBTVW.LayerProgram.Encryption
