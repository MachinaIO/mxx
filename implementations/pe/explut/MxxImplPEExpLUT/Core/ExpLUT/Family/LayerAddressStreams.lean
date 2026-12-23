import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerAddressRound

/-! Stream the round operands from the four serialized helper banks at each address. -/

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  AdvancedEncryption.ExpLUT.Prog Matrix
variable {D : Dims}

def loadOperands : Code := ofList [.mv 122 164 7, .mv 123 164 7, .mv 124 165 6,
  .mv 125 165 6, .mv 126 166 77, .mv 127 167 10]

noncomputable def rounds (D : Dims) (j : ℕ) : ℕ → Tape.Prog 247
  | 0 => .prim (.copy 0 0)
  | b+1 => .seq (rounds D j b) (.seq (XProg.flat (compile loadOperands)) (addressRound D j b))

/-- The word data of the rounds: the words of `H_{g_t}`, `H_{g_t^{-1}}`, `h_{g_t}`, `h_{g_t^{-1}}`,
the row families of `A^aut_t`, the family `c^aut_t`. -/
structure RData where
  width : ℕ
  Hf : ℕ → List (List Bool)
  Hi : ℕ → List (List Bool)
  hf : ℕ → List (List Bool)
  hi : ℕ → List (List Bool)
  A0 : ℕ → List (List (List Bool))
  A1 : ℕ → List (List (List Bool))
  cw : ℕ → List (List (List Bool))

/-- The word of a family of matrices from its row families. -/
def famMW (f₀ f₁ : List (List (List Bool))) : List Bool :=
  (List.zipWith (· ++ ·) (f₀.map List.flatten) (f₁.map List.flatten)).flatten

/-- The word of a family of vectors. -/
def famVW (f : List (List (List Bool))) : List Bool := (f.map List.flatten).flatten

/-- The streams from round `t` on. -/
def sH (rd : RData) (t : ℕ) : List Bool :=
  ((List.range' t (rd.width - t)).map fun s => (rd.Hf s).flatten ++ (rd.Hi s).flatten).flatten
def sh (rd : RData) (t : ℕ) : List Bool :=
  ((List.range' t (rd.width - t)).map fun s => (rd.hf s).flatten ++ (rd.hi s).flatten).flatten
def sA (rd : RData) (t : ℕ) : List Bool :=
  ((List.range' t (rd.width - t)).map fun s => famMW (rd.A0 s) (rd.A1 s)).flatten
def sc (rd : RData) (t : ℕ) : List Bool :=
  ((List.range' t (rd.width - t)).map fun s => famVW (rd.cw s)).flatten

theorem range'_succ_width {width t : ℕ} (ht : t < width) : List.range' t (width - t) = t :: List.range' (t + 1) (width - (t + 1)) := by
  rw [show width - t = (width - (t + 1)) + 1 by omega, List.range'_succ]

theorem sH_succ (rd : RData) {t : ℕ} (ht : t < rd.width) :
    sH rd t = (rd.Hf t).flatten ++ ((rd.Hi t).flatten ++ sH rd (t + 1)) := by
  rw [sH, range'_succ_width ht]; simp [sH]
theorem sh_succ (rd : RData) {t : ℕ} (ht : t < rd.width) :
    sh rd t = (rd.hf t).flatten ++ ((rd.hi t).flatten ++ sh rd (t + 1)) := by
  rw [sh, range'_succ_width ht]; simp [sh]
theorem sA_succ (rd : RData) {t : ℕ} (ht : t < rd.width) :
    sA rd t = famMW (rd.A0 t) (rd.A1 t) ++ sA rd (t + 1) := by
  rw [sA, range'_succ_width ht]; simp [sA]
theorem sc_succ (rd : RData) {t : ℕ} (ht : t < rd.width) :
    sc rd t = famVW (rd.cw t) ++ sc rd (t + 1) := by
  rw [sc, range'_succ_width ht]; simp [sc]

variable (D) in
/-- The word data represent the helper data `P`, `h`. -/
def RDOk (rd : RData) (P : AutPub (setting D)) (hd : AutData (setting D)) : Prop :=
  ∀ t < rd.width, RepM D (rd.Hf t) (P.Hf t) ∧ RepM D (rd.Hi t) (P.Hi t) ∧ RepV D (rd.hf t) (hd.hf t) ∧
    RepV D (rd.hi t) (hd.hi t) ∧ RepFV D (rd.A0 t) (fun d => P.Aaut t d 0) ∧
    RepFV D (rd.A1 t) (fun d => P.Aaut t d 1) ∧ RepFV D (rd.cw t) (hd.caut t)

theorem lenM {ms : List (List Bool)} {M : Matrix (Fin 2) (Col D.K) (Rg D)} (h : RepM D ms M) :
    ms.flatten.length = 4 * D.K * (D.N * D.K) := by rw [length_flatten_of h.wid, h.len]

theorem lenFV {f : List (List (List Bool))} {F : Dig D.K → Col D.K → Rg D} (h : RepFV D f F) :
    (famVW f).length = 2 * (2 * D.K) * D.K * (2 * D.K * (D.N * D.K)) := by
  rw [famVW, length_flatten_of (flatten_famV h.ok), List.length_map, h.len]

theorem lenFM {f₀ f₁ : List (List (List Bool))} {F₀ F₁ : Dig D.K → Col D.K → Rg D}
    (h₀ : RepFV D f₀ F₀) (h₁ : RepFV D f₁ F₁) :
    (famMW f₀ f₁).length = 2 * (2 * D.K) * D.K * (4 * D.K * (D.N * D.K)) := by
  rw [famMW, length_flatten_of (n := 4 * D.K * (D.N * D.K))]
  · simp [h₀.len, h₁.len]
  · intro x hx
    obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hx
    rw [List.getElem_zipWith, List.length_append, List.getElem_map, List.getElem_map,
      length_flatten_of ((h₀.ok _ (List.getElem_mem _)).2), (h₀.ok _ (List.getElem_mem _)).1,
      length_flatten_of ((h₁.ok _ (List.getElem_mem _)).2), (h₁.ok _ (List.getElem_mem _)).1]
    ring

/-- The template of a family of matrices (register `77`). -/
abbrev famMLen (D : Dims) : ℕ := 2 * (2 * D.K) * D.K * (4 * D.K * (D.N * D.K))

variable (D) in
/-- **The invariant of the bit loop** after `n` rounds. -/
structure RsInv (rd : RData) (P : AutPub (setting D)) (hd : AutData (setting D))
    (x : Matrix (Fin 2) (Col D.K) (Rg D) × (Col D.K → Rg D)) (j : ℕ) (w₀ : St)
    (n : ℕ) (w : St) : Prop where
  ec : EC D w
  r77 : w 77 = List.replicate (famMLen D) false
  s164 : w 164 = sH rd n
  s165 : w 165 = sh rd n
  s166 : w 166 = sA rd n
  s167 : w 167 = sc rd n
  l122 : (w 122).length = 4 * D.K * (D.N * D.K)
  l123 : (w 123).length = 4 * D.K * (D.N * D.K)
  l124 : (w 124).length = 2 * D.K * (D.N * D.K)
  l125 : (w 125).length = 2 * D.K * (D.N * D.K)
  l126 : (w 126).length = famMLen D
  l127 : (w 127).length = 2 * (2 * D.K) * D.K * (2 * D.K * (D.N * D.K))
  A : ∃ as, w 120 = as.flatten ∧ RepM D as (bitRounds P hd x j n).1
  c : ∃ cs, w 121 = cs.flatten ∧ RepV D cs (bitRounds P hd x j n).2
  fr : ∀ k : Fin 200, k ≠ 20 → (k.val < 80 ∨ (140 ≤ k.val ∧ (k.val < 164 ∨ 168 ≤ k.val))) → w k = w₀ k


theorem load_round {rd : RData} {P : AutPub (setting D)} {hd : AutData (setting D)}
    (hok : RDOk D rd P hd) {x j w₀ n w} (hn : n < rd.width) (h : RsInv D rd P hd x j w₀ n w) :
    ∃ w', ((XProg.flat (compile loadOperands)).seq (addressRound D j n)).run (enc D.N D.K w) =
      enc D.N D.K w' ∧ RsInv D rd P hd x j w₀ (n+1) w' := by
  obtain ⟨oHf, oHi, ohf, ohi, oA0, oA1, ocw⟩ := hok n hn
  have l7 : (w 7).length = 4 * D.K * (D.N * D.K) := by rw [h.ec.mat, List.length_replicate]
  have l6 : (w 6).length = 2 * D.K * (D.N * D.K) := by rw [h.ec.r6, List.length_replicate]
  have l10 : (w 10).length = 2 * (2 * D.K) * D.K * (2 * D.K * (D.N * D.K)) := by
    rw [h.ec.r10, List.length_replicate]
  have l77 : (w 77).length = famMLen D := by rw [h.r77, List.length_replicate]
  set u := Function.update (Function.update (Function.update
    (Function.update (Function.update (Function.update (Function.update (Function.update
    (Function.update (Function.update (Function.update (Function.update w
      164 ((rd.Hi n).flatten ++ sH rd (n + 1))) 122 (rd.Hf n).flatten)
      164 (sH rd (n + 1))) 123 (rd.Hi n).flatten)
      165 ((rd.hi n).flatten ++ sh rd (n + 1))) 124 (rd.hf n).flatten)
      165 (sh rd (n + 1))) 125 (rd.hi n).flatten)
      166 (sA rd (n + 1))) 126 (famMW (rd.A0 n) (rd.A1 n)))
      167 (sc rd (n + 1))) 127 (famVW (rd.cw n)) with hu
  have loaded : exec D.N D.K (ofList [.mv 122 164 7, .mv 123 164 7, .mv 124 165 6, .mv 125 165 6,
      .mv 126 166 77, .mv 127 167 10]) w = u := by
    simp only [exec_ofList_cons, exec_ofList_nil]
    rw [exec_mv_pop (d := 122) (s := 164) (c := 7) (v := (rd.Hf n).flatten) (L := (rd.Hi n).flatten ++ sH rd (n + 1)) (by decide) (by rw [h.l122, l7])
      (by rw [lenM oHf, l7]) (by rw [h.s164, sH_succ rd hn])]
    rw [exec_mv_pop (d := 123) (s := 164) (c := 7) (v := (rd.Hi n).flatten) (L := sH rd (n + 1)) (by decide) (by simp [h.l123, l7])
      (by simp [lenM oHi, l7]) (by simp)]
    rw [exec_mv_pop (d := 124) (s := 165) (c := 6) (v := (rd.hf n).flatten) (L := (rd.hi n).flatten ++ sh rd (n + 1)) (by decide) (by simp [h.l124, l6])
      (by simp [lenV ohf, l6]) (by simp [h.s165, sh_succ rd hn])]
    rw [exec_mv_pop (d := 125) (s := 165) (c := 6) (v := (rd.hi n).flatten) (L := sh rd (n + 1)) (by decide) (by simp [h.l125, l6])
      (by simp [lenV ohi, l6]) (by simp)]
    rw [exec_mv_pop (d := 126) (s := 166) (c := 77) (v := famMW (rd.A0 n) (rd.A1 n)) (L := sA rd (n + 1)) (by decide) (by simp [h.l126, l77])
      (by simp [lenFM oA0 oA1, l77]) (by simp [h.s166, sA_succ rd hn])]
    rw [exec_mv_pop (d := 127) (s := 167) (c := 10) (v := famVW (rd.cw n)) (L := sc rd (n + 1)) (by decide) (by simp [h.l127, l10])
      (by simp [lenFV ocw, l10]) (by simp [h.s167, sc_succ rd hn])]
  have same (k : Fin 200) (hk : k.val < 122 ∨ 127 < k.val ∧ k.val < 164 ∨ 168 ≤ k.val) : u k = w k := by
    have ne (d : Fin 200) (hd : (122 ≤ d.val ∧ d.val ≤ 127) ∨ (164 ≤ d.val ∧ d.val ≤ 167)) :
        k ≠ d := by intro e; subst d; omega
    rw [hu,Function.update_of_ne (ne 127 (by decide)),
      Function.update_of_ne (ne 167 (by decide)),
      Function.update_of_ne (ne 126 (by decide)),
      Function.update_of_ne (ne 166 (by decide)),
      Function.update_of_ne (ne 125 (by decide)),
      Function.update_of_ne (ne 165 (by decide)),
      Function.update_of_ne (ne 124 (by decide)),
      Function.update_of_ne (ne 165 (by decide)),
      Function.update_of_ne (ne 123 (by decide)),
      Function.update_of_ne (ne 164 (by decide)),
      Function.update_of_ne (ne 122 (by decide)),
      Function.update_of_ne (ne 164 (by decide))]
  have ec' : EC D u := h.ec.of_agree fun k hk => same k (by omega)
  obtain ⟨as,ha,ma⟩ := h.A
  obtain ⟨cs,hc,mc⟩ := h.c
  have hin : RoundIn D u (bitRounds P hd x j n).1 (bitRounds P hd x j n).2 (P.Hf n) (P.Hi n)
      (hd.hf n) (hd.hi n) (P.Aaut n) (hd.caut n) :=
    ⟨ec', ⟨as,(same 120 (by decide)).trans ha,ma⟩, ⟨cs,(same 121 (by decide)).trans hc,mc⟩,
     ⟨_,by simp [hu],oHf⟩,⟨_,by simp [hu],oHi⟩,⟨_,by simp [hu],ohf⟩,⟨_,by simp [hu],ohi⟩,
     ⟨_,_,by simp [hu,famMW],oA0,oA1⟩,⟨_,by simp [hu,famVW],ocw⟩⟩
  obtain ⟨v,run,am,ac,frame⟩ := addressRound_run D P hd x j n u hin
  refine ⟨v,?_,?_⟩
  · rw [Tape.Prog.run_seq,run_flat_compile D.N_pos D.K_pos,show exec D.N D.K loadOperands w = u from loaded,run]
  · have low (k : Fin 200) (hne : k ≠ 20) (hk : k.val < 80) : v k = w k :=
      (frame k hne (Or.inl hk)).trans (same _ (by omega))
    have ecv : EC D v :=
      ⟨consts_of_agree h.ec.c fun k hk => low k (by intro e; subst k; contradiction) (by omega),
       (low 7 (by decide) (by decide)).trans h.ec.mat,
       (low 56 (by decide) (by decide)).trans h.ec.vk,
       (low 6 (by decide) (by decide)).trans h.ec.r6,
       (low 8 (by decide) (by decide)).trans h.ec.r8,
       (low 9 (by decide) (by decide)).trans h.ec.r9,
       (low 10 (by decide) (by decide)).trans h.ec.r10,
       (low 76 (by decide) (by decide)).trans h.ec.r76⟩
    refine ⟨ecv,(low 77 (by decide) (by decide)).trans h.r77, ?_, ?_, ?_, ?_,
      ?_, ?_, ?_, ?_, ?_, ?_, am, ac, ?_⟩
    · rw [frame 164 (by decide) (by decide)]
      simp [hu]
    · rw [frame 165 (by decide) (by decide)]
      simp [hu]
    · rw [frame 166 (by decide) (by decide)]
      simp [hu]
    · rw [frame 167 (by decide) (by decide)]
      simp [hu]
    · rw [frame 122 (by decide) (by decide)]
      simp [hu, lenM oHf]
    · rw [frame 123 (by decide) (by decide)]
      simp [hu, lenM oHi]
    · rw [frame 124 (by decide) (by decide)]
      simp [hu, lenV ohf]
    · rw [frame 125 (by decide) (by decide)]
      simp [hu, lenV ohi]
    · rw [frame 126 (by decide) (by decide)]
      simp [hu, lenFM oA0 oA1]
    · rw [frame 127 (by decide) (by decide)]
      simp [hu, lenFV ocw]
    · intro k ne hk
      exact (frame k ne (by omega)).trans ((same k (by omega)).trans (h.fr k ne hk))

/-- Starting with the encoded helper streams, all bits of a LUT address are evaluated
by the same 247 physical tapes. -/
theorem rounds_run {rd : RData} {P : AutPub (setting D)} {hd : AutData (setting D)}
    (hok : RDOk D rd P hd) {x j w₀ w} (h : RsInv D rd P hd x j w₀ 0 w) :
    ∀ b ≤ rd.width, ∃ w', (rounds D j b).run (enc D.N D.K w) = enc D.N D.K w' ∧
      RsInv D rd P hd x j w₀ b w'
  | 0,_ => ⟨w,by simp [rounds],h⟩
  | b+1,hb => by
    obtain ⟨u,ru,hu⟩ := rounds_run hok h b (by omega)
    obtain ⟨v,rv,hv⟩ := load_round hok (by omega) hu
    exact ⟨v,by rw [rounds,Tape.Prog.run_seq,ru]; exact rv,hv⟩

end AdvancedEncryption.ExpLUT.LayerFamily.Address
