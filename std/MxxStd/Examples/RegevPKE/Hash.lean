import MxxStd.Examples.RegevPKE.Scan

/-!
# Answering a hash query

The seed is compared directly, even when it is the empty word. On a miss
the routine samples a matrix, sends it as the answer and inserts the same
bits just after the header. It retains at most the allotted number of slots.
-/

namespace SigabaNeo.Examples.RegevPKE.Handler
open SigabaNeo.Tape SigabaNeo.Tape.Prog SigabaNeo.Inline SigabaNeo.DSL
open Cslib Cslib.Probability Code ROM CPA
open scoped SigabaNeo.Tape.Prog

variable {κ : ℕ}

def result (ρ : Seed κ) (p : Pair κ) (x : Bits) (z : Bits × Session κ) : Mem :=
  frame x z.1 (encode ρ p z.2)

def insert (κ : ℕ) : Code.Program :=
  prim (.clear 19) ⨾ appendP 19 2 (headerSize κ) ⨾ prim (.copy 2 19) ⨾
  appendP 2 17 (budget κ+1) ⨾ prim (.copy 16 1) ⨾ appendP 2 16 (matrixBits κ) ⨾
  appendP 2 6 ((budget κ-1)*slotSize κ) ⨾ wipe

def miss (κ : ℕ) : Code.Program :=
  drawMany 1 7 (fun b ↦ [b]) (matrixBits κ) ⨾ insert κ

def prepareScan (κ : ℕ) : Code.Program :=
  prim (.copy 16 0) ⨾ prim (.snoc 16 true) ⨾ writeTail 16 (List.replicate (budget κ) false) ⨾
  appendP 17 16 (budget κ+1) ⨾ prim (.copy 18 6)

def checkSeed (κ : ℕ) : Code.Program :=
  prim (.copy 6 2) ⨾ prim (.tail 6) ⨾ appendP 4 6 κ ⨾ dropN (rows κ * width κ) 6 ⨾
  appendP 5 6 (matrixBits κ) ⨾ prim (.eq 0 4 15)

def hashP (κ : ℕ) : Code.Program :=
  checkSeed κ ⨾ ifBit 15 (prim (.copy 1 5) ⨾ wipe)
    (prepareScan κ ⨾ scan κ (budget κ) ⨾ ifBlank 1 (miss κ) wipe)

theorem checked_hash {d : ℕ} : (hashP κ).Checked d := by
  have hi : (insert κ).Checked d :=
    .seq (.prim _) (.seq (.appendP ..) (.seq (.prim _) (.seq (.appendP ..)
      (.seq (.prim _) (.seq (.appendP ..) (.seq (.appendP ..) checked_wipe))))))
  have hp : (prepareScan κ).Checked d :=
    .seq (.prim _) (.seq (.prim _) (.seq (.writeTail ..) (.seq (.appendP ..) (.prim _))))
  have hc : (checkSeed κ).Checked d :=
    .seq (.prim _) (.seq (.prim _) (.seq (.appendP ..) (.seq (.dropN ..)
      (.seq (.appendP ..) (.prim _)))))
  exact .seq hc (.ifBit _ (.seq (.prim _) checked_wipe)
    (.seq hp (.seq (checked_scan _) (.ifBlank _ (.seq (.drawMany ..) hi) checked_wipe))))

variable (ρ : Seed κ) (p : Pair κ) (x : Bits) (s : Session κ)

private theorem insert_entries (A : ArrayA κ) :
    encode ρ p (truncate {s with cache := (x,A)::s.cache}) =
      header ρ p s.spent ++ keyBlock (budget κ) x ++ matrix A ++
        (slots s.cache).take ((budget κ-1)*slotSize κ) := by
  have h : 0 < budget κ := by unfold budget; positivity
  have he : ((x,A)::s.cache).take (budget κ) =
      (x,A)::s.cache.take (budget κ-1) := by
    generalize budget κ = n at *
    cases n <;> simp_all
  simp [encode,truncate,he,slots,take_slots]

set_option maxHeartbeats 500000 in
private theorem law_insert (t : Mem) (A : ArrayA κ) (h0 : t 0 = x) (h1 : t 1 = matrix A)
    (h2 : t 2 = encode ρ p s) (h6 : t 6 = slots s.cache)
    (h17 : t 17 = keyBlock (budget κ) x) :
    (insert κ).law t = PMF.pure
      (frame x (matrix A) (encode ρ p (truncate {s with cache := (x,A)::s.cache}))) := by
  have ha : (matrix A).length = matrixBits κ := matrix_length _
  have hk := keyBlock_length (budget κ) x
  rw [insert,law_seq_pure (law_prim ..),law_seq_pure (law_appendP (by decide) ..),
    law_seq_pure (law_prim ..),law_seq_pure (law_appendP (by decide) ..),
    law_seq_pure (law_prim ..),law_seq_pure (law_appendP (by decide) ..),
    law_seq_pure (law_appendP (by decide) ..),law_wipe,insert_entries]
  simp [Prim.apply,h0,h1,h2,h6,h17,encode,List.take_left' (length_header ρ p s.spent),
    List.take_of_length_le hk.le,List.take_of_length_le ha.le]

theorem law_miss (t : Mem) (h0 : t 0 = x) (h1 : t 1 = []) (h2 : t 2 = encode ρ p s)
    (h6 : t 6 = slots s.cache) (h7 : t 7 = []) (h17 : t 17 = keyBlock (budget κ) x) :
    (miss κ).law t = (unif (ArrayA κ)).map fun A ↦
      frame x (matrix A) (encode ρ p (truncate {s with cache := (x,A)::s.cache})) := by
  rw [miss,law_seq,law_fairBits (by decide) _ _ h7, matrixBits, ← uniform_matrix,
    PMF.bind_map,PMF.bind_map]
  change (unif (ArrayA κ)).bind _ = _
  rw [PMF.map]
  congr 1
  funext A
  simp only [Function.comp_apply,h1,List.nil_append]
  apply law_insert <;> simp [h0,h2,h6,h17]

variable {b : Bool}

private theorem on_scan (hs : CPA.Fits s) (hx : x.length ≤ budget κ) (t : Mem)
    (h0 : t 0 = x) (h1 : t 1 = []) (h2 : t 2 = encode ρ p s) (h6 : t 6 = slots s.cache)
    (h7 : t 7 = []) (h17 : t 17 = keyBlock (budget κ) x) (h18 : t 18 = slots s.cache)
    (hne : x ≠ List.ofFn ρ) :
    (scan κ (budget κ) ⨾ ifBlank 1 (miss κ) wipe).law t =
      (limited ρ p b (1,x) s).map (result ρ p x) := by
  rw [law_seq]
  rw [← PMF.bind_const ((scan κ (budget κ)).law t) ((limited ρ p b (1,x) s).map (result ρ p x))]
  apply PMF.bind_congr_support
  intro u hu
  have h := scan_spec _ _ x t hs.1 hs.2 hx h1 h17 h18 u hu
  have ha := h.a
  rw [law_ifBlank]
  change _ = (((CPA.hash ρ p.1 x s).map (fun z ↦ (z.1,truncate z.2))).map (result ρ p x))
  rw [CPA.hash,ite_eq_right hne]
  unfold lookupWord at ha
  cases he : s.cache.lookup x with
  | some A =>
    simp only [he,Option.map_some,Option.getD_some] at ha
    rw [ite_eq_right (by rw [ha]; exact matrix_nonempty A), law_wipe,PMF.pure_map,PMF.pure_map]
    simp [result,h.q,h0,ha,h.state,h2,truncate_eq hs.1]
  | none =>
    simp only [he,Option.map_none,Option.getD_none] at ha
    rw [ite_eq_left ha,law_miss ρ p x s u (h.q.trans h0) ha (h.state.trans h2)
      (h.cache.trans h6) (h.coin.trans h7) (h.key.trans h17),PMF.map_comp,PMF.map_comp]
    rfl

private theorem not_seed (hs : CPA.Fits s) (hx : x.length ≤ budget κ) (t : Mem)
    (h0 : t 0 = x) (h1 : t 1 = []) (h2 : t 2 = encode ρ p s) (h6 : t 6 = slots s.cache)
    (h7 : t 7 = []) (h17 : t 17 = []) (hne : x ≠ List.ofFn ρ) :
    (prepareScan κ ⨾ scan κ (budget κ) ⨾ ifBlank 1 (miss κ) wipe).law t =
      (limited ρ p b (1,x) s).map (result ρ p x) := by
  rw [law_seq,prepareScan,law_seq_pure (law_prim ..),law_seq_pure (law_prim ..),
    law_seq_pure (law_writeTail ..),law_seq_pure (law_appendP (by decide) ..),
    law_prim,PMF.pure_bind]
  apply on_scan ρ p x s hs hx <;> simp [Prim.apply,h0,h1,h2,h6,h7,h17,hne,keyBlock]

set_option maxHeartbeats 600000 in
theorem law_hash (b : Bool) (hs : CPA.Fits s) (hx : x.length ≤ budget κ) :
    (hashP κ).law (frame x [] (encode ρ p s)) =
      (limited ρ p b (1,x) s).map (result ρ p x) := by
  have ha : (matrix p.1).length = matrixBits κ := matrix_length _
  have he := encode_fields ρ p s
  rw [hashP,law_seq,checkSeed,law_seq_pure (law_prim ..),law_seq_pure (law_prim ..),
    law_seq_pure (law_appendP (by decide) ..),law_seq_pure (law_dropN ..),
    law_seq_pure (law_appendP (by decide) ..),law_prim,PMF.pure_bind,law_ifBit]
  have h4 : (frame x [] (encode ρ p s)) 4 = [] := rfl
  have h5 : (frame x [] (encode ρ p s)) 5 = [] := rfl
  have h2 : (frame x [] (encode ρ p s)) 2 = s.spent ::
      (List.ofFn ρ ++ (vector p.2 ++ (matrix p.1 ++ slots s.cache))) := he
  have h0 : (frame x [] (encode ρ p s)) 0 = x := rfl
  simp [Prim.apply,h0,h2,h4,h5,List.take_left' (List.length_ofFn (f := ρ)),
    List.drop_left' (List.length_ofFn (f := ρ)),List.drop_left' (vector_length p.2),
    List.take_left' ha,List.drop_left' ha]
  split
  · rename_i h
    rw [law_seq_pure (law_prim ..),law_wipe]
    simp [Prim.apply,frame,layout,limited,respond,CPA.hash,h,result,truncate_eq hs.1]
  · rename_i h
    apply not_seed ρ p x s hs hx <;> simp [frame,layout,h]

end SigabaNeo.Examples.RegevPKE.Handler
